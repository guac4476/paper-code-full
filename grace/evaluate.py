"""Gated inference (Algorithm 4) and every evaluation protocol of Section 4 / Appendix B.3 that can be
computed from one trained model:
  three operating points (light-only θ→+∞, gated θ=p80, always-on θ→−∞), calibration metrics,
  temperature scaling, gate-signal ladder at matched call rates (random / confidence / MC dropout /
  predictive variance / oracle), routed-subset analysis and operating curve (Table D23), cold-start buckets
  (Table D25), learner subgroups (Table D27), tail split by depth and frequency (Table D19),
  depth-to-scope diagnostics (Table D18), prescription audit (Table 7), confident-error analysis.
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from typing import Dict

import numpy as np
import torch
from scipy.stats import spearmanr

from .metrics import all_metrics, auc, fit_temperature, sigmoid
from .model import probit_logit


# ----------------------------------------------------------------------------- forward pass
@torch.no_grad()
def predict(model, dl, device, mc_passes: int = 0) -> Dict[str, np.ndarray]:
    model.eval()
    keys = ["logit_light", "v", "neff", "rhat", "tau_ret", "rad", "tau_fus", "sbar"]
    acc = {k: [] for k in keys + ["gid", "y", "mc_var"]}
    for batch in dl:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        out = model(batch)
        s = batch["score"] & batch["valid"]
        for k in keys:
            acc[k].append(out[k][s].float().cpu().numpy())
        acc["gid"].append(batch["gid"][s].cpu().numpy())
        acc["y"].append(batch["r"][s].cpu().numpy())
        if mc_passes:
            model.train()  # dropout on (Monte Carlo dropout, Gal & Ghahramani 2016)
            ps = []
            for _ in range(mc_passes):
                o = model(batch)
                ps.append(torch.sigmoid(probit_logit(o["logit_light"], o["v"], float(model.cfg.probit_coef),
                                                     bool(model.cfg.probit)))[s].float().cpu().numpy())
            acc["mc_var"].append(np.var(np.stack(ps), 0))
            model.eval()
    out = {k: np.concatenate(v) if v else np.zeros(0) for k, v in acc.items()}
    order = np.argsort(out["gid"], kind="stable")
    return {k: (v[order] if len(v) == len(order) else v) for k, v in out.items()}


def light_prob(pred, mcfg):
    return sigmoid(final_logit(pred["logit_light"], pred["v"], mcfg))


def final_logit(logit, v, mcfg):
    if not bool(mcfg.probit):
        return logit
    return logit / np.sqrt(1.0 + float(mcfg.probit_coef) * v)


def set_retrieved(head, model):
    """The head is shown the retrieved subgraph: when the depth budget binds (K > B(c)) only the
    min(B(c), K) retrieved candidates are serialised."""
    if model.K > float(model.cfg.B0) * (1 - float(model.cfg.rho)) - 1e-9 or model.cfg.budget == "fixed":
        with torch.no_grad():
            E = model.concept_points()
            _, rhat = model.radial_depth(E)
            _, valid, _, _, _ = model.retrieve(torch.arange(model.n_concepts, device=E.device), E, rhat)
        head.cand_mask = valid.cpu().numpy()


def reason_logits(head, concepts, pl, v, mask=None) -> np.ndarray:
    """ℓ_reason for the interactions in mask (NaN elsewhere); parse failures fall back to ℓ_light upstream."""
    out = np.full(len(concepts), np.nan)
    idx = np.arange(len(concepts)) if mask is None else np.nonzero(mask)[0]
    if len(idx):
        out[idx] = head.query(concepts[idx], pl[idx], v[idx])
    return out


def mix(pred, lr, route, mcfg):
    """Algorithm 4: routed -> ℓ_reason, else ℓ_light; then the probit map with the same v."""
    l = pred["logit_light"].copy()
    use = route & ~np.isnan(lr)
    l[use] = lr[use]
    return final_logit(l, pred["v"], mcfg)


# ----------------------------------------------------------------------------- main evaluation
def full_eval(cfg, model, head, flat, data, theta: float, val_pred, test_pred, outdir, gate_study=True,
              device="cpu", test_dl=None) -> Dict:
    mcfg = model.cfg
    M = int(cfg.eval.ece_bins)
    set_retrieved(head, model)
    gid = test_pred["gid"]
    y = test_pred["y"].astype(np.int64)
    c = flat.c[gid]
    v = test_pred["v"]
    pl = light_prob(test_pred, mcfg)
    tail = data["tail_concept"][c] if data["tail_defined"] else None

    # ℓ_reason on every test interaction (needed by the always-on pole and by the matched-rate gate ladder)
    t0 = time.time()
    lr_all = reason_logits(head, c, pl, v)
    lr_all_f = np.where(np.isnan(lr_all), test_pred["logit_light"], lr_all)
    reason_secs = time.time() - t0

    route = v > theta
    logits = {
        "light": final_logit(test_pred["logit_light"], v, mcfg),
        "gated": mix(test_pred, lr_all, route, mcfg),
        "always": mix(test_pred, lr_all, np.ones_like(route), mcfg),
    }
    res: Dict = {"theta": float(theta), "call_rate": float(route.mean()), "n_test": int(len(y)),
                 "reason_parse_fail_rate": float(np.isnan(lr_all).mean())}
    for k, lg in logits.items():
        res[k] = all_metrics(y, sigmoid(lg), tail, M)

    # random routing at the gate's call rate (Table D15/D16 "random routing")
    rng = np.random.default_rng(0)
    rroute = np.zeros_like(route)
    rroute[rng.permutation(len(route))[: int(route.sum())]] = True
    res["random_routing"] = all_metrics(y, sigmoid(mix(test_pred, lr_all, rroute, mcfg)), tail, M)

    # ---------------- temperature scaling fitted on the validation split (Table D8-D10)
    vgid = val_pred["gid"]
    vc = flat.c[vgid]
    vpl = light_prob(val_pred, mcfg)
    vroute = val_pred["v"] > theta
    vlr = reason_logits(head, vc, vpl, val_pred["v"], vroute)
    vy = val_pred["y"]
    ts = {}
    for k, (vl, tl) in {"light": (final_logit(val_pred["logit_light"], val_pred["v"], mcfg), logits["light"]),
                        "gated": (mix(val_pred, vlr, vroute, mcfg), logits["gated"])}.items():
        T = fit_temperature(vy, vl)
        ts[k] = {"T": T, **all_metrics(y, sigmoid(tl / T), tail, M)}
    res["temperature_scaled"] = ts

    # ---------------- routed-subset analysis (Table D23)
    err_light = ((pl >= 0.5).astype(int) != y)
    pg = sigmoid(logits["gated"])
    res["routed"] = {
        "n_routed": int(route.sum()), "n_unrouted": int((~route).sum()),
        "auc_routed_light": auc(y[route], pl[route]) if route.any() else float("nan"),
        "auc_routed_reason": auc(y[route], pg[route]) if route.any() else float("nan"),
        "auc_unrouted": auc(y[~route], pl[~route]) if (~route).any() else float("nan"),
        "gain_recovered": _recovered(res["gated"]["auc"], res["light"]["auc"], res["always"]["auc"]),
        "val_v_median": float(np.median(val_pred["v"])), "val_v_mean": float(np.mean(val_pred["v"])),
        "routed_v_median": float(np.median(v[route])) if route.any() else float("nan"),
    }
    conf_err = err_light & (np.abs(pl - 0.5) >= 0.25)
    res["confident_errors"] = {
        "share_of_errors": float(conf_err.sum() / max(err_light.sum(), 1)),
        "not_routed_share": float((conf_err & ~route).sum() / max(conf_err.sum(), 1)),
        "share_of_all_errors_unflagged": float((conf_err & ~route).sum() / max(err_light.sum(), 1)),
    }

    # ---------------- operating curve over nine thresholds (Table D23)
    curve = []
    for pc in cfg.eval.thresholds_curve:
        th = float(np.quantile(val_pred["v"], pc))
        rt = v > th
        curve.append({"percentile": pc, "theta": th, "call_rate": float(rt.mean()),
                      "auc": auc(y, sigmoid(mix(test_pred, lr_all, rt, mcfg)))})
    res["operating_curve"] = curve

    # ---------------- gate-signal ladder at matched call rates (Table D14)
    if gate_study:
        signals = {"random": rng.random(len(y)), "confidence": -np.abs(pl - 0.5), "variance": v.copy(),
                   "oracle": err_light.astype(np.float64) + 1e-6 * rng.random(len(y))}
        if test_dl is not None and int(cfg.eval.mc_dropout_passes) > 0:
            mc = predict(model, test_dl, device, mc_passes=int(cfg.eval.mc_dropout_passes))
            signals["mc_dropout"] = mc["mc_var"]
        ladder = {}
        for name, sig in signals.items():
            row = {}
            rates = [(f"r{int(round(100 * r_))}", float(r_)) for r_ in cfg.eval.call_rates] + [("gate", float(route.mean()))]
            for key, rate in rates:   # keys without dots (r10, r20, r40, gate) so dotted look-ups work
                k = int(round(rate * len(y)))
                rt = np.zeros(len(y), dtype=bool)
                if name == "variance" and abs(rate - 0.2) < 1e-9:
                    rt = route.copy()  # Appendix B.3: the variance gate's 20% point is the p80 gate itself
                elif k > 0:
                    rt[np.argsort(-sig, kind="stable")[:k]] = True
                pr = sigmoid(mix(test_pred, lr_all, rt, mcfg))
                a = auc(y, pr)
                row[key] = {
                    "call_rate": float(rt.mean()), "auc": a, "recovered": _recovered(a, res["light"]["auc"], res["always"]["auc"]),
                    "p_call_given_err": float(rt[err_light].mean()) if err_light.any() else float("nan"),
                    "p_err_given_call": float(err_light[rt].mean()) if rt.any() else float("nan"),
                    "delta_routed": (auc(y[rt], pr[rt]) - auc(y[rt], pl[rt])) if rt.any() else float("nan"),
                }
            ladder[name] = row
        res["gate_ladder"] = ladder

    # ---------------- cold-start, subgroups, tail split (Tables D19, D25, D27)
    att = flat.attempt[gid]
    buckets = {"1-5": (att <= 5), "6-20": (att >= 6) & (att <= 20), "21-50": (att >= 21) & (att <= 50), ">50": att > 50}
    res["cold_start"] = {k: {"auc": auc(y[m], pg[m]), "share": float(m.mean()), "call_rate": float(route[m].mean()) if m.any() else float("nan"),
                             "n": int(m.sum())} for k, m in buckets.items()}
    learner = flat.learner[gid]
    abil = flat.learner_ability[learner]
    actv = flat.learner_activity[learner]
    qa = np.nanquantile(flat.learner_ability, [0.25, 0.75])
    qv = np.nanquantile(flat.learner_activity, [0.25, 0.75])
    groups = {"ability_low": abil <= qa[0], "ability_mid": (abil > qa[0]) & (abil < qa[1]), "ability_high": abil >= qa[1],
              "activity_low": actv <= qv[0], "activity_mid": (actv > qv[0]) & (actv < qv[1]), "activity_high": actv >= qv[1]}
    res["subgroups"] = {k: {"auc": auc(y[m], pg[m]), "share": float(m.mean()), "call_rate": float(route[m].mean()) if m.any() else float("nan")}
                        for k, m in groups.items()}
    if data["tail_defined"]:
        lvl = data["level"][c]
        lowf = data["low_freq"][c]
        split = {"deep_only": (lvl >= 4) & ~lowf, "lowfreq_only": (lvl < 4) & lowf, "deep_and_lowfreq": (lvl >= 4) & lowf,
                 "head": ~((lvl >= 4) | lowf)}
        res["tail_split"] = {k: {"auc": auc(y[m], pg[m]), "share": float(m.mean())} for k, m in split.items()}

    # ---------------- depth-to-scope diagnostics (Table D18)
    res["depth_diag"] = depth_diagnostics(model, data)

    # ---------------- prescription audit (Table 7)
    if route.any():
        res["audit"] = prescription_audit(cfg, head, data, flat, gid, c, pl, v, route, outdir)
        res["case_studies"] = case_studies(head, data, c, y, pl, v, lr_all, route, outdir, mcfg)

    res["reason_seconds_test"] = reason_secs
    res["head_stats"] = dict(head.stats)
    np.savez_compressed(os.path.join(outdir, "pred_test.npz"), gid=gid, y=y, logit_light=test_pred["logit_light"], v=v,
                        lr=lr_all, learner=learner, concept=c, attempt=att, theta=theta,
                        p_light=pl, p_gated=pg, p_always=sigmoid(logits["always"]),
                        tail=(tail if tail is not None else np.zeros(len(y), dtype=bool)))
    return res


def _recovered(a_gated, a_light, a_always):
    den = a_always - a_light
    return float((a_gated - a_light) / den) if abs(den) > 1e-12 else float("nan")


@torch.no_grad()
def depth_diagnostics(model, data) -> Dict:
    model.eval()
    E = model.concept_points()
    _, rhat = model.radial_depth(E)
    cidx = torch.arange(model.n_concepts, device=E.device)
    _, valid, w, _, _ = model.retrieve(cidx, E, rhat)
    ent = -(w.clamp_min(1e-12).log() * w).masked_fill(~valid, 0).sum(-1)
    neff = ent.exp().cpu().numpy()
    rh = rhat.cpu().numpy()
    lvl = data["level"]
    lf = np.log1p(data["freq"])
    sp = lambda a, b: float(spearmanr(a, b).correlation) if np.std(a) > 0 and np.std(b) > 0 else float("nan")  # noqa: E731
    a = (model.a * model.slope_mask).detach().cpu().numpy().tolist()
    return {"a_ret": a[0], "a_rad": a[1], "a_fus": a[2], "curvature": float(model.curvature.item()),
            "rho_rhat_level": sp(rh, lvl), "rho_neff_level": sp(neff, lvl), "rho_rhat_logfreq": sp(rh, lf),
            "mean_neff": float(neff.mean()), "n_ret_mean": float(valid.float().sum(-1).mean().item())}


def prescription_audit(cfg, head, data, flat, gid, c, pl, v, route, outdir) -> Dict:
    """Table 7. Prerequisite-legal rate of recommended concepts on all routed interactions, and a random sample of
    eval.audit_samples (200) routed interactions exported for two raters. Legal = the recommendation is the target
    itself, a direct prerequisite of it, or a concept that directly builds on it; hallucinated = the recommended
    name matches no concept. Sample items whose chains all failed to parse are excluded (as in the paper)."""
    edges = data["prereq_edges"]
    pre = {(int(a), int(b)) for a, b in edges}
    idx = np.nonzero(route)[0]
    _, recs = head.query(c[idx], pl[idx], v[idx], return_records=True)

    def judge(i, r):
        if not r["next_concept"]:         # no recommendation given: not legal, but not a hallucinated concept either
            return -1, 0, 0
        nx = head.resolve_concept(r["next_concept"])
        if nx < 0:                        # names a concept that does not exist
            return nx, 0, 1
        tgt = int(c[i])
        return nx, int(nx == tgt or (nx, tgt) in pre or (tgt, nx) in pre), 0
    legal = halluc = 0
    for i, r in zip(idx, recs):
        _, lg, hl = judge(i, r)
        legal += lg
        halluc += hl
    n = len(idx)
    rng = np.random.default_rng(0)
    samp = rng.choice(len(idx), min(int(cfg.eval.audit_samples), len(idx)), replace=False)
    s_eval = s_legal = s_hall = s_excl = 0
    with open(os.path.join(outdir, "audit_sample_for_raters.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["gid", "target_concept", "light_p", "v", "y_true", "feedback", "recommended_concept", "parsed_ok",
                     "prerequisite_legal", "hallucinated", "head_input",
                     "correctness_1to5_rater1", "specificity_1to5_rater1", "usefulness_1to5_rater1",
                     "correctness_1to5_rater2", "specificity_1to5_rater2", "usefulness_1to5_rater2"])
        for s_ in samp:
            r = recs[s_]
            ok = int(r["n_ok"] or 0) > 0
            _, lg, hl = judge(idx[s_], r)
            if ok:
                s_eval += 1; s_legal += lg; s_hall += hl
            else:
                s_excl += 1
            wr.writerow([int(gid[idx[s_]]), data["concept_names"][int(c[idx[s_]])], f"{pl[idx[s_]]:.3f}", f"{v[idx[s_]]:.4f}",
                         int(flat.r[gid[idx[s_]]]), r["feedback"], r["next_concept"], int(ok), lg, hl, r["prompt"],
                         "", "", "", "", "", ""])
    return {"n_routed": n, "prerequisite_legal_rate": legal / max(n, 1), "hallucinated_rate": halluc / max(n, 1),
            "sample": {"sampled": int(len(samp)), "excluded_parse_failure": s_excl, "evaluated": s_eval,
                       "legal": s_legal, "hallucinated": s_hall}}


def case_studies(head, data, c, y, pl, v, lr_all, route, outdir, mcfg, n=2):
    """Fig. 10f: a success case (light head wrong, reasoning right) and a failure case (light right, reasoning
    wrong) among routed test interactions, with the prompt and three freshly sampled chains."""
    pr = sigmoid(final_logit(np.nan_to_num(lr_all, nan=0.0), v, mcfg))
    lw, rw = (pl >= 0.5).astype(int) != y, (pr >= 0.5).astype(int) != y
    out = {}
    for name, m in (("success", route & lw & ~rw & ~np.isnan(lr_all)), ("failure", route & ~lw & rw & ~np.isnan(lr_all))):
        ids = np.nonzero(m)[0][:n]
        cases = []
        for i in ids:
            prompt = head.prompt(int(c[i]), float(pl[i]), float(v[i]))
            try:
                chains = head._generate([prompt])[0]
            except Exception as e:  # never fail the evaluation for an illustration
                chains = [f"<generation failed: {e}>"]
            cases.append({"target": data["concept_names"][int(c[i])], "y": int(y[i]), "p_light": float(pl[i]), "v": float(v[i]),
                          "p_after_reasoning": float(pr[i]), "prompt": prompt, "chains": chains})
        out[name] = cases
    save_json(out, os.path.join(outdir, "case_studies.json"))
    return {k: len(v_) for k, v_ in out.items()}


# ----------------------------------------------------------------------------- latency (Table 6, D23)
@torch.no_grad()
def measure_latency(model, head, ds, device, n_samples: int, theta: float, mcfg, thresholds=None) -> Dict:
    """Per-prediction latency with batch size 1: light path, one reasoning call (uncached, 3 chains),
    the gated mean measured directly, and (Table D23) the measured mean latency at each of the nine
    thresholds with a least-squares linear fit against the call rate."""
    model.eval()
    rng = np.random.default_rng(0)
    idx = rng.choice(len(ds), min(n_samples, len(ds)), replace=False)
    light_t, gated_t, reason_t = [], [], []
    per_v, per_light, per_reason = [], [], []
    n_reason_timed = min(300, len(idx))
    from .data import collate
    for i in idx:
        b = collate([ds[int(i)]])
        b = {k: v.to(device) for k, v in b.items()}
        last = int(b["valid"].sum()) - 1
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(b)
        lg, vv = float(out["logit_light"][0, last]), float(out["v"][0, last])
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        tl = time.perf_counter() - t0
        light_t.append(tl)
        cc = int(b["c"][0, last])
        p = float(sigmoid(lg / math.sqrt(1 + float(mcfg.probit_coef) * vv)))
        if vv > theta or len(per_v) < n_reason_timed:
            tr = head.time_single_call(cc, p, vv)
            if len(per_v) < n_reason_timed:
                per_v.append(vv); per_light.append(tl); per_reason.append(tr)
        if vv > theta:
            reason_t.append(tr)
            gated_t.append(tl + tr)
        else:
            gated_t.append(tl)
    ms = lambda x: (1000 * float(np.mean(x)), 1000 * float(np.std(x))) if x else (float("nan"), float("nan"))  # noqa: E731
    out = {"light_ms": ms(light_t), "reason_call_ms": ms(reason_t), "gated_ms": ms(gated_t),
           "measured_call_rate": len(reason_t) / max(len(idx), 1)}
    if thresholds is not None and per_v:
        pv, plt_, prs = np.array(per_v), np.array(per_light), np.array(per_reason)
        rates, lats = [], []
        for th in thresholds:
            rt = pv > th
            rates.append(100 * rt.mean())
            lats.append(1000 * float(np.mean(plt_ + rt * prs)))
        slope, icpt = np.polyfit(rates, lats, 1)
        pred = icpt + slope * np.array(rates)
        r2 = 1 - np.sum((np.array(lats) - pred) ** 2) / max(np.sum((np.array(lats) - np.mean(lats)) ** 2), 1e-12)
        out["curve"] = {"call_rate_pct": rates, "latency_ms": lats, "fit_intercept_ms": float(icpt),
                        "fit_slope_ms_per_pp": float(slope), "r2": float(r2)}
    return out


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
