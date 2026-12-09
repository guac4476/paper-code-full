"""Aggregate outputs/<exp>/<dataset>/seed*/metrics.json into the paper's tables (markdown).

    python -m grace.report --config configs/paper.yaml
Writes outputs/REPORT.md and outputs/report.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List

import numpy as np

from .config import load_config
from .metrics import auc, ece
from .stats import friedman_nemenyi, holm, learner_bootstrap, paired_t, welch_from_stats

DS = ["assist2009", "assist2017", "junyi", "ednet"]
DSN = {"assist2009": "ASSIST2009", "assist2017": "ASSIST2017", "junyi": "Junyi", "ednet": "EdNet-KT1", "xes3g5m": "XES3G5M"}


def load_runs(root, exp, ds) -> List[Dict]:
    out = []
    for f in sorted(glob.glob(os.path.join(root, exp, ds, "seed*", "metrics.json"))):
        with open(f) as fh:
            out.append(json.load(fh))
    return out


def get(r, path):
    cur = r
    for p in path.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return None
        cur = cur[p]
    return cur


def ms(runs, path, scale=1.0, nd=4):
    vals = [get(r, path) for r in runs]
    vals = [v * scale for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not vals:
        return "–", None, None
    m, s = float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return f"{m:.{nd}f}±{s:.{nd}f}", m, s


def common_gids(*lists):
    """Restrict every prediction dict of every list to the test interactions (gid) present in all of them, so paired
    comparisons are always made on identical interactions (predictions are stored sorted by gid)."""
    lists = [l for l in lists]
    if not all(lists):
        return lists
    com = None
    for l in lists:
        for d in l:
            g = np.asarray(d["gid"])
            com = g if com is None else np.intersect1d(com, g)
    out = []
    for l in lists:
        nl = []
        for d in l:
            o = np.argsort(d["gid"], kind="stable")
            d = {k: (v[o] if hasattr(v, "shape") and v.shape[:1] == o.shape else v) for k, v in d.items()}
            m = np.isin(d["gid"], com)
            nl.append({k: (v[m] if hasattr(v, "shape") and v.shape[:1] == m.shape else v) for k, v in d.items()})
        out.append(nl)
    return out


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def preds(root, exp, ds):
    fs = sorted(glob.glob(os.path.join(root, exp, ds, "seed*", "pred_test.npz")))
    return [dict(np.load(f)) for f in fs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper.yaml")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    root = cfg.project.output_root
    B = int(cfg.eval.bootstrap)
    md: List[str] = ["# GRACE-KT reproduction report", "",
                     "All numbers are produced by this code base (mean ± std over seeds). Baseline rows of the paper are "
                     "not re-implemented here; see README.", ""]
    rep: Dict = {}

    # ---------------- Table 1 dataset statistics
    rows = []
    for ds in DS + ["xes3g5m"]:
        sp = os.path.join(cfg.project.data_root, "processed", f"{ds}_stats.json")
        pk = os.path.join(cfg.project.data_root, "processed", f"{ds}.pkl")
        if not os.path.exists(sp) and os.path.exists(pk):  # data processed by an older version: recover the stats
            import pickle
            with open(pk, "rb") as fh:
                json.dump(pickle.load(fh)["stats"], open(sp, "w"), indent=2)
        if os.path.exists(sp):
            st = json.load(open(sp))
            rows.append([DSN[ds], f"{st['learners']:,}", f"{st['interactions']:,}", st["concepts"], f"{st['avg_len']:.1f}",
                         f"{st['density']:.4f}", st["depth"], st.get("graph_source", "")])
    if rows:
        md += ["## Table 1 — dataset statistics after preprocessing", table(["Dataset", "#Learn.", "#Inter.", "#Conc.", "Avg. len",
                                                                             "Density", "Depth", "Graph"], rows), ""]

    # ---------------- Table 2 / D3 / D4 (AUC, Tail-AUC) and Table 4 / D5 (ECE), D1 (ACC)
    full = {ds: load_runs(root, "full", ds) for ds in DS + ["xes3g5m"]}
    rows = []
    for op, name in [("light", "GRACE-KT light-only"), ("gated", "GRACE-KT gated"), ("always", "GRACE-KT always-on")]:
        rows.append([name] + [ms(full[ds], f"{op}.auc")[0] for ds in DS] + [ms(full[ds], f"{op}.tail_auc")[0] for ds in ("junyi", "ednet")])
    md += ["## Table 2 — test AUC and Tail-AUC", table(["Method"] + [DSN[d] for d in DS] + ["Tail Junyi", "Tail EdNet"], rows), ""]
    rows = [[n] + [ms(full[ds], f"{op}.ece", 100, 2)[0] for ds in DS] for op, n in
            [("light", "light-only"), ("gated", "gated"), ("always", "always-on")]]
    md += ["## Table 4 — ECE (×10⁻²)", table(["Method"] + [DSN[d] for d in DS], rows), ""]
    rows = [[n] + [ms(full[ds], f"{op}.acc")[0] for ds in DS] for op, n in
            [("light", "light-only"), ("gated", "gated"), ("always", "always-on")]]
    md += ["## Table D1 — ACC", table(["Method"] + [DSN[d] for d in DS], rows), ""]
    # D7 calibration and uncertainty quality
    rows = []
    for ds in DS:
        for m_, sc, nd in [("ece", 100, 2), ("mce", 100, 2), ("nll", 1, 4), ("brier", 1, 4)]:
            rows.append([f"{DSN[ds]} {m_.upper()}", ms(full[ds], f"gated.{m_}", sc, nd)[0]])
    md += ["## Table D7 — calibration (gated)", table(["Metric", "GRACE-KT"], rows), ""]
    # D8-D10 temperature scaling
    rows = []
    for op in ("light", "gated"):
        rows.append([op] + [ms(full[ds], f"temperature_scaled.{op}.ece", 100, 2)[0] for ds in DS]
                    + ["/".join(f"{ms(full[ds], f'temperature_scaled.{op}.T', 1, 2)[1] or float('nan'):.2f}" for ds in DS)])
        rows.append([op + " NLL"] + [ms(full[ds], f"temperature_scaled.{op}.nll", 1, 4)[0] for ds in DS] + [""])
        rows.append([op + " Brier"] + [ms(full[ds], f"temperature_scaled.{op}.brier", 1, 4)[0] for ds in DS] + [""])
    md += ["## Tables D8–D10 — after temperature scaling", table(["Model"] + [DSN[d] for d in DS] + ["T"], rows), ""]
    # D13 XES3G5M
    if full["xes3g5m"]:
        rows = [[n, ms(full["xes3g5m"], f"{op}.auc")[0], ms(full["xes3g5m"], f"{op}.tail_auc")[0], ms(full["xes3g5m"], f"{op}.ece", 100, 2)[0]]
                for op, n in [("light", "light-only"), ("gated", "gated"), ("always", "always-on")]]
        md += ["## Table D13 — XES3G5M", table(["Method", "AUC", "Tail-AUC", "ECE"], rows), ""]

    # ---------------- Table 5 mechanism-level ablation
    wo = {ds: load_runs(root, "wo_dcr", ds) for ds in DS}
    def col(runs_by_ds, op):
        r = [ms(runs_by_ds["assist2009"], f"{op}.auc")[0], ms(runs_by_ds["assist2017"], f"{op}.auc")[0],
             ms(runs_by_ds["junyi"], f"{op}.auc")[0], ms(runs_by_ds["junyi"], f"{op}.tail_auc")[0],
             ms(runs_by_ds["ednet"], f"{op}.auc")[0], ms(runs_by_ds["ednet"], f"{op}.tail_auc")[0]]
        r += [ms(runs_by_ds["assist2017"], f"{op}.ece", 100, 2)[0], ms(runs_by_ds["junyi"], f"{op}.ece", 100, 2)[0],
              ms(runs_by_ds["ednet"], f"{op}.ece", 100, 2)[0]]
        return r
    metrics_names = ["A09 AUC", "A17 AUC", "Junyi AUC", "Junyi Tail", "EdNet AUC", "EdNet Tail", "A17 ECE", "Junyi ECE", "EdNet ECE"]
    cols = {"Full": col(full, "gated"), "w/o DCR": col(wo, "gated"), "w/o gate": col(full, "always"), "w/o both": col(wo, "always")}
    rows = [[m] + [cols[k][i] for k in cols] for i, m in enumerate(metrics_names)]
    lat = full["ednet"][0].get("latency") if full["ednet"] else None
    if lat:
        rows.append(["Latency gated / always-on (ms)", f"{lat['gated_ms'][0]:.1f}", "", f"{lat['light_ms'][0] + lat['reason_call_ms'][0]:.1f}", ""])
    md += ["## Table 5 — mechanism-level ablation", table(["Metric"] + list(cols), rows), ""]

    # ---------------- D15/D16 component-level ablation (difference to Full)
    comps = ["euclidean", "fixed_radius", "const_tau_ret", "const_tau_fus", "point_estimate", "dot_product",
             "fixed_forgetting", "wo_probit", "wo_brier", "wo_var_anchor", "symmetric_keys"]
    rows = []
    for e in comps + ["random_routing"]:
        rr = []
        for ds in DS:
            runs = full[ds] if e == "random_routing" else load_runs(root, e, ds)
            op = "random_routing" if e == "random_routing" else "gated"
            rr.append(ms(runs, f"{op}.auc")[0])
        for ds in ("junyi", "ednet"):
            runs = full[ds] if e == "random_routing" else load_runs(root, e, ds)
            op = "random_routing" if e == "random_routing" else "gated"
            rr.append(ms(runs, f"{op}.tail_auc")[0])
        for ds in ("assist2017", "junyi", "ednet"):
            runs = full[ds] if e == "random_routing" else load_runs(root, e, ds)
            op = "random_routing" if e == "random_routing" else "gated"
            rr.append(ms(runs, f"{op}.ece", 100, 2)[0])
        rows.append([e] + rr)
    md += ["## Tables D15/D16 — component-level ablation (absolute values; compare with Full in Table 5)",
           table(["Variant", "A09", "A17", "Junyi", "EdNet", "Tail Junyi", "Tail EdNet", "ECE A17", "ECE Junyi", "ECE EdNet"], rows), ""]

    # ---------------- D21 budget
    rows = []
    for e, n in [("full", "Full (K=8)"), ("full_k32", "Full (K=32, B0=32)"), ("fixed_budget_k32", "Fixed budget (K=32, B≡32)")]:
        rr = [n]
        for ds in ("assist2017", "junyi", "ednet"):
            runs = load_runs(root, e, ds)
            rr.append(ms(runs, "gated.auc")[0])
            if ds != "assist2017":
                rr.append(ms(runs, "gated.tail_auc")[0])
        rr.append(ms(load_runs(root, e, "junyi"), "depth_diag.n_ret_mean", 1, 1)[0])
        rows.append(rr)
    md += ["## Table D21 — retrieval budget", table(["Setting", "A17", "Junyi", "Tail J", "EdNet", "Tail E", "N_ret (Junyi)"], rows), ""]

    # ---------------- D18 slopes / correlations
    rows = []
    for ds in DS:
        rr = [DSN[ds]]
        for k in ("a_ret", "a_rad", "a_fus"):
            rr.append(ms(full[ds], f"depth_diag.{k}", 1, 2)[0])
        neg = ["/".join(str(sum(1 for r in full[ds] if (get(r, f"depth_diag.{k}") or 0) < 0)) for k in ("a_ret", "a_rad", "a_fus"))]
        rr += neg
        for k in ("rho_rhat_level", "rho_neff_level", "rho_rhat_logfreq"):
            rr.append(ms(full[ds], f"depth_diag.{k}", 1, 2)[0])
        rows.append(rr)
    md += ["## Table D18 — depth-to-scope diagnostics",
           table(["Dataset", "a_ret", "a_rad", "a_fus", "a<0 (ret/rad/fus)", "ρ(r̂,lvl)", "ρ(Neff,lvl)", "ρ(r̂,log f)"], rows), ""]

    # ---------------- D19 tail split (full vs w/o DCR vs Euclidean)
    rows = []
    for sub in ("deep_only", "lowfreq_only", "deep_and_lowfreq", "head"):
        rr = [sub]
        for ds in ("junyi", "ednet"):
            for e in ("full", "wo_dcr", "euclidean"):
                rr.append(ms(load_runs(root, e, ds), f"tail_split.{sub}.auc")[0])
        rows.append(rr)
    md += ["## Table D19 — Tail-AUC split by depth and frequency",
           table(["Subset", "J full", "J w/o DCR", "J Eucl.", "E full", "E w/o DCR", "E Eucl."], rows), ""]

    # ---------------- D20 hierarchy × scale (paired differences Full − w/o DCR)
    def pdiff(e1, e2, ds, key):
        r1, r2 = load_runs(root, e1, ds), load_runs(root, e2, ds)
        d = [get(x, key) - get(y, key) for x, y in zip(r1, r2) if get(x, key) is not None and get(y, key) is not None]
        return f"{np.mean(d):.4f}±{np.std(d, ddof=1) if len(d) > 1 else 0:.4f}" if d else "–"
    rows = [["Original hierarchy", f"ΔAUC {pdiff('full', 'wo_dcr', 'junyi', 'gated.auc')}; ΔTail {pdiff('full', 'wo_dcr', 'junyi', 'gated.tail_auc')}",
             f"ΔAUC {pdiff('junyi_down', 'junyi_down_wo_dcr', 'junyi', 'gated.auc')}; ΔTail {pdiff('junyi_down', 'junyi_down_wo_dcr', 'junyi', 'gated.tail_auc')}"],
            ["Compressed to 3 levels", f"ΔAUC {pdiff('junyi_compressed', 'junyi_compressed_wo_dcr', 'junyi', 'gated.auc')}; ΔTail {pdiff('junyi_compressed', 'junyi_compressed_wo_dcr', 'junyi', 'gated.tail_auc')}",
             f"ΔAUC {pdiff('junyi_down_compressed', 'junyi_down_compressed_wo_dcr', 'junyi', 'gated.auc')}; ΔTail {pdiff('junyi_down_compressed', 'junyi_down_compressed_wo_dcr', 'junyi', 'gated.tail_auc')}"]]
    md += ["## Table D20 — hierarchy × scale on Junyi", table(["Hierarchy", "Full data", "Downsampled"], rows), ""]

    # ---------------- D22 semantic edges
    rows = []
    for e, n in [("full", "Full"), ("sem_none", "Co-occurrence only"), ("sem_random", "+ random edges"), ("rank_degree", "Ranking: degree"),
                 ("rank_random", "Ranking: random"), ("window1", "Window w=1"), ("window5", "Window w=5")]:
        rr = [n, ms(load_runs(root, e, "assist2017"), "gated.auc")[0]]
        for ds in ("junyi", "ednet"):
            runs = load_runs(root, e, ds)
            rr += [ms(runs, "gated.auc")[0], ms(runs, "gated.tail_auc")[0]]
        rr.append(ms(load_runs(root, e, "junyi"), "graph_fill_rate", 100, 1)[0])
        rows.append(rr)
    md += ["## Table D22 — offline semantic-edge augmentation", table(["Variant", "A17", "Junyi", "Tail J", "EdNet", "Tail E", "Fill % (Junyi)"], rows), ""]

    # ---------------- D14 gate ladder and D23 operating characteristics
    for ds in ("ednet", "junyi"):
        runs = full[ds]
        if not runs:
            continue
        lad = runs[0].get("gate_ladder", {})
        rate_keys = [k for k in ("r10", "r20", "r40") if lad and k in next(iter(lad.values()))]
        rows = []
        for sig in ("random", "confidence", "mc_dropout", "variance", "oracle"):
            if sig not in lad:
                continue
            rr = [sig] + [ms(runs, f"gate_ladder.{sig}.{rk}.auc")[0] for rk in rate_keys[:3]]
            k20 = "r20" if "r20" in rate_keys else None
            if k20:
                rr += [ms(runs, f"gate_ladder.{sig}.{k20}.recovered", 100, 1)[0], ms(runs, f"gate_ladder.{sig}.{k20}.p_call_given_err", 100, 1)[0],
                       ms(runs, f"gate_ladder.{sig}.{k20}.p_err_given_call", 100, 1)[0], ms(runs, f"gate_ladder.{sig}.{k20}.delta_routed")[0]]
            rows.append(rr)
        md += [f"## Table D14 — gate signals at matched call rates ({DSN[ds]})",
               table(["Signal", "@10%", "@20%", "@40%", "Recov.%", "P(call|err)%", "P(err|call)%", "Δrouted"], rows), ""]
    runs = full["ednet"]
    if runs:
        rows = [["AUC routed subset, light head", ms(runs, "routed.auc_routed_light")[0]],
                ["AUC routed subset, after reasoning", ms(runs, "routed.auc_routed_reason")[0]],
                ["AUC non-routed subset", ms(runs, "routed.auc_unrouted")[0]],
                ["Routed / non-routed", f"{get(runs[0], 'routed.n_routed')} / {get(runs[0], 'routed.n_unrouted')}"],
                ["Overall AUC never / p80 / always", f"{ms(runs, 'light.auc')[1]:.4f} / {ms(runs, 'gated.auc')[1]:.4f} / {ms(runs, 'always.auc')[1]:.4f}"],
                ["Always-on gain recovered (%)", ms(runs, "routed.gain_recovered", 100, 1)[0]],
                ["Call rate (%)", ms(runs, "call_rate", 100, 1)[0]],
                ["Validation v median / mean", f"{ms(runs, 'routed.val_v_median')[1]:.4f} / {ms(runs, 'routed.val_v_mean')[1]:.4f}"],
                ["Confident errors (% of errors) / not routed (%)", f"{ms(runs, 'confident_errors.share_of_errors', 100, 1)[0]} / {ms(runs, 'confident_errors.not_routed_share', 100, 1)[0]}"]]
        if lat:
            rows.append(["Latency light / reasoning call / gated (ms)", f"{lat['light_ms'][0]:.1f} / {lat['reason_call_ms'][0]:.1f} / {lat['gated_ms'][0]:.1f}"])
        curve = runs[0].get("operating_curve", [])
        if curve and lat:
            cr = np.array([c["call_rate"] * 100 for c in curve])
            pred_lat = lat["light_ms"][0] + cr / 100 * lat["reason_call_ms"][0]
            rows.append(["Latency vs call rate (linear model)", f"{lat['light_ms'][0]:.2f} + {lat['reason_call_ms'][0] / 100:.3f} × (call rate in pp) ms"])
            rows.append(["Operating curve (call rate %: AUC)", "; ".join(f"{c['call_rate']*100:.1f}: {c['auc']:.4f}" for c in curve)])
        md += ["## Table D23 — gate operating characteristics (EdNet-KT1)", table(["Measure", "Value"], rows), ""]
        rows = [[ds, ms(full[ds], "theta", 1, 4)[0], ms(full[ds], "call_rate", 100, 1)[0]] for ds in DS]
        md += ["θ (p80) and test call rate", table(["Dataset", "θ", "call rate %"], rows), ""]

    # ---------------- D25 cold start + D28 coupled vs fixed (learner bootstrap)
    for ds in ("junyi", "ednet"):
        pf, px = preds(root, "full", ds), preds(root, "fixed_forgetting", ds)
        k_ = min(len(pf), len(px))
        pf, px = common_gids(pf[:k_], px[:k_]) if k_ else (pf, px)
        if not _enough(pf):
            pf, px = [], []
        rows = []
        for b in ("1-5", "6-20", "21-50", ">50"):
            rr = [b, ms(full[ds], f"cold_start.{b}.auc")[0], ms(full[ds], f"cold_start.{b}.share", 100, 1)[0], ms(full[ds], f"cold_start.{b}.call_rate", 100, 1)[0]]
            if pf and px and len(pf) == len(px):
                att = pf[0]["attempt"]
                m = {"1-5": att <= 5, "6-20": (att >= 6) & (att <= 20), "21-50": (att >= 21) & (att <= 50), ">50": att > 50}[b]
                r = learner_bootstrap([p["y"][m] for p in pf], [p["p_gated"][m] for p in pf], [q["p_gated"][m] for q in px],
                                      [p["learner"][m] for p in pf], auc, B)
                rr.append(f"{r['diff']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]")
            rows.append(rr)
        md += [f"## Table D25 — cold start ({DSN[ds]})", table(["Attempts", "AUC", "Share %", "Calls %", "Coupled−fixed ΔAUC [CI]"], rows), ""]

    # ---------------- D27 subgroups
    rows = [[g, ms(full["ednet"], f"subgroups.{g}.auc")[0], ms(full["ednet"], f"subgroups.{g}.share", 100, 1)[0],
             ms(full["ednet"], f"subgroups.{g}.call_rate", 100, 1)[0]] for g in
            ("ability_low", "ability_mid", "ability_high", "activity_low", "activity_mid", "activity_high")]
    md += ["## Table D27 — learner subgroups (EdNet-KT1)", table(["Group", "AUC", "Share %", "Calls %"], rows), ""]

    # ---------------- D26 data efficiency, D29 noise, D31 sensitivity
    rows = []
    for ds in ("junyi", "ednet"):
        rows.append([DSN[ds]] + [ms(load_runs(root, f"frac{f}", ds), "gated.auc")[0] for f in (10, 25, 50, 75)] + [ms(full[ds], "gated.auc")[0]])
    md += ["## Table D26 — data efficiency (absolute AUC)", table(["Dataset", "10%", "25%", "50%", "75%", "100%"], rows), ""]
    base = ms(full["junyi"], "gated.auc")[1]
    rows = [["GRACE-KT ΔAUC vs clean", "0"] + [(f"{ms(load_runs(root, f'noise{n}', 'junyi'), 'gated.auc')[1] - base:+.4f}"
                                                 if base is not None and ms(load_runs(root, f'noise{n}', 'junyi'), 'gated.auc')[1] is not None else "–") for n in (10, 20, 30)]]
    md += ["## Table D29 — concept-graph noise (Junyi)", table(["", "0%", "10%", "20%", "30%"], rows), ""]
    rows = [["λ (A17 AUC)", "; ".join(f"{l}: {ms(load_runs(root, e, 'assist2017'), 'gated.auc')[0]}" for l, e in
                                       [(0.0, "fixed_forgetting"), (0.1, "lambda0p1"), (0.3, "full"), (0.5, "lambda0p5"), (1.0, "lambda1p0")])],
            ["B0 at K=32 (Junyi AUC / Tail)", "; ".join(f"{b}: {ms(load_runs(root, e, 'junyi'), 'gated.auc')[0]} / {ms(load_runs(root, e, 'junyi'), 'gated.tail_auc')[0]}"
                                                         for b, e in [(16, "b0_16_k32"), (24, "b0_24_k32"), (32, "full_k32"), (48, "b0_48_k32"), (64, "b0_64_k32")])],
            ["curvature lr (A17 AUC seed std)", f"3e-4: {ms(full['assist2017'], 'gated.auc')[2]}; 1e-3: {ms(load_runs(root, 'curv_lr_1e-3', 'assist2017'), 'gated.auc')[2]}"]]
    md += ["## Table D31 — sensitivity", table(["Setting", "Result"], rows), ""]

    # ---------------- Table 7 audit
    # Table 7 in the paper's layout (Junyi = paper; other datasets supplementary)
    cols, t7 = [], {}
    extra7 = sorted(d for d in (os.listdir(os.path.join(root, "full")) if os.path.isdir(os.path.join(root, "full")) else [])
                    if d not in DS and os.path.exists(os.path.join(root, "full", d, "seed0", "table7.json")))
    for ds in ["junyi", "ednet", "assist2017", "assist2009"] + extra7:
        tp = os.path.join(root, "full", ds, "seed0", "table7.json")
        if full.get(ds) or os.path.exists(tp):
            cols.append(ds)
            t7[ds] = json.load(open(tp)) if os.path.exists(tp) else None
    if cols:
        def cell(ds, what):
            r0 = full[ds][0] if full.get(ds) else {}
            t = t7.get(ds)
            if what == "legal_all":
                a_ = get(r0, "audit")
                return f"{100 * a_['prerequisite_legal_rate']:.1f}% (n={a_['n_routed']:,})" if a_ else "–"
            if t is None:
                return "–"
            if what == "sample":
                return f"{t['sampled']} / {t['excluded_parse_failure']} / {t['evaluated']}"
            if what in ("legal", "hallucinated"):
                return f"{t[what]}/{t['evaluated']} = {100 * t[what] / max(t['evaluated'], 1):.1f}%"
            if what in t:
                return f"{t[what]['mean']:.2f}±{t[what]['std']:.2f}; κ={t[what]['kappa']:.2f}"
            return "–"
        rows7 = [["Prerequisite-legal rate of recommended concepts (all routed test interactions)"] + [cell(d, "legal_all") for d in cols],
                 ["Sampled for review / excluded for parse failure / evaluated"] + [cell(d, "sample") for d in cols],
                 ["Prerequisite-legal rate (evaluated sample)"] + [cell(d, "legal") for d in cols],
                 ["Hallucinated-concept rate"] + [cell(d, "hallucinated") for d in cols]]
        for c in ("correctness", "specificity", "usefulness"):
            rows7.append([f"{c.capitalize()} (1–5, mean±std; quadratic-weighted Cohen's κ)"] + [cell(d, c) for d in cols])
        kinds = {d: (t7[d]["kind"], ", ".join(t7[d]["raters"])) for d in cols if t7.get(d)}
        lab = lambda k, r: "HUMAN raters" if k == "human" else f"LLM raters ({r})"
        note = "; ".join(f"{DSN.get(d, d)}: {lab(k, r)}" for d, (k, r) in kinds.items())
        md += ["## Table 7 — prescription audit (paper: Junyi)", table(["Measure"] + [DSN.get(d, d) for d in cols], rows7),
               f"Raters — {note or 'not run yet (python -m grace.raters)'}. LLM raters automate the protocol and are not human "
               "ratings; put human ratings in outputs/full/<dataset>/seed0/audit_sample_human.csv to use them instead.", ""]

    # ---------------- D28 coupled vs fixed forgetting prior on sparse-evidence strata (learner bootstrap)
    for ds in ("junyi", "ednet"):
        pf, px = preds(root, "full", ds), preds(root, "fixed_forgetting", ds)
        k_ = min(len(pf), len(px))
        if k_ < 1:
            continue
        pf, px = common_gids(pf[:k_], px[:k_])
        if not _enough(pf):
            continue
        import pickle
        flat_ab = None
        rows = []
        att = pf[0]["attempt"]
        lr_ = pf[0]["learner"]
        # learner ability / activity from the processed data (training part)
        try:
            with open(os.path.join(cfg.project.data_root, "processed", f"{ds}.pkl"), "rb") as fh:
                dd = pickle.load(fh)
            abil = np.array([s_["r"][s_["split"] == 0].mean() if (s_["split"] == 0).any() else np.nan for s_ in dd["seqs"]])
            actv = np.array([(s_["split"] == 0).sum() for s_ in dd["seqs"]])
            flat_ab = (abil[lr_], actv[lr_], np.nanquantile(abil, 0.25), np.quantile(actv, 0.25))
        except Exception:
            pass
        strata = {"Cold start 1-5": att <= 5}
        if flat_ab is not None:
            strata["Low activity (bottom quartile)"] = flat_ab[1] <= flat_ab[3]
            strata["Low ability (bottom quartile)"] = flat_ab[0] <= flat_ab[2]
        strata["All test interactions"] = np.ones_like(att, dtype=bool)
        for nm, m in strata.items():
            ra = learner_bootstrap([p["y"][m] for p in pf], [p["p_gated"][m] for p in pf], [q["p_gated"][m] for q in px], [p["learner"][m] for p in pf], auc, B)
            re = learner_bootstrap([p["y"][m] for p in pf], [p["p_gated"][m] for p in pf], [q["p_gated"][m] for q in px], [p["learner"][m] for p in pf], ece, B)
            rows.append([nm, f"{np.mean([auc(p['y'][m], p['p_gated'][m]) for p in pf]):.4f}", f"{np.mean([auc(q['y'][m], q['p_gated'][m]) for q in px]):.4f}",
                         f"{ra['diff']:+.4f} [{ra['ci'][0]:+.4f}, {ra['ci'][1]:+.4f}]",
                         f"{100*np.mean([ece(p['y'][m], p['p_gated'][m]) for p in pf]):.2f}", f"{100*np.mean([ece(q['y'][m], q['p_gated'][m]) for q in px]):.2f}",
                         f"{100*re['diff']:+.2f} [{100*re['ci'][0]:+.2f}, {100*re['ci'][1]:+.2f}]"])
        md += [f"## Table D28 — coupled vs fixed-strength forgetting prior ({DSN[ds]})",
               table(["Stratum", "AUC cpl.", "AUC fix.", "ΔAUC [CI]", "ECE cpl.", "ECE fix.", "ΔECE [CI]"], rows), ""]

    # ---------------- D27 maximum gaps
    if full["ednet"]:
        ga = [max(get(r, f"subgroups.{g}.auc") for g in ("ability_low", "ability_mid", "ability_high")) -
              min(get(r, f"subgroups.{g}.auc") for g in ("ability_low", "ability_mid", "ability_high")) for r in full["ednet"]]
        gv = [max(get(r, f"subgroups.{g}.auc") for g in ("activity_low", "activity_mid", "activity_high")) -
              min(get(r, f"subgroups.{g}.auc") for g in ("activity_low", "activity_mid", "activity_high")) for r in full["ednet"]]
        md += [f"Max AUC gap across ability groups: {np.mean(ga):.4f}; across activity groups: {np.mean(gv):.4f}", ""]

    # ---------------- Table 6 cost
    if full["ednet"]:
        r0 = full["ednet"][0]
        hs = r0.get("head_stats", {})
        lat6 = r0.get("latency", {})
        rows = [["GRACE-KT", f"{r0.get('n_params_trainable', 0)/1e6:.1f}M", f"{ms(full['ednet'], 'train_gpu_hours_excl_reasoning', 1, 1)[0]}",
                 f"light {lat6.get('light_ms', ['–'])[0]} / gated {lat6.get('gated_ms', ['–'])[0]} ms" if lat6 else "–",
                 ms(full["ednet"], "call_rate", 100, 1)[0], f"{hs.get('tokens', 0) / max(hs.get('calls', 1), 1):.0f}"]]
        if lat6.get("curve"):
            cv = lat6["curve"]
            rows.append(["latency fit", f"{cv['fit_intercept_ms']:.2f} + {cv['fit_slope_ms_per_pp']:.3f} × call rate (pp)", f"R²={cv['r2']:.5f}", "", "", ""])
        md += ["## Table 6 — cost on EdNet-KT1", table(["Method", "Params", "Train GPU-h (excl. reasoning)", "Latency", "Calls %", "Tokens/call (uncached)"], rows), ""]

    # ---------------- D24 chains study
    cj = os.path.join(root, "chains_study", "ednet", "chains.json")
    if os.path.exists(cj):
        cs = json.load(open(cj))
        rows = []
        for ch in (1, 3, 5):
            d_ = cs.get(f"chains{ch}_default", [])
            a_ = cs.get(f"chains{ch}_alone", [])
            if not d_:
                continue
            mn = lambda L, k: np.mean([x[k] for x in L if x[k] is not None]) if L else float("nan")  # noqa: E731
            rows.append([ch, f"{mn(d_, 'auc_overall'):.4f}", f"{mn(d_, 'tokens_per_call'):.0f}", f"{mn(d_, 'latency_one_call_ms'):.1f}",
                         f"{100*mn(d_, 'parse_fail_rate'):.1f}%", f"{mn(a_, 'auc_routed'):.4f}", f"{mn(d_, 'auc_routed'):.4f}"])
        md += ["## Table D24 — number of reasoning chains (EdNet-KT1)",
               table(["Chains", "AUC", "Tokens/call", "One call (ms)", "Parse fail", "Routed, alone", "Routed, default"], rows), ""]

    # ---------------- D30 transfer
    from .experiments import TRANSFER
    rows = []
    for src, tgt in TRANSFER:
        zs = load_runs(root, f"transfer_zs_{src}_to_{tgt}", tgt)
        ft = load_runs(root, f"transfer_ft_{src}_to_{tgt}", tgt)
        if zs or ft:
            ind = ms(full[tgt], "gated.auc")[1]
            ftm = ms(ft, "gated.auc")[1]
            rows.append([f"{DSN[src]} → {DSN[tgt]}", ms(zs, "gated.auc")[0], ms(ft, "gated.auc")[0], f"{ind:.4f}" if ind else "–",
                         f"{ftm - ind:+.4f}" if (ind and ftm) else "–"])
    if rows:
        md += ["## Table D30 — transfer (GRACE-KT only)", table(["Direction", "ZS", "FT (10%)", "In-domain", "Gap"], rows), ""]

    # ---------------- optional comparisons with baseline predictions (Table 3 protocol)
    md += _baseline_tests(root, full, B, cfg)

    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))
    print(f"\n[report] written to {os.path.join(root, 'REPORT.md')}")


def _align(pf, q):
    """Baseline probabilities aligned to GRACE-KT predictions by interaction id (gid); both lists must already be
    restricted to common gids (see common_gids)."""
    pos = {int(g): i for i, g in enumerate(q["gid"])}
    return q["p"][np.array([pos[int(g)] for g in pf["gid"]], dtype=np.int64)]


def _enough(pl, n=50):
    """paired tests need common test interactions with both classes"""
    return bool(pl) and all(len(d["gid"]) >= n and len(np.unique(d["y"])) == 2 for d in pl)


def bl_runs(root, exp, m, ds):
    out = []
    for f in sorted(glob.glob(os.path.join(root, "baselines", exp, m, ds, "seed*", "metrics.json"))):
        out.append(json.load(open(f)))
    return out


def bl_preds(root, exp, m, ds):
    return [dict(np.load(f)) for f in sorted(glob.glob(os.path.join(root, "baselines", exp, m, ds, "seed*", "pred_test.npz")))]


def _baseline_tests(root, full, B, cfg=None):
    """Every table that compares GRACE-KT with the 21 baselines (outputs/baselines/<exp>/<method>/<dataset>/seed*)."""
    from .baselines.models import DISPLAY
    md = []
    if not os.path.isdir(os.path.join(root, "baselines", "main")):
        return md
    methods = [m for m in DISPLAY if os.path.isdir(os.path.join(root, "baselines", "main", m))]
    if not methods:
        return md
    R = {m: {ds: bl_runs(root, "main", m, ds) for ds in DS + ["xes3g5m"]} for m in methods}
    md += ["# Comparison with the 21 baselines", ""]

    # ---------- Tables 2 / D3 / D4 (AUC, Tail-AUC), Table 4 / D5 (ECE), D1 (ACC)
    def rowset(path, scale=1.0, nd=4, tail=False):
        rows = []
        for m in methods:
            cols = [ms(R[m][ds], path, scale, nd)[0] for ds in DS]
            if tail:
                cols += [ms(R[m][ds], "test.tail_auc")[0] for ds in ("junyi", "ednet")]
            rows.append([DISPLAY[m]] + cols)
        return rows
    g_auc = [["GRACE-KT gated"] + [ms(full[ds], "gated.auc")[0] for ds in DS] + [ms(full[ds], "gated.tail_auc")[0] for ds in ("junyi", "ednet")]]
    md += ["## Tables 2 / D3 / D4 — AUC and Tail-AUC", table(["Method"] + [DSN[d] for d in DS] + ["Tail Junyi", "Tail EdNet"],
                                                               rowset("test.auc", tail=True) + g_auc), ""]
    md += ["## Tables 4 / D5 — ECE (×10⁻²)", table(["Method"] + [DSN[d] for d in DS],
                                                  rowset("test.ece", 100, 2) + [["GRACE-KT gated"] + [ms(full[ds], "gated.ece", 100, 2)[0] for ds in DS]]), ""]
    md += ["## Table D1 — ACC", table(["Method"] + [DSN[d] for d in DS],
                                      rowset("test.acc") + [["GRACE-KT gated"] + [ms(full[ds], "gated.acc")[0] for ds in DS]]), ""]

    # ---------- strongest baseline per dataset (by mean AUC) + Table 3 protocol
    strongest = {}
    for ds in DS:
        cand = [(ms(R[m][ds], "test.auc")[1], m) for m in methods if R[m][ds]]
        if cand:
            strongest[ds] = max(cand)[1]
    rows, praw, boots = [], [], []
    for ds, m in strongest.items():
        pf, bp = preds(root, "full", ds), bl_preds(root, "main", m, ds)
        k = min(len(pf), len(bp))
        if k < 2:
            continue
        pf, bp = common_gids(pf[:k], bp[:k])
        if not _enough(pf):
            md.append(f"(Table 3 {DSN[ds]}: too few common test interactions between GRACE-KT and {DISPLAY[m]} — skipped)")
            continue
        bpa = [_align(p, q) for p, q in zip(pf, bp)]
        a = [auc(p["y"], p["p_gated"]) for p in pf]
        b = [auc(p["y"], q) for p, q in zip(pf, bpa)]
        t = paired_t(a, b)
        ba = learner_bootstrap([p["y"] for p in pf], [p["p_gated"] for p in pf], bpa, [p["learner"] for p in pf], auc, B)
        be = learner_bootstrap([p["y"] for p in pf], [p["p_gated"] for p in pf], bpa, [p["learner"] for p in pf], ece, B)
        praw.append(t["p"]); boots += [ba["p"], be["p"]]
        rows.append([DSN[ds], DISPLAY[m], f"{t['diff']:+.4f}", f"{t['p']:.4f}", None, f"[{ba['ci'][0]:+.4f}, {ba['ci'][1]:+.4f}]",
                     f"{100*be['diff']:+.2f} [{100*be['ci'][0]:+.2f}, {100*be['ci'][1]:+.2f}]", f"{t['shapiro_p']:.3f}", f"t={t['t']:.2f}"])
    # Tail-AUC bootstrap against the strongest baseline on Tail-AUC (deep graphs)
    for ds in ("junyi", "ednet"):
        cand = [(ms(R[m][ds], "test.tail_auc")[1], m) for m in methods if R[m][ds] and ms(R[m][ds], "test.tail_auc")[1] is not None]
        pf = preds(root, "full", ds)
        if cand and pf:
            m = max(cand)[1]
            bp = bl_preds(root, "main", m, ds)
            k2 = min(len(bp), len(pf))
            if k2 >= 1:
                pf, bp = common_gids(pf[:k2], bp[:k2])
                if not _enough(pf):
                    continue
                bpa = [_align(p, q) for p, q in zip(pf, bp)]
                tl = pf[0]["tail"].astype(bool)
                bt = learner_bootstrap([p["y"][tl] for p in pf], [p["p_gated"][tl] for p in pf], [x[tl] for x in bpa], [p["learner"][tl] for p in pf], auc, B)
                boots.append(bt["p"])
                md.append(f"Tail-AUC {DSN[ds]} vs {DISPLAY[m]}: {bt['diff']:+.4f} [{bt['ci'][0]:+.4f}, {bt['ci'][1]:+.4f}] (raw p={bt['p']:.3f})")
    if rows:
        for r, h in zip(rows, holm(praw)):
            r[4] = f"{h:.3f}"
        md += ["", "## Table 3 — significance against the strongest AUC baseline",
               table(["Dataset", "Baseline", "ΔAUC", "raw p", "Holm p", "95% CI (boot.)", "ΔECE×10⁻² vs baseline [CI]", "Shapiro p", "t (df=4)"], rows),
               "Holm-adjusted bootstrap p-values (all reported bootstrap tests): " + ", ".join(f"{x:.3f}" for x in holm(boots)), ""]

    # ---------- Table D11 per-seed AUC behind Table 3
    rows = []
    for ds, m in strongest.items():
        for nm, runs, key in ((DISPLAY[m], R[m][ds], "test.auc"), ("GRACE-KT", full[ds], "gated.auc")):
            vals = [get(r, key) for r in sorted(runs, key=lambda r: r.get("seed", 0))]
            vals = [v_ for v_ in vals if v_ is not None]
            if vals:
                rows.append([DSN[ds], nm] + [f"{v_:.4f}" for v_ in vals] + [""] * (5 - len(vals))
                            + [f"{np.mean(vals):.4f}", f"{np.std(vals, ddof=1) if len(vals) > 1 else 0:.4f}"])
    if rows:
        md += ["## Table D11 — per-seed test AUC behind the paired tests of Table 3",
               table(["Dataset", "Method", "s0", "s1", "s2", "s3", "s4", "mean", "std"], rows), ""]

    # ---------- Table D2 ranks + Friedman / Nemenyi (22 methods)
    names = [DISPLAY[m] for m in methods] + ["GRACE-KT gated"]
    A = np.array([[ms(R[m][ds], "test.auc")[1] or np.nan for m in methods] + [ms(full[ds], "gated.auc")[1] or np.nan] for ds in DS])
    E = np.array([[ms(R[m][ds], "test.ece")[1] or np.nan for m in methods] + [ms(full[ds], "gated.ece")[1] or np.nan] for ds in DS])
    if not np.isnan(A).any():
        fa, fe = friedman_nemenyi(A, True), friedman_nemenyi(E, False)
        order = np.argsort(np.array(fa["mean_ranks"]) + np.array(fe["mean_ranks"]))
        md += ["## Table D2 — mean ranks", table(["Method", "AUC rank", "ECE rank", "Mean"],
                [[names[i], f"{fa['mean_ranks'][i]:.2f}", f"{fe['mean_ranks'][i]:.2f}", f"{(fa['mean_ranks'][i] + fe['mean_ranks'][i]) / 2:.3f}"] for i in order]),
               f"Friedman AUC: χ²={fa['chi2']:.2f}, p={fa['p']:.2e}, Iman–Davenport F={fa['iman_davenport_F']:.1f}; "
               f"ECE: χ²={fe['chi2']:.2f}, p={fe['p']:.2e}; Nemenyi CD={fa['cd']:.2f}", ""]

    # ---------- D7 calibration quality, D8-D10 temperature scaling
    sel = [m for m in ("bdgkt", "tgmn", "cogschema_kt", "ukt") if m in methods]
    rows = []
    for ds in DS:
        for k, sc, nd in (("ece", 100, 2), ("mce", 100, 2), ("nll", 1, 4), ("brier", 1, 4)):
            rows.append([f"{DSN[ds]} {k.upper()}"] + [ms(R[m][ds], f"test.{k}", sc, nd)[0] for m in sel] + [ms(full[ds], f"gated.{k}", sc, nd)[0]])
    md += ["## Table D7 — calibration and uncertainty quality", table(["Metric"] + [DISPLAY[m] for m in sel] + ["GRACE-KT"], rows), ""]
    rows = []
    for m in [x for x in ("bdgkt", "ukt") if x in methods]:
        for k, sc, nd in (("ece", 100, 2), ("nll", 1, 4), ("brier", 1, 4)):
            rows.append([f"{DISPLAY[m]} {k}"] + [f"{ms(R[m][ds], f'test.{k}', sc, nd)[1] or float('nan'):.{nd}f} → {ms(R[m][ds], f'temperature_scaled.{k}', sc, nd)[1] or float('nan'):.{nd}f}" for ds in DS]
                        + ["/".join(f"{ms(R[m][ds], 'temperature_scaled.T', 1, 2)[1] or float('nan'):.2f}" for ds in DS)])
    md += ["## Tables D8–D10 — baselines before → after temperature scaling", table(["Model"] + [DSN[d] for d in DS] + ["T"], rows), ""]

    # ---------- D6 Welch tests
    rows = []
    def welch_row(label, ga, gb):
        cells, ps = [], []
        for ds in DS:
            a_, b_ = ga(ds), gb(ds)
            if a_[1] is None or b_[1] is None:
                cells.append(None); ps.append(1.0); continue
            w = welch_from_stats(a_[1], a_[2], b_[1], b_[2])
            cells.append(w); ps.append(w["p"])
        hp_ = holm(ps)
        return [label] + [("–" if c is None else f"{c['diff']:+.4f} ({c['p']:.3f}; {h:.3f})") for c, h in zip(cells, hp_)]
    if "ukt" in methods:
        rows.append(welch_row("ECE: GRACE-KT − UKT", lambda ds: ms(full[ds], "gated.ece", 100, 2), lambda ds: ms(R["ukt"][ds], "test.ece", 100, 2)))
        rows.append(welch_row("ECE scaled: GRACE-KT − UKT", lambda ds: ms(full[ds], "temperature_scaled.gated.ece", 100, 2), lambda ds: ms(R["ukt"][ds], "temperature_scaled.ece", 100, 2)))
    if "bdgkt" in methods:
        rows.append(welch_row("ECE scaled: GRACE-KT − BDGKT", lambda ds: ms(full[ds], "temperature_scaled.gated.ece", 100, 2), lambda ds: ms(R["bdgkt"][ds], "temperature_scaled.ece", 100, 2)))
    heq = [m for m in ("bdgkt", "ukt") if m in methods]
    if heq:
        def best_head(ds):
            c = [ms(R[m][ds], "with_head.auc") for m in heq]
            c = [x for x in c if x[1] is not None]
            return max(c, key=lambda x: x[1]) if c else ("–", None, None)
        rows.append(welch_row("AUC: GRACE-KT − better head-equipped baseline", lambda ds: ms(full[ds], "gated.auc"), best_head))
    if rows:
        md += ["## Table D6 — Welch t-tests (diff (raw p; Holm p))", table(["Comparison"] + [DSN[d] for d in DS], rows), ""]

    # ---------- D17 equal access to the reasoning head
    rows = []
    for m in heq:
        rows.append([f"{DISPLAY[m]} (no reasoning)"] + [ms(R[m][ds], "test.auc")[0] for ds in DS] + ["0.0", ms(R[m]["ednet"], "latency_ms", 1, 1)[0]])
        rows.append([f"{DISPLAY[m]} + head, gated by {get(R[m]['ednet'][0], 'with_head.gate_signal') if R[m]['ednet'] else ''}"]
                    + [ms(R[m][ds], "with_head.auc")[0] for ds in DS] + [ms(R[m]["ednet"], "with_head.call_rate", 100, 1)[0],
                       (f"{ms(R[m]['ednet'], 'latency_ms')[1] + ms(R[m]['ednet'], 'with_head.call_rate')[1] * ms(R[m]['ednet'], 'with_head.reason_call_ms')[1]:.1f}"
                        if None not in (ms(R[m]['ednet'], 'latency_ms')[1], ms(R[m]['ednet'], 'with_head.call_rate')[1], ms(R[m]['ednet'], 'with_head.reason_call_ms')[1]) else "–")])
    for op, n in (("light", "GRACE-KT light-only"), ("gated", "GRACE-KT gated"), ("always", "GRACE-KT always-on")):
        rows.append([n] + [ms(full[ds], f"{op}.auc")[0] for ds in DS] + ["", ""])
    md += ["## Table D17 — equal access to the reasoning head", table(["Method"] + [DSN[d] for d in DS] + ["Calls % (EdNet)", "ms (EdNet)"], rows), ""]

    # ---------- Table 6 cost
    rows = [[DISPLAY[m], f"{(get(R[m]['ednet'][0], 'n_params') or 0) / 1e6:.1f}M", ms(R[m]["ednet"], "train_gpu_hours", 1, 1)[0], ms(R[m]["ednet"], "latency_ms", 1, 1)[0]]
            for m in ("elakt", "tgmn", "bdgkt", "cogschema_kt", "ukt") if m in methods and R[m]["ednet"]]
    md += ["## Table 6 — baseline cost on EdNet-KT1", table(["Method", "Params", "Train GPU-h", "Latency ms"], rows), ""]

    # ---------- D13 XES3G5M
    rows = [[DISPLAY[m], ms(R[m]["xes3g5m"], "test.auc")[0], ms(R[m]["xes3g5m"], "test.tail_auc")[0], ms(R[m]["xes3g5m"], "test.ece", 100, 2)[0]]
            for m in methods if R[m]["xes3g5m"]]
    if rows:
        md += ["## Table D13 — XES3G5M baselines", table(["Method", "AUC", "Tail-AUC", "ECE"], rows), ""]

    # ---------- D12 pyKT protocol
    rows = []
    for m in ("dkt", "sakt", "akt", "simplekt"):
        rr = [ms(bl_runs(root, "pykt", m, ds), "test.auc")[0] for ds in DS]
        if any(x != "–" for x in rr):
            rows.append([DISPLAY[m]] + rr)
    if rows:
        rows.append(["GRACE-KT gated"] + [ms(load_runs(root, "pykt_protocol", ds), "gated.auc")[0] for ds in DS])
        md += ["## Table D12 — pyKT protocol (learner-level 80/20, five folds)", table(["Method"] + [DSN[d] for d in DS], rows), ""]

    # ---------- D25 cold start vs BDGKT (Junyi), D27 subgroups vs TGMN (EdNet)
    def strata_auc(pl, key_fn):
        return [auc(p["y"][key_fn(p)], p["p_gated" if "p_gated" in p else "p"][key_fn(p)]) for p in pl]
    if "bdgkt" in methods:
        pf, pb = preds(root, "full", "junyi"), bl_preds(root, "main", "bdgkt", "junyi")
        if pf and pb:
            rows = []
            for nm, f in (("1-5", lambda p: p["attempt"] <= 5), ("6-20", lambda p: (p["attempt"] >= 6) & (p["attempt"] <= 20)),
                          ("21-50", lambda p: (p["attempt"] >= 21) & (p["attempt"] <= 50)), (">50", lambda p: p["attempt"] > 50)):
                a_, b_ = np.nanmean(strata_auc(pf, f)), np.nanmean(strata_auc(pb, f))
                rows.append([nm, f"{a_:.4f}", f"{b_:.4f}", f"{a_ - b_:+.4f}"])
            md += ["## Table D25 — cold start (Junyi): GRACE-KT vs BDGKT", table(["Attempts", "GRACE-KT", "BDGKT", "ΔAUC"], rows), ""]
    if "tgmn" in methods:
        pf, pb = preds(root, "full", "ednet"), bl_preds(root, "main", "tgmn", "ednet")
        if pf and pb:
            import pickle
            dd = pickle.load(open(os.path.join(cfg.project.data_root, "processed", "ednet.pkl"), "rb"))
            abil = np.array([s_["r"][s_["split"] == 0].mean() if (s_["split"] == 0).any() else np.nan for s_ in dd["seqs"]])
            actv = np.array([(s_["split"] == 0).sum() for s_ in dd["seqs"]])
            qa, qv = np.nanquantile(abil, [0.25, 0.75]), np.quantile(actv, [0.25, 0.75])
            groups = {"ability low": lambda p: abil[p["learner"]] <= qa[0], "ability mid": lambda p: (abil[p["learner"]] > qa[0]) & (abil[p["learner"]] < qa[1]),
                      "ability high": lambda p: abil[p["learner"]] >= qa[1], "activity low": lambda p: actv[p["learner"]] <= qv[0],
                      "activity mid": lambda p: (actv[p["learner"]] > qv[0]) & (actv[p["learner"]] < qv[1]), "activity high": lambda p: actv[p["learner"]] >= qv[1]}
            rows, vals = [], {}
            for nm, f in groups.items():
                a_, b_ = np.nanmean(strata_auc(pf, f)), np.nanmean(strata_auc(pb, f))
                vals[nm] = (a_, b_)
                rows.append([nm, f"{a_:.4f}", f"{b_:.4f}", f"{a_ - b_:+.4f}"])
            for grp in ("ability", "activity"):
                ks = [k for k in vals if k.startswith(grp)]
                rows.append([f"max gap ({grp})", f"{max(vals[k][0] for k in ks) - min(vals[k][0] for k in ks):.4f}",
                             f"{max(vals[k][1] for k in ks) - min(vals[k][1] for k in ks):.4f}", ""])
            md += ["## Table D27 — learner subgroups (EdNet-KT1): GRACE-KT vs TGMN", table(["Group", "GRACE-KT", "TGMN", "ΔAUC"], rows), ""]

    # ---------- D26 data efficiency margins, D29 graph noise, D30 transfer
    rows = []
    for ds in ("junyi", "ednet"):
        rr = [DSN[ds]]
        for f in (10, 25, 50, 75, 100):
            g = ms(load_runs(root, "full" if f == 100 else f"frac{f}", ds), "gated.auc")[1]
            cands = [ms(bl_runs(root, "main" if f == 100 else f"frac{f}", m, ds), "test.auc")[1] for m in methods]
            cands = [c for c in cands if c is not None]
            rr.append(f"{g - max(cands):+.4f}" if (g is not None and cands) else "–")
        rows.append(rr)
    md += ["## Table D26 — AUC margin over the strongest baseline at each training fraction", table(["Dataset", "10%", "25%", "50%", "75%", "100%"], rows), ""]
    rows = []
    for m in [x for x in ("bdgkt", "metapath_kt") if x in methods]:
        base = ms(R[m]["junyi"], "test.auc")[1]
        rows.append([DISPLAY[m], "0"] + [(f"{ms(bl_runs(root, f'noise{n}', m, 'junyi'), 'test.auc')[1] - base:+.4f}" if base is not None and ms(bl_runs(root, f'noise{n}', m, 'junyi'), 'test.auc')[1] is not None else "–") for n in (10, 20, 30)])
    if rows:
        md += ["## Table D29 — graph noise (Junyi), baselines ΔAUC vs clean", table(["Method", "0%", "10%", "20%", "30%"], rows), ""]
    from .experiments import TRANSFER
    rows = []
    for src, tgt in TRANSFER:
        zs, ft = bl_runs(root, f"transfer_zs_{src}_to_{tgt}", "bdgkt", tgt), bl_runs(root, f"transfer_ft_{src}_to_{tgt}", "bdgkt", tgt)
        gz, gf = load_runs(root, f"transfer_zs_{src}_to_{tgt}", tgt), load_runs(root, f"transfer_ft_{src}_to_{tgt}", tgt)
        if zs or ft or gz or gf:
            rows.append([f"{DSN[src]} → {DSN[tgt]}", ms(gz, "gated.auc")[0], ms(zs, "test.auc")[0], ms(gf, "gated.auc")[0], ms(ft, "test.auc")[0]])
    if rows:
        md += ["## Table D30 — transfer: GRACE-KT vs BDGKT", table(["Direction", "ZS ours", "ZS BDGKT", "FT ours", "FT BDGKT"], rows), ""]
    return md


if __name__ == "__main__":
    main()
