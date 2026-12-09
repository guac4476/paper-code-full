"""Train / tune / evaluate one baseline on one dataset with the GRACE-KT data protocol.

    python -m grace.baselines.run --config configs/paper.yaml --method akt --dataset junyi [--seeds 0 1 2 3 4]
                                  [--exp main] [key=value ...]

Outputs: outputs/baselines/<exp>/<method>/<dataset>/seed<k>/{pred_test.npz, metrics.json}
pred_test.npz keys: gid, y, p, learner, concept, attempt, tail, unc  (aligned by gid with GRACE-KT predictions)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..config import load_config
from ..data import Flat, apply_split_protocol, collate, loader, make_windows
from ..evaluate import save_json
from ..metrics import all_metrics, auc, fit_temperature, sigmoid
from ..offline_graph import build_candidate_table, cooccurrence
from ..preprocess import load_processed
from ..train import set_seed, subset_learners
from .hmm import run_hmm
from .models import DISPLAY, HMM, NEURAL


def dataset_info(data, flat, L, graph_edges_override=None):
    Nq, Nc = data["n_items"], data["n_concepts"]
    tr = flat.split == 0
    # most frequent concept of every item (vectorised)
    i2c = np.zeros(Nq, dtype=np.int64)
    codes, counts = np.unique(flat.q.astype(np.int64) * Nc + flat.c.astype(np.int64), return_counts=True)
    qq, cc = codes // Nc, codes % Nc
    order = np.lexsort((-counts, qq))                 # per item, highest count first
    first = np.ones(len(order), dtype=bool)
    first[1:] = qq[order][1:] != qq[order][:-1]
    i2c[qq[order][first]] = cc[order][first]
    n_q = np.bincount(flat.q[tr], minlength=Nq)
    k_q = np.bincount(flat.q[tr], weights=flat.r[tr], minlength=Nq)
    diff = np.where(n_q > 0, 1 - k_q / np.maximum(n_q, 1), 0.5)
    directed = np.asarray(graph_edges_override if graph_edges_override is not None else data["prereq_edges"]).reshape(-1, 2)
    und = sorted({(min(a, b), max(a, b)) for a, b in directed if a != b})
    S = cooccurrence(data["seqs"], Nc, 3)
    k = max(1, int(round(2 * len(und) / max(Nc, 1))) or 3)
    cooc = set()
    for c in range(Nc):
        for j in np.argsort(-S[c])[:k]:
            if S[c, j] > 0:
                cooc.add((min(c, int(j)), max(c, int(j))))
    return {"n_items": Nq, "n_concepts": Nc, "L": L, "item2concept": i2c, "item_difficulty": diff,
            "edges": np.array(und, dtype=np.int64).reshape(-1, 2), "directed_edges": directed,
            "cooc_edges": np.array(sorted(cooc), dtype=np.int64).reshape(-1, 2), "level": data["level"]}


@torch.no_grad()
def predict(model, dl, device):
    model.eval()
    gid, y, p, unc = [], [], [], []
    for b in dl:
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        o = model(b)
        s = b["score"] & b["valid"]
        gid.append(b["gid"][s].cpu().numpy()); y.append(b["r"][s].cpu().numpy())
        p.append(o["prob"][s].float().clamp(1e-6, 1 - 1e-6).cpu().numpy())
        u = o.get("unc")
        unc.append(u[s].float().cpu().numpy() if u is not None else np.full(int(s.sum()), np.nan))
    out = {k: np.concatenate(v) for k, v in zip(["gid", "y", "p", "unc"], [gid, y, p, unc])}
    o = np.argsort(out["gid"], kind="stable")
    return {k: v[o] for k, v in out.items()}


def train_neural(model, dl_tr, dl_va, bcfg, hp, device, tag="", resume_path=None):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=float(hp["lr"]),
                           weight_decay=float(bcfg.train.weight_decay))
    best, best_state, bad, hist, start = -1.0, None, 0, [], 1
    if resume_path and os.path.exists(resume_path):  # resume after an interruption
        try:
            rs = torch.load(resume_path, map_location=device, weights_only=False)
            model.load_state_dict(rs["model"]); opt.load_state_dict(rs["opt"])
            best, best_state, bad, hist, start = rs["best"], rs["best_state"], rs["bad"], rs["hist"], rs["epoch"] + 1
            print(f"[{tag}] resuming from epoch {start}", flush=True)
        except Exception as e:
            print(f"[{tag}] could not resume ({e})", flush=True)
    for ep in range(start, int(bcfg.train.max_epochs) + 1):
        if bad >= int(bcfg.train.patience):
            break
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for b in dl_tr:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            o = model(b)
            m = b["score"] & b["valid"]
            m[:, 0] = False  # no history at window start
            if not m.any():
                continue
            loss = F.binary_cross_entropy(o["prob"][m].float().clamp(1e-6, 1 - 1e-6), b["r"][m].float())
            aux = o.get("aux", 0.0)
            if torch.is_tensor(aux) or aux:
                loss = loss + aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(bcfg.train.grad_clip))
            opt.step()
            tot += float(loss.detach()); nb += 1
        vp = predict(model, dl_va, device)
        va = auc(vp["y"], vp["p"])
        hist.append({"epoch": ep, "loss": tot / max(nb, 1), "val_auc": va, "secs": time.time() - t0})
        print(f"[{tag}] ep{ep:03d} loss={tot / max(nb, 1):.4f} valAUC={va:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if va > best or best_state is None:
            best, bad = va, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if resume_path:
            tmp = resume_path + ".tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "best": best, "best_state": best_state,
                        "bad": bad, "hist": hist, "epoch": ep}, tmp)
            os.replace(tmp, resume_path)
        if bad >= int(bcfg.train.patience):
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return best, hist


def run_one(cfg, bcfg, method, dataset, seed, hp, exp, device, write=True, init_from=None, zero_shot=False):
    outdir = os.path.join(cfg.project.output_root, "baselines", exp, method, dataset, f"seed{seed}")
    if write and os.path.exists(os.path.join(outdir, "metrics.json")) and not cfg.get("force", False):
        return json.load(open(os.path.join(outdir, "metrics.json")))
    set_seed(seed)
    data = load_processed(cfg, dataset)
    data = apply_split_protocol(data, cfg.data.get("split_protocol"), seed)
    if cfg.data.get("downsample_learners"):
        data = subset_learners(data, int(cfg.data.downsample_learners), 7)
    edges = None
    if float(cfg.graph.get("noise_frac", 0.0)) > 0:  # Table D29: same perturbation protocol as GRACE-KT
        from ..hierarchy import perturb_edges
        edges = perturb_edges(data["n_concepts"], [tuple(e) for e in data["prereq_edges"]], float(cfg.graph.noise_frac),
                              np.random.default_rng(seed))
    flat = Flat(data)
    L, tu = int(cfg.data.max_len), float(cfg.data.time_unit_seconds)
    train_learners = None
    if float(cfg.train.train_fraction) < 1.0:
        train_learners = np.random.default_rng(seed).random(len(data["seqs"])) < float(cfg.train.train_fraction)
    w_tr, w_va, w_te = make_windows(flat, 0, L, train_learners), make_windows(flat, 1, L), make_windows(flat, 2, L)
    from ..train import debug_limit
    w_tr, w_va, w_te = debug_limit(cfg, w_tr, w_va, w_te)
    bs = int(hp.get("batch_size", bcfg.train.batch_size))  # a grid entry may set its own batch size (memory)
    nw = int(cfg.hardware.num_workers) if device.startswith("cuda") else 0
    pin = device.startswith("cuda")
    dl_tr = loader(flat, w_tr, L, tu, bs, True, nw, pin, seed)
    dl_va = loader(flat, w_va, L, tu, 4 * bs, False, nw, pin, seed)
    dl_te = loader(flat, w_te, L, tu, 4 * bs, False, nw, pin, seed)
    t_start = time.time()
    res = {"method": DISPLAY[method], "hp": hp, "dataset": dataset, "seed": seed, "exp": exp}

    if method in HMM:
        p_all = run_hmm(flat, data, HMM[method], hp, seed)
        def gids(w):
            return np.concatenate([np.arange(sf, en) for _, en, sf in w]) if len(w) else np.zeros(0, dtype=np.int64)
        gv, gt = np.sort(gids(w_va)), np.sort(gids(w_te))
        vp = {"gid": gv, "y": flat.r[gv], "p": np.clip(p_all[gv], 1e-6, 1 - 1e-6), "unc": np.full(len(gv), np.nan)}
        tp = {"gid": gt, "y": flat.r[gt], "p": np.clip(p_all[gt], 1e-6, 1 - 1e-6), "unc": np.full(len(gt), np.nan)}
        res["val_auc"] = auc(vp["y"], vp["p"])
        K = HMM[method]
        res["n_params"] = int(data["n_concepts"] * ((K - 1) + K * (K - 1) // 2 + K))  # π + upper-triangular A + B per skill
        model = None
    else:
        info = dataset_info(data, flat, L, edges)
        model = NEURAL[method](info, hp).to(device)
        if init_from:
            sd = torch.load(init_from, map_location=device, weights_only=False)
            own = dict(model.named_parameters())  # parameters only: graph/vocabulary buffers belong to the target dataset
            model.load_state_dict({k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}, strict=False)
        elif model.needs_pretrain:
            model.pretrain(flat, data, device)
        tag = f"{exp}/{method}/{dataset}/s{seed}"
        if zero_shot:
            hist = []
        elif hasattr(model, "binarize"):  # QAKT two-phase training
            os.makedirs(outdir, exist_ok=True)
            _, h1 = train_neural(model, dl_tr, dl_va, bcfg, hp, device, tag + "/phase1", os.path.join(outdir, "last_phase1.pt"))
            model.binarize()
            keep = {"Wp", "Pfixed"}
            fresh = NEURAL[method](info, hp).to(device)
            sd = {k: (v if k.split(".")[0] in keep else fresh.state_dict()[k]) for k, v in model.state_dict().items()}
            model.load_state_dict(sd)
            model.Wp.requires_grad_(False)
            _, h2 = train_neural(model, dl_tr, dl_va, bcfg, hp, device, tag + "/phase2", os.path.join(outdir, "last_phase2.pt"))
            hist = h1 + h2
        else:
            os.makedirs(outdir, exist_ok=True)
            _, hist = train_neural(model, dl_tr, dl_va, bcfg, hp, device, tag, os.path.join(outdir, "last.pt"))
        vp, tp = predict(model, dl_va, device), predict(model, dl_te, device)
        res["val_auc"] = auc(vp["y"], vp["p"])
        res["n_params"] = int(sum(p.numel() for p in model.parameters()))
        res["epochs"] = len(hist)
        res["train_gpu_hours"] = sum(h["secs"] for h in hist) / 3600
    res["wall_seconds"] = time.time() - t_start

    gid, y = tp["gid"], tp["y"].astype(np.int64)
    c = flat.c[gid]
    tail = data["tail_concept"][c] if data["tail_defined"] else None
    res["test"] = all_metrics(y, tp["p"], tail, int(cfg.eval.ece_bins))
    # post-hoc temperature scaling fitted on validation (Tables D8-D10)
    lg = lambda p: np.log(p) - np.log1p(-p)  # noqa: E731
    T = fit_temperature(vp["y"], lg(vp["p"]))
    res["temperature_scaled"] = {"T": T, **all_metrics(y, sigmoid(lg(tp["p"]) / T), tail, int(cfg.eval.ece_bins))}

    # equal access to the frozen reasoning head (Table D17)
    unc_kind = (bcfg.get("equal_access_methods") or {}).get(method)
    if unc_kind and exp == "main" and model is not None and not np.isnan(tp["unc"]).all() and cfg.get("baseline_equal_access", True):
        from ..reasoning import ReasoningHead
        g = build_candidate_table(data, cfg.graph, os.path.join(cfg.project.data_root, "processed"))
        head = ReasoningHead(cfg.reasoning, data["concept_names"], g["C"], g["M"], g["rel"],
                             cache_path=os.path.join(cfg.project.data_root, "processed", "reasoning_cache", f"{dataset}_{method}.sqlite"))
        thr = float(np.percentile(vp["unc"], 80))
        route = tp["unc"] > thr
        p_head = tp["p"].copy()
        if route.any():
            lr = head.query(c[route], tp["p"][route], tp["unc"][route])
            ok = ~np.isnan(lr)
            sub = p_head[route]
            sub[ok] = sigmoid(lr[ok])
            p_head[route] = sub
        lat = None
        if cfg.get("measure_latency", False) and route.any():  # one uncached reasoning call (3 chains) per routed prediction
            idx = np.nonzero(route)[0][:20]
            lat = 1000 * float(np.mean([head.time_single_call(int(c[i]), float(tp["p"][i]), float(tp["unc"][i])) for i in idx]))
        res["with_head"] = {"gate_signal": unc_kind, "reason_call_ms": lat, "threshold": thr, "call_rate": float(route.mean()),
                            **all_metrics(y, p_head, tail, int(cfg.eval.ece_bins))}

    # latency per prediction (Table 6), batch size 1, light path only
    if cfg.get("measure_latency", False) and model is not None:
        from ..data import WindowDataset
        ds = WindowDataset(flat, w_te, L, tu)
        rng = np.random.default_rng(0)
        ts = []
        model.eval()
        with torch.no_grad():
            for i in rng.choice(len(ds), min(int(cfg.eval.latency_samples), len(ds)), replace=False):
                b = {k: v.to(device) for k, v in collate([ds[int(i)]]).items()}
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                model(b)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
        res["latency_ms"] = 1000 * float(np.mean(ts))
        res["latency_ms_std"] = 1000 * float(np.std(ts))

    if write:
        os.makedirs(outdir, exist_ok=True)
        np.savez_compressed(os.path.join(outdir, "pred_test.npz"), gid=gid, y=y, p=tp["p"], unc=tp["unc"],
                            learner=flat.learner[gid], concept=c, attempt=flat.attempt[gid],
                            tail=(tail if tail is not None else np.zeros(len(y), dtype=bool)))
        if model is not None:
            torch.save(model.state_dict(), os.path.join(outdir, "model.pt"))
        save_json(res, os.path.join(outdir, "metrics.json"))
        for f in ("last.pt", "last_phase1.pt", "last_phase2.pt"):
            if os.path.exists(os.path.join(outdir, f)):
                os.remove(os.path.join(outdir, f))
    print(f"[{exp}/{method}/{dataset}/s{seed}] TEST AUC={res['test']['auc']:.4f} ECE={100 * res['test']['ece']:.2f}e-2"
          + (f" Tail={res['test']['tail_auc']:.4f}" if 'tail_auc' in res['test'] else ""), flush=True)
    return res


def tune(cfg, bcfg, method, dataset, exp, device):
    """Grid search on the validation split with seed 0 (Section 4.1)."""
    tdir = os.path.join(cfg.project.output_root, "baselines", exp, method, dataset)
    os.makedirs(tdir, exist_ok=True)
    tpath = os.path.join(tdir, "tuning.json")
    if os.path.exists(tpath):
        return json.load(open(tpath))["best"]
    grid = list(bcfg.grids[method])
    if not bool(bcfg.get("tune", True)) or len(grid) == 1:
        best = grid[0]
        save_json({"best": best, "trials": []}, tpath)
        return best
    trials = []
    for i, hp in enumerate(grid):
        r = run_one(cfg, bcfg, method, dataset, 0, dict(hp), f"{exp}_tune{i}", device, write=True)
        trials.append({"hp": hp, "val_auc": r["val_auc"]})
    bi = int(np.argmax([t["val_auc"] for t in trials]))
    best = trials[bi]["hp"]
    save_json({"best": best, "best_index": bi, "trials": trials}, tpath)
    # the seed-0 run of the selected configuration is the seed-0 result (no retraining)
    import shutil
    src = os.path.join(cfg.project.output_root, "baselines", f"{exp}_tune{bi}", method, dataset, "seed0")
    dst = os.path.join(tdir, "seed0")
    if os.path.isdir(src) and not os.path.exists(dst):
        shutil.copytree(src, dst)
        m = json.load(open(os.path.join(dst, "metrics.json")))
        m["exp"] = exp
        save_json(m, os.path.join(dst, "metrics.json"))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper.yaml")
    ap.add_argument("--bconfig", default="configs/baselines.yaml")
    ap.add_argument("--method", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--exp", default="main")
    ap.add_argument("--hp_from", default=None, help="re-use the tuned configuration of another experiment (e.g. main)")
    ap.add_argument("--init_from_exp", default=None, help="transfer: source dataset trained in experiment 'main'")
    ap.add_argument("--zero_shot", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max_epochs", type=int, default=None, help="e.g. 20 for transfer fine-tuning (as GRACE-KT)")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    bcfg = load_config(a.bconfig, [f"train.max_epochs={a.max_epochs}"] if a.max_epochs else None)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if a.hp_from:
        hp = json.load(open(os.path.join(cfg.project.output_root, "baselines", a.hp_from, a.method,
                                         a.init_from_exp or a.dataset, "tuning.json")))["best"]
    else:
        hp = tune(cfg, bcfg, a.method, a.dataset, a.exp, device)
    for s in a.seeds or cfg.project.seeds:
        init = None
        if a.init_from_exp:
            init = os.path.join(cfg.project.output_root, "baselines", "main", a.method, a.init_from_exp, f"seed{s}", "model.pt")
        run_one(cfg, bcfg, a.method, a.dataset, s, dict(hp), a.exp, device, init_from=init, zero_shot=a.zero_shot)


if __name__ == "__main__":
    main()
