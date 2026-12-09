"""Training (Algorithm 3, Eq. (11)) and end-of-run evaluation for one (experiment, dataset, seed).

    python -m grace.train --config configs/paper.yaml --dataset junyi --seed 0 --exp full [key=value ...]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from .config import load_config
from .data import Flat, loader, make_windows
from .evaluate import set_retrieved, full_eval, light_prob, measure_latency, predict, reason_logits, save_json, mix, final_logit
from .experiments import EXPERIMENTS
from .hierarchy import compress_dag
from .metrics import auc, sigmoid
from .model import GraceKT, probit_logit, soft_gate
from .offline_graph import build_candidate_table
from .preprocess import load_processed
from .reasoning import ReasoningHead


def set_seed(s: int):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def subset_learners(data, n_learners, seed):
    rng = np.random.default_rng(seed)
    keep = np.sort(rng.choice(len(data["seqs"]), min(n_learners, len(data["seqs"])), replace=False))
    data = dict(data)
    data["seqs"] = [data["seqs"][i] for i in keep]
    return data


def train_mask(cfg, data, seed):
    if float(cfg.train.train_fraction) < 1.0:
        rng = np.random.default_rng(seed)
        return rng.random(len(data["seqs"])) < float(cfg.train.train_fraction)
    return None


def setup(cfg, dataset, seed, device):
    data = load_processed(cfg, dataset)
    from .data import apply_split_protocol
    data = apply_split_protocol(data, cfg.data.get("split_protocol"), seed)
    if cfg.data.get("downsample_learners"):
        data = subset_learners(data, int(cfg.data.downsample_learners), 7)
    cache = os.path.join(cfg.project.data_root, "processed")
    prereq = None
    if cfg.graph.get("compress_hierarchy"):
        prereq, _ = compress_dag(data["n_concepts"], [tuple(e) for e in data["prereq_edges"]], data["level"],
                                 int(cfg.graph.compress_hierarchy))
    gseed = seed if float(cfg.graph.get("noise_frac", 0.0)) > 0 else 0
    graph = build_candidate_table(data, cfg.graph, cache, seed=gseed, prereq_edges=prereq,
                                  train_learners=train_mask(cfg, data, seed))
    flat = Flat(data)
    model = GraceKT(data["n_items"], data["n_concepts"], torch.from_numpy(graph["C"]), torch.from_numpy(graph["M"]),
                    cfg.model).to(device)
    head = ReasoningHead(cfg.reasoning, data["concept_names"], graph["C"], graph["M"], graph["rel"],
                         cache_path=os.path.join(cache, "reasoning_cache", f"{dataset}.sqlite"))
    return data, graph, flat, model, head


def _atomic_save(obj, path):
    tmp = f"{path}.{os.getpid()}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def debug_limit(cfg, *wins):
    """Preflight/debug: keep a fixed random subset of windows (cfg.debug.max_train_windows / max_eval_windows)."""
    dbg = cfg.get("debug") or {}
    out = []
    for i, w in enumerate(wins):
        k = dbg.get("max_train_windows" if i == 0 else "max_eval_windows")
        if k and len(w) > int(k):
            w = w[np.sort(np.random.default_rng(0).choice(len(w), int(k), replace=False))]
        out.append(w)
    return out


def make_optimizer(cfg, model):
    curv = set(id(p) for p in model.curvature_params())
    main = [p for p in model.parameters() if id(p) not in curv]
    try:
        import geoopt
        opt_curv = geoopt.optim.RiemannianAdam(model.curvature_params(), lr=float(cfg.train.curvature_lr))
    except Exception:
        opt_curv = torch.optim.Adam(model.curvature_params(), lr=float(cfg.train.curvature_lr))
    opt_main = torch.optim.Adam(main, lr=float(cfg.train.lr))
    return opt_main, opt_curv


def cosine_warmup(total, warm):
    def f(step):
        if step < warm:
            return (step + 1) / max(warm, 1)
        prog = (step - warm) / max(total - warm, 1)
        return 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))
    return f


def contrastive_loss(model, batch, out, cfg):
    """Uncertainty-aware contrastive term modelled on UKT: positive view = random interactions dropped,
    hard negative = random responses flipped; similarity = −W2² between sequence-level Gaussian states."""
    frac = float(cfg.loss.con_aug_frac)
    valid = batch["valid"]
    drop = (torch.rand(valid.shape, device=valid.device) < frac) & valid
    drop[:, 0] = False
    pos = model(batch, drop_mask=drop)
    flip = (torch.rand(valid.shape, device=valid.device) < frac) & valid
    nb = dict(batch)
    nb["r"] = torch.where(flip, 1 - batch["r"], batch["r"])
    neg = model(nb)

    def pool(o, m):
        m = m.float().unsqueeze(-1)
        den = m.sum(1).clamp_min(1)
        return (o["mu_u"] * m).sum(1) / den, (o["sd_u"] * m).sum(1) / den
    m0 = valid
    a_mu, a_sd = pool(out, m0)
    p_mu, p_sd = pool(pos, m0 & ~drop)
    n_mu, n_sd = pool(neg, m0)
    d = a_mu.shape[-1]
    T = float(cfg.loss.con_temperature)
    w2 = lambda m1, s1, m2, s2: ((m1.unsqueeze(1) - m2.unsqueeze(0)).pow(2).sum(-1) + (s1.unsqueeze(1) - s2.unsqueeze(0)).pow(2).sum(-1)) / math.sqrt(d)  # noqa: E731
    sim_pos = -w2(a_mu, a_sd, p_mu, p_sd) / T                          # [B, B] (diagonal = positives)
    sim_neg = -((a_mu - n_mu).pow(2).sum(-1) + (a_sd - n_sd).pow(2).sum(-1)) / math.sqrt(d) / T  # [B]
    logits = torch.cat([sim_pos, sim_neg.unsqueeze(1)], 1)
    target = torch.arange(len(a_mu), device=a_mu.device)
    return F.cross_entropy(logits, target)


@torch.no_grad()
def estimate_theta(model, dl, device, pct):
    pred = predict(model, dl, device)
    return float(np.percentile(pred["v"], pct)), pred


def run(cfg, dataset, seed, exp, device=None, eval_only=False):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = bool(cfg.hardware.allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(cfg.hardware.allow_tf32)
        torch.backends.cudnn.benchmark = bool(cfg.hardware.cudnn_benchmark)
    outdir = os.path.join(cfg.project.output_root, exp, dataset, f"seed{seed}")
    os.makedirs(outdir, exist_ok=True)
    if os.path.exists(os.path.join(outdir, "metrics.json")) and not cfg.get("force", False):
        print(f"[train] {exp}/{dataset}/seed{seed} already done -> skip")
        return
    save_json(cfg.to_dict(), os.path.join(outdir, "config.json"))
    set_seed(seed)
    data, graph, flat, model, head = setup(cfg, dataset, seed, device)
    L = int(cfg.data.max_len)
    tu = float(cfg.data.time_unit_seconds)
    nw = int(cfg.hardware.num_workers) if device.startswith("cuda") else 0
    pin = bool(cfg.hardware.pin_memory) and device.startswith("cuda")
    train_learners = train_mask(cfg, data, seed)
    w_tr = make_windows(flat, 0, L, train_learners)
    w_va = make_windows(flat, 1, L)
    w_te = make_windows(flat, 2, L)
    w_tr, w_va, w_te = debug_limit(cfg, w_tr, w_va, w_te)
    bs = int(cfg.train.batch_size)
    dl_tr = loader(flat, w_tr, L, tu, bs, True, nw, pin, seed)
    dl_va = loader(flat, w_va, L, tu, 4 * bs, False, nw, pin, seed)
    dl_te = loader(flat, w_te, L, tu, 4 * bs, False, nw, pin, seed)
    mcfg = cfg.model
    pct = float(mcfg.theta_percentile)
    ckpt = os.path.join(outdir, "ckpt.pt")
    hist = []

    # transfer (Table D30): initialise from a source-dataset checkpoint; vocabulary-dependent parameters
    # (concept tangent parameters, item embeddings, candidate tables) are dataset specific and re-initialised
    if cfg.get("init_from"):
        sd = torch.load(cfg.init_from, map_location=device, weights_only=False)["model"]
        own = model.state_dict()
        skip = {"v_c", "item_emb.weight", "cand", "cand_mask"}
        part = {k: v for k, v in sd.items() if k not in skip and k in own and own[k].shape == v.shape}
        model.load_state_dict(part, strict=False)
        print(f"[transfer] loaded {len(part)} tensors from {cfg.init_from}")
    if cfg.get("zero_shot"):
        theta0, _ = estimate_theta(model, dl_va, device, pct)
        torch.save({"model": model.state_dict(), "theta": theta0, "epoch": 0}, ckpt)
        eval_only = True

    if not eval_only:
        opt_main, opt_curv = make_optimizer(cfg, model)
        E = int(cfg.train.epochs)
        steps = E * len(dl_tr)
        sched = [torch.optim.lr_scheduler.LambdaLR(o, cosine_warmup(steps, int(float(cfg.train.lr_warmup_ratio) * steps)))
                 for o in (opt_main, opt_curv)]
        theta, _ = estimate_theta(model, dl_va, device, pct)  # θ initialised before training
        best, best_state = -1.0, None
        hyper_ids = set(id(p) for p in model.hyperbolic_params())
        epoch_lr = None
        start_ep = 1
        last = os.path.join(outdir, "last.pt")
        if os.path.exists(last):  # resume after an interruption (state saved at the end of every epoch)
            try:
                rs = torch.load(last, map_location=device, weights_only=False)
                model.load_state_dict(rs["model"]); opt_main.load_state_dict(rs["opt_main"]); opt_curv.load_state_dict(rs["opt_curv"])
                for sc, sd in zip(sched, rs["sched"]):
                    sc.load_state_dict(sd)
                theta, best, hist, start_ep = rs["theta"], rs["best"], rs["hist"], rs["epoch"] + 1
                torch.set_rng_state(rs["rng_torch"]); np.random.set_state(rs["rng_np"])
                if torch.cuda.is_available() and rs.get("rng_cuda") is not None:
                    torch.cuda.set_rng_state_all(rs["rng_cuda"])
                print(f"[{exp}/{dataset}/s{seed}] resuming from epoch {start_ep}", flush=True)
            except Exception as e:
                print(f"[{exp}/{dataset}/s{seed}] could not resume ({e}); starting from scratch", flush=True)
                start_ep, hist, best = 1, [], -1.0
        for ep in range(start_ep, E + 1):
            warm = ep <= int(cfg.train.warmup_epochs)
            # two stages: curvature warmup (epochs 1-24) and joint training of all parameters (epoch 25+)
            for p in model.parameters():
                p.requires_grad_(True)
            if warm:
                if cfg.train.warmup_mode == "freeze_curvature":
                    for p in model.curvature_params():
                        p.requires_grad_(False)
                elif cfg.train.warmup_mode == "hyperbolic_only":
                    for p in model.parameters():
                        p.requires_grad_(id(p) in hyper_ids)
            mode = cfg.reasoning.train_mode
            set_retrieved(head, model)
            if mode == "epoch":
                epoch_lr = _epoch_reason_table(model, head, flat, dl_tr, device, mcfg)
            model.train()
            t0, tot, nb = time.time(), 0.0, 0
            g0 = head.stats["gen_seconds"]
            for batch in dl_tr:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                out = model(batch)
                s = batch["score"] & batch["valid"]
                ll, v, y = out["logit_light"][s], out["v"][s], batch["r"][s].float()
                # ℓ_reason from the frozen head, held constant (outside the computation graph)
                with torch.no_grad():
                    if mode == "batch":
                        if model.K > float(mcfg.B0) * (1 - float(mcfg.rho)):
                            set_retrieved(head, model)
                        pl = torch.sigmoid(probit_logit(ll, v, float(mcfg.probit_coef), bool(mcfg.probit))).cpu().numpy()
                        lr_np = head.query(batch["c"][s].cpu().numpy(), pl, v.cpu().numpy())
                        lr = torch.from_numpy(lr_np).to(device).float()
                        lr = torch.where(torch.isnan(lr), ll.detach(), lr)
                    elif mode == "epoch":
                        lr = torch.from_numpy(epoch_lr[batch["gid"][s].cpu().numpy()]).to(device).float()
                        lr = torch.where(torch.isnan(lr), ll.detach(), lr)
                    else:
                        lr = ll.detach()
                g = soft_gate(v, theta, float(mcfg.gate_temp))                 # Eq. (10) soft gate
                lmix = (1 - g) * ll + g * lr
                z = probit_logit(lmix, v, float(mcfg.probit_coef), bool(mcfg.probit))  # Eq. (8)
                p = torch.sigmoid(z)
                loss = F.binary_cross_entropy_with_logits(z, y)
                loss = loss + float(cfg.loss.lambda_c) * (p - y).pow(2).mean()          # Brier
                loss = loss + float(cfg.loss.lambda_var) * (v - 1.0).pow(2).mean()      # variance anchor
                loss = loss + float(cfg.loss.lambda_gate) * g.mean()                   # gate penalty
                if float(cfg.loss.beta) > 0:
                    loss = loss + float(cfg.loss.beta) * contrastive_loss(model, batch, out, cfg)
                opt_main.zero_grad(set_to_none=True)
                opt_curv.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))
                opt_main.step()
                sched[0].step()
                if not (warm and cfg.train.warmup_mode == "freeze_curvature"):
                    opt_curv.step()
                sched[1].step()  # schedule advances every step so the curvature lr follows the same cosine curve
                tot += float(loss.detach())
                nb += 1
            # θ re-estimated after every epoch as the 80th percentile of v on the validation split
            theta, vpred = estimate_theta(model, dl_va, device, pct)
            vy = vpred["y"]
            vpl = light_prob(vpred, mcfg)
            val_light = auc(vy, vpl)
            set_retrieved(head, model)
            if cfg.train.select_metric == "val_auc_gated":
                vroute = vpred["v"] > theta
                vlr = reason_logits(head, flat.c[vpred["gid"]], vpl, vpred["v"], vroute)
                val_sel = auc(vy, sigmoid(mix(vpred, vlr, vroute, mcfg)))
            else:
                val_sel = val_light
            rec = {"epoch": ep, "stage": "warmup" if warm else "joint", "loss": tot / max(nb, 1), "theta": theta,
                   "val_auc_light": val_light, "val_auc_selected": val_sel, "curvature": float(model.curvature.item()),
                   "a": (model.a * model.slope_mask).tolist(), "secs": time.time() - t0,
                   "reasoning_secs": head.stats["gen_seconds"] - g0}
            hist.append(rec)
            print(f"[{exp}/{dataset}/s{seed}] ep{ep:02d} {rec['stage']} loss={rec['loss']:.4f} θ={theta:.4f} "
                  f"valAUC(light)={val_light:.4f} valAUC(sel)={val_sel:.4f} κ={rec['curvature']:.3f} ({rec['secs']:.0f}s)", flush=True)
            if val_sel > best:
                best = val_sel
                best_state = {"model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                              "theta": theta, "epoch": ep}
                _atomic_save(best_state, ckpt)
            _atomic_save({"model": model.state_dict(), "opt_main": opt_main.state_dict(), "opt_curv": opt_curv.state_dict(),
                          "sched": [sc.state_dict() for sc in sched], "theta": theta, "best": best, "hist": hist, "epoch": ep,
                          "rng_torch": torch.get_rng_state(), "rng_np": np.random.get_state(),
                          "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, last)
        save_json(hist, os.path.join(outdir, "history.json"))

    st = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(st["model"])
    theta = float(st["theta"])  # test-time θ = value computed for the selected checkpoint
    val_pred = predict(model, dl_va, device)
    test_pred = predict(model, dl_te, device)
    res = full_eval(cfg, model, head, flat, data, theta, val_pred, test_pred, outdir,
                    gate_study=bool(cfg.get("gate_study", True)), device=device, test_dl=dl_te)
    res["selected_epoch"] = int(st["epoch"])
    res["seed"], res["dataset"], res["exp"] = int(seed), dataset, exp
    hpath = os.path.join(outdir, "history.json")
    if os.path.exists(hpath):
        res["train_gpu_hours_excl_reasoning"] = float(sum(h["secs"] - h.get("reasoning_secs", 0.0) for h in json.load(open(hpath)))) / 3600.0
    res["graph_fill_rate"] = float(graph["fill"])
    res["n_params_trainable"] = int(sum(p.numel() for p in model.parameters()))
    if cfg.get("measure_latency", False):
        from .data import WindowDataset
        res["latency"] = measure_latency(model, head, WindowDataset(flat, w_te, L, tu), device,
                                         int(cfg.eval.latency_samples), theta, mcfg,
                                         thresholds=[float(np.quantile(val_pred["v"], q)) for q in cfg.eval.thresholds_curve])
    save_json(res, os.path.join(outdir, "metrics.json"))
    if os.path.exists(os.path.join(outdir, "last.pt")):
        os.remove(os.path.join(outdir, "last.pt"))
    print(f"[{exp}/{dataset}/s{seed}] TEST  light AUC={res['light']['auc']:.4f}  gated AUC={res['gated']['auc']:.4f} "
          f"always AUC={res['always']['auc']:.4f}  gated ECE={100*res['gated']['ece']:.2f}e-2  call rate={res['call_rate']:.3f}")
    return res


@torch.no_grad()
def _epoch_reason_table(model, head, flat, dl, device, mcfg):
    pred = predict(model, dl, device)
    out = np.full(flat.n, np.nan)
    pl = light_prob(pred, mcfg)
    out[pred["gid"]] = head.query(flat.c[pred["gid"]], pl, pred["v"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper.yaml")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exp", default="full")
    ap.add_argument("--device", default=None)
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    ov = dict(EXPERIMENTS.get(a.exp, {}).get("overrides", {}))
    cfg = load_config(a.config, ov)
    if a.overrides:
        cfg = load_config(a.config, list(f"{k}={json.dumps(v)}" for k, v in ov.items()) + a.overrides)
    run(cfg, a.dataset, a.seed, a.exp, a.device, a.eval_only)


if __name__ == "__main__":
    main()
