"""Table D24 / Fig. 10e: number of sampled reasoning chains (1, 3, 5) and the effect of conditioning the
head on the light-head state, on the routed subset of EdNet-KT1 (gated at p80). Re-uses the trained
checkpoints of the 'full' experiment.

    python scripts/chains_study.py --config configs/paper.yaml --dataset ednet
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grace.config import load_config  # noqa: E402
from grace.data import loader, make_windows  # noqa: E402
from grace.evaluate import final_logit, light_prob, mix, predict, save_json  # noqa: E402
from grace.metrics import auc, sigmoid  # noqa: E402
from grace.reasoning import ReasoningHead  # noqa: E402
from grace.train import setup  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper.yaml")
    ap.add_argument("--dataset", default="ednet")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = {}
    for seed in a.seeds or cfg.project.seeds:
        d = os.path.join(cfg.project.output_root, "full", a.dataset, f"seed{seed}")
        if not os.path.exists(os.path.join(d, "ckpt.pt")):
            continue
        data, graph, flat, model, _ = setup(cfg, a.dataset, seed, dev)
        st = torch.load(os.path.join(d, "ckpt.pt"), map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        theta = float(st["theta"])
        L, tu = int(cfg.data.max_len), float(cfg.data.time_unit_seconds)
        pred = predict(model, loader(flat, make_windows(flat, 2, L), L, tu, 256, False), dev)
        c, y, v = flat.c[pred["gid"]], pred["y"], pred["v"]
        pl = light_prob(pred, model.cfg)
        route = v > theta
        for chains in (1, 3, 5):
            for incl in (True, False):
                head = ReasoningHead(cfg.reasoning, data["concept_names"], graph["C"], graph["M"], graph["rel"],
                                     cache_path=None,  # uncached so that tokens and parse failures are measured
                                     chains=chains, include_light_state=incl)
                lr = np.full(len(y), np.nan)
                lr[route] = head.query(c[route], pl[route], v[route])
                pg = sigmoid(mix(pred, lr, route, model.cfg))
                st_ = head.stats
                k = f"chains{chains}_{'default' if incl else 'alone'}"
                res.setdefault(k, []).append({
                    "auc_overall": auc(y, pg), "auc_routed": auc(y[route], pg[route]),
                    "parse_fail_rate": st_["parse_fail"] / max(st_["chains"], 1),
                    "tokens_per_call": st_["tokens"] / max(st_["calls"], 1),
                    "latency_one_call_ms": 1000 * head.time_single_call(int(c[route][0]), float(pl[route][0]), float(v[route][0])) if route.any() else None})
    out = os.path.join(cfg.project.output_root, "chains_study", a.dataset)
    os.makedirs(out, exist_ok=True)
    save_json(res, os.path.join(out, "chains.json"))
    print(json.dumps({k: {m: float(np.mean([r[m] for r in v if r[m] is not None])) for m in v[0]} for k, v in res.items()}, indent=2))


if __name__ == "__main__":
    main()
