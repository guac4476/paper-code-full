"""Leakage test on a real dataset: changing responses at positions >= t0 must not change any neural baseline's
predictions at positions <= t0.

    python tests_leak.py                                  # uses the first preprocessed dataset among the four
    python tests_leak.py project.data_root=/path/to/data  # config overrides as for run_all.py
"""
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grace.baselines.models import NEURAL  # noqa: E402
from grace.baselines.run import dataset_info  # noqa: E402
from grace.config import load_config  # noqa: E402
from grace.data import Flat, loader, make_windows  # noqa: E402
from grace.preprocess import load_processed, processed_path  # noqa: E402

cfg = load_config("configs/paper.yaml", sys.argv[1:])
b = yaml.safe_load(open("configs/baselines.yaml"))
ds = next((d for d in ("assist2017", "assist2009", "ednet", "junyi") if os.path.exists(processed_path(cfg, d))), None)
if ds is None:
    sys.exit("no preprocessed dataset found: run `python -m grace.preprocess --datasets assist2017` first")
data = load_processed(cfg, ds)
flat = Flat(data)
L = 40
info = dataset_info(data, flat, L)
batch = next(iter(loader(flat, make_windows(flat, 0, L)[:8], L, 60.0, 8, False)))
bad = []
for name, cls in NEURAL.items():
    torch.manual_seed(0)
    m = cls(info, dict(b["grids"][name][0]))
    m.eval()
    with torch.no_grad():
        p1 = m(batch)["prob"]
        for t0 in (5, 17, 30):
            b2 = dict(batch)
            r = batch["r"].clone()
            r[:, t0:] = 1 - r[:, t0:]
            b2["r"] = r
            p2 = m(b2)["prob"]
            d = (p1[:, :t0 + 1] - p2[:, :t0 + 1]).abs().max().item()
            if d > 1e-5:
                bad.append((name, t0, d))
print(f"[{ds}] " + ("LEAK" if bad else "no leakage in any baseline"), bad)
sys.exit(1 if bad else 0)
