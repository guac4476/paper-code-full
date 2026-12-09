"""Table D30: cross-dataset transfer, zero-shot (ZS) and after fine-tuning on 10% of the target training data (FT).
Source models are the trained 'full' checkpoints.

    python scripts/transfer.py --config configs/paper.yaml
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grace.config import load_config  # noqa: E402
from grace.experiments import TRANSFER  # noqa: E402
from grace.train import run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper.yaml")
    ap.add_argument("--ft_epochs", type=int, default=20)   # [impl] fine-tuning length is not given in the paper
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    base = load_config(a.config, a.overrides)
    from grace.preprocess import processed_path
    for src, tgt in TRANSFER:
        raw = os.path.join(base.project.data_root, "raw", tgt)
        if not (os.path.exists(processed_path(base, tgt)) or (os.path.isdir(raw) and os.listdir(raw))):
            print(f"[transfer] target dataset {tgt} not available; skip {src} -> {tgt}")
            continue
        for seed in a.seeds or base.project.seeds:
            ck = os.path.join(base.project.output_root, "full", src, f"seed{seed}", "ckpt.pt")
            if not os.path.exists(ck):
                print(f"[transfer] missing source checkpoint {ck}; skip")
                continue
            zs = load_config(a.config, list(a.overrides) + [f"init_from={ck}", "zero_shot=true", "gate_study=false"])
            run(zs, tgt, seed, f"transfer_zs_{src}_to_{tgt}")
            ft = load_config(a.config, list(a.overrides) + [f"init_from={ck}", "train.train_fraction=0.1",
                                                            f"train.epochs={a.ft_epochs}", "train.warmup_epochs=0", "gate_study=false"])
            run(ft, tgt, seed, f"transfer_ft_{src}_to_{tgt}")


if __name__ == "__main__":
    main()
