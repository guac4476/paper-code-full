"""Environment check and one-time preparation before the parallel runs.

    python -m grace.doctor --config configs/paper.yaml
"""
from __future__ import annotations

import argparse
import importlib
import os
import shutil
import sys
import time


def _ok(msg):
    print(f"  [ok]   {msg}")


def _warn(msg):
    print(f"  [WARN] {msg}")


def check(cfg) -> bool:
    print("[doctor] environment check")
    good = True
    print(f"  python {sys.version.split()[0]}")
    for mod in ("torch", "numpy", "pandas", "scipy", "sklearn", "yaml", "transformers", "geoopt", "gdown"):
        try:
            m = importlib.import_module(mod)
            _ok(f"{mod} {getattr(m, '__version__', '')}")
        except Exception as e:
            good = False
            _warn(f"{mod} missing ({e}); run: pip install -r requirements.txt")
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                _ok(f"GPU {i}: {p.name}, {p.total_memory / 2**30:.0f} GB")
                if p.total_memory < 30 * 2**30:
                    _warn("GPU has < 30 GB; TGMN/BDGKT on Junyi may need a smaller batch_size in configs/baselines.yaml")
        else:
            _warn("no CUDA GPU found: everything runs on CPU (very slow; the paper used A100-40GB GPUs)")
    except Exception:
        pass
    if cfg.reasoning.backend in ("auto", "vllm"):
        try:
            import vllm  # noqa: F401
            _ok(f"vllm {vllm.__version__}")
        except Exception:
            _warn("vllm not importable: the reasoning head falls back to transformers.generate (correct but much slower)")
    free = shutil.disk_usage(os.path.abspath(".")).free / 2**30
    (_ok if free > 150 else _warn)(f"free disk {free:.0f} GB (raw data ~25 GB, checkpoints/predictions ~100 GB for the full run)")
    raw = os.path.join(cfg.project.data_root, "raw")
    for d in list(cfg.project.datasets) + list(cfg.project.external_datasets or []):
        p = os.path.join(raw, d)
        (_ok if os.path.isdir(p) and os.listdir(p) else _warn)(f"dataset {d}: {'present' if os.path.isdir(p) and os.listdir(p) else 'not downloaded yet'}")
    return good


def prepare(cfg, datasets):
    """Download LM weights once and build every dataset's default candidate table (LM semantic edges) once, so that
    parallel jobs never download or embed concurrently."""
    from .offline_graph import build_candidate_table
    from .preprocess import load_processed
    try:
        from huggingface_hub import snapshot_download
        models = {cfg.reasoning.model, cfg.graph.embed_model} | set(cfg.raters.models)
        for m in models:
            for attempt in range(3):
                try:
                    # skip duplicate weight formats (e.g. Mistral's consolidated.safetensors, *.pth, GGUF)
                    snapshot_download(m, ignore_patterns=["consolidated*", "*.pth", "*.gguf", "original/*",
                                                          "*.bin" if m != cfg.graph.embed_model else "__none__"])
                    print(f"[prepare] model {m} cached")
                    break
                except Exception as e:
                    print(f"[prepare] download of {m} failed ({e}); retry {attempt + 1}/3")
                    time.sleep(20)
    except ImportError:
        pass
    for d in datasets:
        data = load_processed(cfg, d)
        build_candidate_table(data, cfg.graph, os.path.join(cfg.project.data_root, "processed"))


def main():
    from .config import load_config
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper.yaml")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    check(load_config(a.config, a.overrides))


if __name__ == "__main__":
    main()
