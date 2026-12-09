#!/usr/bin/env python
"""One-click reproduction of GRACE-KT.

    python run_all.py                       # everything, paper configuration, all GPUs
    python run_all.py --suite main          # only the main result (Tables 2-4, 6, 7, D1-D14, D17, D23, D25, D27)
    python run_all.py --suite main ablation rq3 rq5 extra

Steps: download -> preprocess -> offline graph (inside training) -> train/evaluate every
(experiment, dataset, seed) in parallel across GPUs -> reasoning-chain study, transfer -> report.
Runs that already have metrics.json are skipped, so the script can be restarted at any time.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def gpus():
    try:
        import torch
        return list(range(torch.cuda.device_count()))
    except Exception:
        return []


def schedule(jobs, devices, logdir, retries=2):
    """Run jobs (list of argv lists) with one job per device at a time. A failed job is re-queued up to `retries`
    times; every job resumes from its last finished epoch, so a retry does not repeat finished work."""
    os.makedirs(logdir, exist_ok=True)
    running = {}
    queue = list(jobs)
    slots = devices if devices else [None]
    failed = []
    tries = {}
    while queue or running:
        for dv in slots:
            if dv in running or not queue:
                continue
            name, argv = queue.pop(0)
            env = dict(os.environ)
            if dv is not None and not str(dv).startswith("cpu"):
                env["CUDA_VISIBLE_DEVICES"] = str(dv)
            log = open(os.path.join(logdir, name + ".log"), "a")
            log.write(f"\n===== attempt {tries.get(name, 0) + 1}: {' '.join(argv)}\n")
            log.flush()
            print(f"[run_all] start {name} on {('GPU ' + str(dv)) if (dv is not None and not str(dv).startswith('cpu')) else 'CPU'}", flush=True)
            running[dv] = (name, subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), log)
        for dv, (name, p, log) in list(running.items()):
            if p.poll() is not None:
                log.close()
                why = "" if p.returncode == 0 else (" exit -9: killed by the OS, usually out of memory" if p.returncode in (-9, 137) else f" exit {p.returncode}")
                print(f"[run_all] {'done' if p.returncode == 0 else 'FAILED'} {name}{why} (log: {os.path.join(logdir, name + '.log')})", flush=True)
                if p.returncode != 0:
                    tries[name] = tries.get(name, 0) + 1
                    if tries[name] <= retries:
                        print(f"[run_all] retrying {name} ({tries[name]}/{retries})", flush=True)
                        queue.append((name, p.args))
                    else:
                        failed.append(name)
                del running[dv]
        time.sleep(2)
    return failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper.yaml")
    ap.add_argument("--suite", nargs="+", default=["main", "baselines", "ablation", "rq3", "rq5", "extra", "baselines_extra"])
    ap.add_argument("--bconfig", default="configs/baselines.yaml")
    ap.add_argument("--skip_download", action="store_true")
    ap.add_argument("--preflight", action="store_true",
                    help="run EVERY experiment on a small subset of the real data (2 seeds, 2 epochs, 32 windows) to surface "
                         "errors before the long run; results go to outputs_preflight/ and are not paper numbers")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--allow_hf", action="store_true",
                    help="also fetch the official original ASSIST2017 and Junyi files from Hugging Face (SHA-256 verified) "
                         "instead of the sign-up / account pages; "
                         "use only if the dataset's terms allow it for you")
    ap.add_argument("--cpu_jobs", type=int, default=1, help="parallel jobs when no GPU is present")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    from grace.config import load_config
    from grace.experiments import EXPERIMENTS

    if a.preflight:
        a.overrides = [f"project.output_root=outputs_preflight", "project.seeds=[0,1]", "train.epochs=2",
                       "train.warmup_epochs=1", "debug.max_train_windows=32", "debug.max_eval_windows=32",
                       "eval.bootstrap=20", "eval.latency_samples=3", "eval.mc_dropout_passes=2", "eval.audit_samples=5",
                       # tiny judges exercise the real rater path without downloading the two 7-8B models
                       "raters.models=[Qwen/Qwen2.5-0.5B-Instruct,HuggingFaceTB/SmolLM2-360M-Instruct]",
                       "raters.max_new_tokens=96"] + list(a.overrides)
    if a.allow_hf:
        os.environ["GRACE_ALLOW_HF"] = "1"
    cfg = load_config(os.path.join(ROOT, a.config) if not os.path.isabs(a.config) else a.config, a.overrides)
    os.chdir(ROOT)
    py = sys.executable
    from grace.doctor import check
    check(cfg)
    if a.preflight:  # small baseline protocol: 2 grid points (tuning path), 1 epoch
        import yaml
        b = yaml.safe_load(open(a.bconfig))
        b["train"].update({"max_epochs": 1, "patience": 1})
        b["grids"] = {k: v[:2] for k, v in b["grids"].items()}
        for k, g in b["grids"].items():
            for x in g:
                if "pretrain_steps" in x:
                    x["pretrain_steps"] = 20
                if "n_iter" in x:
                    x.update({"n_iter": 5, "restarts": 1})
        os.makedirs(cfg.project.output_root, exist_ok=True)
        a.bconfig = os.path.join(cfg.project.output_root, "baselines_preflight.yaml")
        yaml.safe_dump(b, open(a.bconfig, "w"))
    datasets = list(cfg.project.datasets) + list(cfg.project.external_datasets or [])

    # 1) download
    available = []
    if a.skip_download:
        from grace.preprocess import processed_path
        available = [d for d in datasets if os.path.exists(processed_path(cfg, d)) or
                     (os.path.isdir(os.path.join(cfg.project.data_root, "raw", d)) and os.listdir(os.path.join(cfg.project.data_root, "raw", d)))]
        print(f"[run_all] --skip_download: using {available}")
    else:
        from grace.download import SOURCES, download, raw_dir
        for d in datasets:
            ok = download(d, cfg.project.data_root)
            if ok or all(os.path.exists(os.path.join(raw_dir(cfg.project.data_root, d), f)) for f in SOURCES[d]["files"]):
                available.append(d)
        missing = [d for d in datasets if d not in available]
        if missing:
            print(f"\n[run_all] WARNING: {missing} not available (manual download needed, see messages above). "
                  f"Continuing with {available}; re-run this script after placing the files.\n")

    # 2) preprocess
    from grace.preprocess import processed_path, save_processed
    for d in available:
        if not os.path.exists(processed_path(cfg, d)):
            save_processed(cfg, d)

    # 2b) prepare shared artefacts once, before parallel jobs: LM weights, LM concept embeddings, candidate tables
    from grace.doctor import prepare
    prepare(cfg, available)

    # 3) training/evaluation jobs
    jobs = []
    ov = [f"{x}" for x in a.overrides]
    for exp, spec in EXPERIMENTS.items():
        if spec["suite"] not in a.suite:
            continue
        exp_name = spec.get("exp_name", exp)
        ds_list = spec["datasets"]
        for d in ds_list:
            if d not in available:
                continue
            for s in cfg.project.seeds:
                extra = list(ov)
                if exp_name == "full" and d == "ednet" and s == cfg.project.seeds[0]:
                    extra.append("measure_latency=true")   # Table 6 / D23 latency on EdNet-KT1
                extra += [f"{k}={json.dumps(v)}" for k, v in spec["overrides"].items()]
                argv = [py, "-m", "grace.train", "--config", a.config, "--dataset", d, "--seed", str(s), "--exp", exp_name] + extra
                jobs.append((f"{exp_name}__{d}__s{s}", argv))
    # baselines (each job tunes on the validation split with seed 0, then runs every seed)
    bjobs2 = []
    if "baselines" in a.suite or "baselines_extra" in a.suite:
        bcfg = load_config(a.bconfig)
        brun = lambda m, d, exp, extra=None, more=None: (f"bl_{exp}__{m}__{d}", [py, "-m", "grace.baselines.run", "--config", a.config,  # noqa: E731
                                                                               "--bconfig", a.bconfig, "--method", m, "--dataset", d, "--exp", exp] + (more or []) + ov + (extra or []))
        if "baselines" in a.suite:
            for d in [x for x in cfg.project.datasets if x in available]:
                for m in bcfg.main_methods:
                    extra = ["measure_latency=true"] if (d == "ednet" and m in bcfg.latency_methods) else []
                    jobs.append(brun(m, d, "main", extra))
            if "xes3g5m" in available:
                for m in bcfg.xes3g5m_methods:
                    jobs.append(brun(m, "xes3g5m", "main"))
        if "baselines_extra" in a.suite:   # phase 2: needs the tuned configurations of phase 1
            for d in [x for x in cfg.project.datasets if x in available]:
                for m in bcfg.pykt_protocol_methods:
                    bjobs2.append(brun(m, d, "pykt", ["data.split_protocol=pykt"], ["--hp_from", "main"]))
            if "junyi" in available:
                for m in bcfg.noise_methods:
                    for n in (10, 20, 30):
                        bjobs2.append(brun(m, "junyi", f"noise{n}", [f"graph.noise_frac={n / 100}"], ["--hp_from", "main"]))
            for d, ms_ in dict(bcfg.fraction_methods).items():
                if d in available:
                    for m in ms_:
                        for f in (10, 25, 50, 75):
                            bjobs2.append(brun(m, d, f"frac{f}", [f"train.train_fraction={f / 100}"], ["--hp_from", "main"]))
            from grace.experiments import TRANSFER
            for m in bcfg.transfer_methods:
                for src, tgt in TRANSFER:
                    if src in available and tgt in available:
                        bjobs2.append(brun(m, tgt, f"transfer_zs_{src}_to_{tgt}", None, ["--hp_from", "main", "--init_from_exp", src, "--zero_shot"]))
                        bjobs2.append(brun(m, tgt, f"transfer_ft_{src}_to_{tgt}", ["train.train_fraction=0.1"], ["--hp_from", "main", "--init_from_exp", src, "--max_epochs", "20"]))
    phase2 = [j for j in jobs if j[0].startswith("pykt_protocol__")] + bjobs2
    jobs = [j for j in jobs if not j[0].startswith("pykt_protocol__")]
    # main-suite jobs first
    jobs.sort(key=lambda j: (0 if j[0].startswith("full__") else (1 if j[0].startswith("bl_main") else 2)))
    devs = gpus() or ([f"cpu{i}" for i in range(a.cpu_jobs)] if a.cpu_jobs > 1 else [])
    print(f"[run_all] {len(jobs)} runs (+{len(phase2)} dependent runs) on {len(devs) or 1} device(s)")
    logdir = os.path.join(cfg.project.output_root, "logs")
    failed = schedule(jobs, devs, logdir, a.retries)
    if phase2:
        failed += schedule(phase2, devs, logdir, a.retries)

    # 4) studies that re-use trained checkpoints
    phase3 = []
    if "extra" in a.suite:
        if "ednet" in available:
            phase3.append(("chains_study__ednet", [py, "scripts/chains_study.py", "--config", a.config, "--dataset", "ednet"] + ov))
        ft = ["--ft_epochs", "1"] if a.preflight else []
        phase3.append(("transfer__grace", [py, "scripts/transfer.py", "--config", a.config] + ft + ov))
    if "main" in a.suite:   # Table 7: two raters score the seed-0 prescription sample
        phase3.append(("table7_raters", [py, "-m", "grace.raters", "--config", a.config] + ov))
    if phase3:
        failed += schedule(phase3, devs[:1] if devs else [], logdir, a.retries)

    # 5) report and figures
    for name, argv in (("report", [py, "-m", "grace.report", "--config", a.config] + ov),
                       ("figures", [py, "scripts/make_figures.py", "--config", a.config] + ov)):
        rc = subprocess.call(argv)
        if rc != 0:
            failed.append(name)
    if failed:
        print(f"[run_all] failed runs: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
