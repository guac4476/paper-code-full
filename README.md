# GRACE-KT

English 

Reproduction code for **GRACE-KT: Allocating Retrieval and Reasoning by Concept Depth and Predictive Uncertainty in Knowledge Tracing**.
One command downloads the data, trains GRACE-KT and the 21 baselines, runs every experiment in the paper and writes all
tables and figures.

---

## Requirements

- Linux with one or more NVIDIA GPUs (the paper used A100-40GB). Windows works via `run_all.bat`.
- Python 3.10–3.12 recommended (vLLM supports these best).
- About 150 GB of free disk space: about 25 GB of raw data, about 35 GB of model weights, and checkpoints and predictions.
- Internet access for the first run (datasets and models are downloaded automatically).

## Quick start

```bash
git clone <your-repo-url> GRACE-KT
cd GRACE-KT
bash run_all.sh
```

On Windows, double-click `run_all.bat`.

That is all. At startup the script asks one question:

```
Download the official ASSIST2017 and Junyi files from Hugging Face? [y/N]
```

ASSIST2017 and Junyi are not offered as direct downloads by their owners (sign-up / account pages). Their official
original files can be downloaded from Hugging Face and are checked by SHA-256 against the official files.

- **Answer `y`** to download them automatically. By doing so you accept their terms: Junyi is for non-commercial use
  only and requires citing Chang, Hsu & Chen, EDM 2015; ASSIST2017 requires citing the ASSISTments data.
- **Answer `N`** to place the files yourself (the script prints where they go).

To skip the question, for example on a server without a terminal:

```bash
GRACE_ALLOW_HF=1 bash run_all.sh      # or: python run_all.py --allow_hf
```

## What `run_all.sh` does

1. **Install.** `install.sh` installs vLLM (on GPU machines), then `requirements.txt`, then runs the environment check
   `python -m grace.doctor`.
2. **Preflight.** `python run_all.py --preflight` runs **every** experiment on a small slice of the real data (2 seeds,
   2 epochs). It catches environment or data problems before the long run. Results go to `outputs_preflight/` and are
   not paper numbers. If any preflight job fails, the script stops here.
3. **Full reproduction.** `python run_all.py` writes:
   - `outputs/REPORT.md`: Tables 1–7 and D1–D31
   - `outputs/figures/`: Figures 7–11 and D1
   - `outputs/logs/`: one log per job

## Resuming

Just run the same command again. Every job saves progress after each epoch and resumes from there; finished jobs
(those with `metrics.json`) are skipped. Failed jobs are retried twice automatically.

## Useful commands

```bash
python run_all.py --suite main baselines        # main results only (GRACE-KT + 21 baselines)
python run_all.py --skip_download               # use data already in data/raw
python -m grace.doctor                          # check GPU, vLLM, disk and datasets
python tests_leak.py                            # label-leakage test of all neural baselines
python scripts/make_figures.py                  # regenerate figures only
python -m grace.raters                          # re-run the Table 7 raters only
```

Any configuration value can be overridden on the command line, e.g.

```bash
python run_all.py --suite main reasoning.train_mode=epoch
```

All settings are in `configs/paper.yaml`. Each value is tagged `[paper]` (taken from the paper), `[impl]` (not given
in the paper, chosen here) or `[hw]` (speed only).

## Datasets

All datasets are downloaded and preprocessed automatically.

| Dataset    | Source                                       | After preprocessing (learners / interactions / concepts) |
| ---------- | -------------------------------------------- | -------------------------------------------------------- |
| ASSIST2009 | official file, SHA-256 checked               | 3,644 / 281,890 / 112                                    |
| ASSIST2017 | official file via Hugging Face (answer `y`)  | 1,708 / 936,572 / 102                                    |
| Junyi 2015 | official files via Hugging Face (answer `y`) | 59,874 / 8,801,965 / 722                                 |
| EdNet-KT1  | official link                                | 19,841 / 2,308,467 / 188                                 |
| XES3G5M    | official link                                | 18,066 / 5,492,238 / 798                                 |

If you answered `N`, put the files in `data/raw/<dataset>/`; an official archive can be dropped in as-is and is
unpacked automatically. Then run the script again.

##
