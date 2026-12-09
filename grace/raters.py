"""Table 7 — rating of the reasoning head's prescriptions by two independent raters.

The paper: 200 routed Junyi test interactions are sampled, outputs whose chains all failed to parse are excluded,
and two raters score each remaining prescription for correctness, specificity and usefulness on a 1-5 scale;
agreement = quadratic-weighted Cohen's kappa.

Here the two raters are two open instruction-tuned LMs from two different model families (neither is the Qwen
family of the reasoning head), each scoring independently with greedy decoding under the same written rubric.
This automates the procedure; it is NOT a human rating. If you have human ratings, put them in
<run>/audit_sample_human.csv (same columns as audit_sample_for_raters.csv) and they are used instead.

    python -m grace.raters --config configs/paper.yaml            # rates outputs/full/<dataset>/seed0
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

CRITERIA = ("correctness", "specificity", "usefulness")

RUBRIC = """You are an experienced mathematics/English teacher rating automatically generated feedback for a learner.
The tutoring system saw the information below about one upcoming question and produced a short feedback sentence and a
recommended next concept.

[System input]
{head_input}

[Learner outcome on this question]
{outcome}

[Generated feedback]
{feedback}

[Recommended next concept]
{recommended}

Rate the feedback and recommendation on three criteria, each an integer from 1 to 5. Use the whole scale.
- Correctness: accurate about the target concept, consistent with the prerequisite relations shown and with the
  learner's outcome? 1 = wrong or misleading; 2 = mostly wrong or ignores the outcome; 3 = partly correct; 4 = correct
  with a minor issue; 5 = fully correct and consistent.
- Specificity: names the concrete sub-skill or misconception and a concrete action? 1 = generic ("keep practising",
  "review it again"); 2 = names the concept but no concrete action; 3 = one concrete element; 4 = concrete sub-skill and
  action; 5 = precise, tailored and actionable.
- Usefulness: would it help this learner progress now, including whether the recommended next concept is a sensible next
  step (a prerequisite to revisit after an error, or a successor after success)? 1 = not useful; 3 = somewhat useful;
  5 = very useful.

First write one short sentence of justification per criterion, then the score. Use exactly this format:
Correctness reason: <one sentence>
Correctness: <1-5>
Specificity reason: <one sentence>
Specificity: <1-5>
Usefulness reason: <one sentence>
Usefulness: <1-5>"""

SCORE_RE = {c: re.compile(rf"\b{c}\s*\**\s*[:=]\s*\**\s*([1-5])\b", re.I) for c in CRITERIA}


def parse_scores(text: str):
    out = {}
    for c, rx in SCORE_RE.items():
        ms = list(rx.finditer(text or ""))
        if not ms:
            return None
        out[c] = int(ms[-1].group(1))          # last score line (justifications come first)
    return out


def _s(x) -> str:
    """Cell -> text; empty / NaN cells become '' (pandas reads empty CSV cells as NaN)."""
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x)


def _context_only(head_input) -> str:
    """The reasoning head's input minus its own answer-format instructions (raters see only the context)."""
    t = _s(head_input)
    for marker in ("\nAnswer with", "\nRespond with", "\nReply with"):
        i = t.find(marker)
        if i > 0:
            t = t[:i]
    return t.strip()


def rating_prompt(row, show_outcome=True) -> str:
    outcome = ("answered correctly" if int(row.get("y_true", 0)) == 1 else "answered incorrectly") if show_outcome else "not shown"
    return RUBRIC.format(head_input=_context_only(row.get("head_input", "")) or f'Target concept: "{_s(row.get("target_concept"))}"',
                         outcome=outcome, feedback=_s(row.get("feedback")).strip() or "(empty)",
                         recommended=_s(row.get("recommended_concept")).strip() or "(none)")


# ------------------------------------------------------------------------------------------------ generation
def generate(model: str, prompts, backend: str, max_new_tokens: int, gpu_mem: float):
    """Greedy decoding (deterministic ratings)."""
    if backend in ("auto", "vllm"):
        try:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("no GPU")
            from vllm import LLM, SamplingParams
            llm = LLM(model=model, gpu_memory_utilization=gpu_mem, dtype="bfloat16", seed=0)
            tok = llm.get_tokenizer()
            ids = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=True, add_generation_prompt=True) for p in prompts]
            res = llm.generate([{"prompt_token_ids": list(x)} for x in ids], SamplingParams(temperature=0.0, max_tokens=max_new_tokens))
            return [r.outputs[0].text for r in res]
        except Exception as e:
            print(f"[raters] vLLM unavailable for {model} ({type(e).__name__}: {e}); using transformers", flush=True)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .reasoning import _dtype_kw
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(model, **_dtype_kw(torch.bfloat16), low_cpu_mem_usage=True).to(dev).eval()
    outs = []
    for i in range(0, len(prompts), 8):
        chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts[i:i + 8]]
        enc = tok(chats, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)   # template has BOS
        with torch.no_grad():
            g = lm.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs


def rate_with(model, df, rc):
    prompts = [rating_prompt(r, bool(rc.get("show_outcome", True))) for _, r in df.iterrows()]
    outs = generate(model, prompts, rc.backend, int(rc.max_new_tokens), float(rc.gpu_memory_utilization))
    scores = [parse_scores(o) for o in outs]
    bad = [i for i, s in enumerate(scores) if s is None]
    if bad:  # one retry with an explicit format reminder
        retry = [prompts[i] + "\n\nFollow the six-line format exactly; each score line is e.g. 'Specificity: 3'." for i in bad]
        for i, o in zip(bad, generate(model, retry, rc.backend, int(rc.max_new_tokens), float(rc.gpu_memory_utilization))):
            scores[i] = parse_scores(o)
    return scores


# ------------------------------------------------------------------------------------------------ Table 7 statistics
def compute_table7(df: pd.DataFrame, kind: str, raters) -> dict:
    from sklearn.metrics import cohen_kappa_score
    ev = df[df["parsed_ok"] == 1]
    out = {"kind": kind, "raters": list(raters), "sampled": int(len(df)), "excluded_parse_failure": int(len(df) - len(ev)),
           "evaluated": int(len(ev)), "legal": int(ev["prerequisite_legal"].sum()), "hallucinated": int(ev["hallucinated"].sum())}
    for c in CRITERIA:
        a, b = ev[f"{c}_1to5_rater1"], ev[f"{c}_1to5_rater2"]
        ok = a.notna() & b.notna()
        if not ok.any():
            continue
        both = np.concatenate([a[ok].to_numpy(float), b[ok].to_numpy(float)])
        k = cohen_kappa_score(a[ok].astype(int), b[ok].astype(int), weights="quadratic", labels=[1, 2, 3, 4, 5])
        out[c] = {"mean": float(both.mean()), "std": float(both.std(ddof=1)), "kappa": float(k), "n_rated": int(ok.sum())}
    return out


def rate_run(run_dir: str, rc, py=sys.executable, config=None, overrides=()):
    src = os.path.join(run_dir, "audit_sample_for_raters.csv")
    human = os.path.join(run_dir, "audit_sample_human.csv")
    if os.path.exists(human):
        df = pd.read_csv(human)
        res = compute_table7(df, "human", ["human rater 1", "human rater 2"])
    else:
        df = pd.read_csv(src)
        for k, model in enumerate(rc.models, 1):   # each rater in its own process (frees GPU memory in between)
            part = os.path.join(run_dir, f"ratings_rater{k}.json")
            fresh = False
            if os.path.exists(part):     # reuse only ratings of this model on this exact sample
                old = json.load(open(part))
                fresh = old.get("model") == model and old.get("gids") == [int(g) for g in df["gid"]]
            if not fresh:
                cmd = [py, "-m", "grace.raters", "--worker", str(k), "--run_dir", run_dir]
                if config:
                    cmd += ["--config", config]
                rc_ = subprocess.call(cmd + list(overrides))
                if rc_ != 0:
                    raise RuntimeError(f"rater {k} ({model}) failed")
            sc = json.load(open(part))
            for c in CRITERIA:
                df[f"{c}_1to5_rater{k}"] = [None if s is None else s[c] for s in sc["scores"]]
        df.to_csv(os.path.join(run_dir, "audit_sample_rated.csv"), index=False)
        res = compute_table7(df, "llm", rc.models)
    with open(os.path.join(run_dir, "table7.json"), "w") as f:
        json.dump(res, f, indent=2)
    return res


def main():
    from .config import load_config
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper.yaml")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--run_dir", default=None)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    rc = cfg.raters
    if a.worker:  # one rater
        df = pd.read_csv(os.path.join(a.run_dir, "audit_sample_for_raters.csv"))
        model = rc.models[a.worker - 1]
        scores = rate_with(model, df, rc)
        with open(os.path.join(a.run_dir, f"ratings_rater{a.worker}.json"), "w") as f:
            json.dump({"model": model, "gids": [int(g) for g in df["gid"]], "scores": scores}, f)
        print(f"[raters] rater {a.worker} ({model}): {sum(s is not None for s in scores)}/{len(scores)} rated")
        return
    done = 0
    for ds in rc.datasets:
        rd = os.path.join(cfg.project.output_root, "full", ds, f"seed{int(rc.seed)}")
        if not os.path.exists(os.path.join(rd, "audit_sample_for_raters.csv")):
            print(f"[raters] no audit sample for {ds} (run the 'full' experiment first); skip")
            continue
        r = rate_run(rd, rc, config=a.config, overrides=a.overrides)
        done += 1
        print(f"[raters] {ds}: " + json.dumps({k: v for k, v in r.items() if k not in ("raters",)}))
    if not done:
        print("[raters] nothing to rate")


if __name__ == "__main__":
    main()
