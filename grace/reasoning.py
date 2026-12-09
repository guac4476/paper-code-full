"""Frozen reasoning head (Section 3.7, Algorithm 4 lines 6-9).

A frozen open LM of ~1.5B parameters (never trained) receives a serialised record of the retrieved
subgraph together with the light head's calibrated probability p and variance v, samples three
reasoning chains (temperature 0.7, top-p 0.9, ≤192 new tokens), each chain's textual decision is parsed
into a probability, and the parsed probabilities are aggregated into ℓ_reason.  It also returns short
feedback and a recommended next concept.

The prompt depends only on (target concept, p, v) because retrieval depends on the target concept only;
p and v are printed with fixed precision, so an exact prompt-level cache is valid.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import sqlite3
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

REL_TEXT = {1: "prerequisite of the target", 2: "builds on the target", 3: "related (co-occurring) concept",
            4: "semantically related concept"}

SYSTEM = ("You are the reasoning module of a knowledge-tracing system. You predict whether a learner will "
          "answer the next question correctly, using the concept subgraph and the estimate of a light model.")

PROB_RE = re.compile(r"probability(?:\s+(?:of\s+)?correct(?:ness)?)?\s*[:=]\s*\**\s*([01](?:\.\d+)?|\.\d+)", re.I)
DEC_RE = re.compile(r"prediction\s*[:=]\s*\**\s*(correct|incorrect)", re.I)
FB_RE = re.compile(r"feedback\s*[:=]\s*(.+)", re.I)
NEXT_RE = re.compile(r"next concept\s*[:=]\s*(.+)", re.I)


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p) - np.log1p(-p)


class ReasoningHead:
    def __init__(self, rcfg, concept_names: Sequence[str], cand: np.ndarray, cand_mask: np.ndarray,
                 rel: np.ndarray, cache_path: Optional[str] = None, chains: Optional[int] = None,
                 include_light_state: Optional[bool] = None):
        self.cfg = rcfg
        self.names = list(concept_names)
        self.cand, self.cand_mask, self.rel = cand, cand_mask, rel
        self.chains = int(chains if chains is not None else rcfg.chains)
        self.include_light = bool(rcfg.include_light_state if include_light_state is None else include_light_state)
        self.backend_name = rcfg.backend
        self._engine = None
        self._mem: Dict[str, tuple] = {}
        self.stats = {"calls": 0, "chains": 0, "parse_fail": 0, "tokens": 0, "gen_seconds": 0.0}
        self.db = None
        if cache_path and bool(rcfg.cache):
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            self.db = sqlite3.connect(cache_path, timeout=3600)
            self.db.execute("PRAGMA journal_mode=WAL")       # several jobs (seeds) share one cache file
            self.db.execute("PRAGMA busy_timeout=3600000")
            self.db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, prob REAL, nok INT, fb TEXT, nx TEXT, tok INT)")
            self.db.commit()
        self._name_lc = {n.lower(): i for i, n in enumerate(self.names)}

    # ------------------------------------------------------------------ prompt
    def prompt(self, c: int, p: float, v: float) -> str:
        lines = [f'Target concept of the next question: "{self.names[c]}"',
                 "Retrieved concept subgraph (candidate concepts and their relation to the target):"]
        k_i = 0
        for k in range(1, self.cand.shape[1]):
            if not self.cand_mask[c, k]:
                continue
            k_i += 1
            j = int(self.cand[c, k])
            lines.append(f'  {k_i}. "{self.names[j]}" - {REL_TEXT.get(int(self.rel[c, k]), "related concept")}')
        if k_i == 0:
            lines.append("  (no related concepts retrieved)")
        if self.include_light:
            pd_, vd = int(self.cfg.p_decimals), int(self.cfg.v_decimals)
            lines.append(f"Light model estimate: probability of a correct answer = {p:.{pd_}f}, "
                         f"predictive variance = {v:.{vd}f} (high variance = uncertain).")
        lines.append("Answer with exactly these four lines and nothing else:\n"
                     "Prediction: <correct or incorrect>\n"
                     "Probability correct: <probability that the learner answers this question correctly, between 0 and 1>\n"
                     "Feedback: <one short sentence for the learner>\n"
                     "Next concept: <copy exactly one concept name from the list above, or the target concept>")
        return "\n".join(lines)

    def _key(self, prompt: str) -> str:
        meta = f"{self.cfg.model}|{self.chains}|{self.cfg.temperature}|{self.cfg.top_p}|{self.cfg.max_new_tokens}|{self.cfg.seed}"
        return hashlib.sha1((meta + "\n" + prompt).encode()).hexdigest()

    # ------------------------------------------------------------------ backends
    def _engine_init(self):
        if self._engine is not None:
            return
        be = self.backend_name
        if be == "auto":
            try:
                import vllm  # noqa: F401
                be = "vllm"
            except Exception:
                be = "transformers"
        self.backend_name = be
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(self.cfg.model)
        if be == "vllm":
            try:
                import torch
                if not torch.cuda.is_available():
                    raise RuntimeError("vLLM needs a GPU")
                from vllm import LLM
                self._engine = LLM(model=self.cfg.model, gpu_memory_utilization=float(self.cfg.gpu_memory_utilization),
                                   seed=int(self.cfg.seed), dtype="bfloat16", enforce_eager=False)
                return
            except Exception as e:  # fall back instead of failing the whole run
                print(f"[reasoning] vLLM unavailable ({type(e).__name__}: {e}); falling back to transformers.generate", flush=True)
                be = self.backend_name = "transformers"
        if be == "transformers":
            import torch
            from transformers import AutoModelForCausalLM
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            self.tok.padding_side = "left"
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
            self._engine = AutoModelForCausalLM.from_pretrained(self.cfg.model, **_dtype_kw(torch.bfloat16),
                                                                low_cpu_mem_usage=True).to(dev).eval()
            for p_ in self._engine.parameters():
                p_.requires_grad_(False)  # frozen, never trained

    def _chat(self, prompt: str) -> str:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _generate(self, prompts: List[str]) -> List[List[str]]:
        self._engine_init()
        t0 = time.time()
        if self.backend_name == "vllm":
            from vllm import SamplingParams
            sp = SamplingParams(n=self.chains, temperature=float(self.cfg.temperature), top_p=float(self.cfg.top_p),
                                max_tokens=int(self.cfg.max_new_tokens), seed=int(self.cfg.seed))
            res = self._engine.generate([self._chat(p) for p in prompts], sp, use_tqdm=len(prompts) > 512)
            outs = [[o.text for o in r.outputs] for r in res]
            self.stats["tokens"] += sum(len(r.prompt_token_ids) + sum(len(o.token_ids) for o in r.outputs) for r in res)
        else:
            import torch
            outs = []
            bs = 16
            for i in range(0, len(prompts), bs):
                chunk = [self._chat(p) for p in prompts[i:i + bs]]
                enc = self.tok(chunk, return_tensors="pt", padding=True).to(self._engine.device)
                torch.manual_seed(int(self.cfg.seed) + i)
                with torch.no_grad():
                    gen = self._engine.generate(**enc, do_sample=True, temperature=float(self.cfg.temperature),
                                                top_p=float(self.cfg.top_p), max_new_tokens=int(self.cfg.max_new_tokens),
                                                num_return_sequences=self.chains, pad_token_id=self.tok.pad_token_id)
                gen = gen[:, enc["input_ids"].shape[1]:]
                txt = self.tok.batch_decode(gen, skip_special_tokens=True)
                self.stats["tokens"] += int(enc["attention_mask"].sum()) * self.chains + int((gen != self.tok.pad_token_id).sum())
                for j in range(len(chunk)):
                    outs.append(txt[j * self.chains:(j + 1) * self.chains])
        self.stats["gen_seconds"] += time.time() - t0
        return outs

    # ------------------------------------------------------------------ parsing / aggregation
    def _parse(self, texts: List[str]):
        probs, fb, nx = [], "", ""
        for tx in texts:
            m = PROB_RE.search(tx)
            d = DEC_RE.search(tx)
            if m:
                p = min(max(float(m.group(1)), 0.0), 1.0)
                # a probability that contradicts the chain's own decision is read as confidence in that decision
                if d and ((d.group(1).lower() == "incorrect" and p > 0.5) or (d.group(1).lower() == "correct" and p < 0.5)):
                    p = 1.0 - p
                probs.append(p)
            else:
                if d:
                    probs.append(0.75 if d.group(1).lower() == "correct" else 0.25)
                else:
                    self.stats["parse_fail"] += 1
            if not fb:
                f = FB_RE.search(tx)
                fb = f.group(1).strip()[:300] if f else ""
            if not nx:
                n = NEXT_RE.search(tx)
                nx = n.group(1).strip().strip('"').strip()[:200] if n else ""
        self.stats["chains"] += len(texts)
        prob = float(np.mean(probs)) if probs else float("nan")
        return prob, len(probs), fb, nx

    # ------------------------------------------------------------------ public API
    def query(self, concepts: np.ndarray, p_light: np.ndarray, v: np.ndarray, return_records: bool = False):
        """Returns ℓ_reason per interaction (NaN where every chain failed to parse)."""
        concepts = np.asarray(concepts).astype(np.int64)
        prompts = [self.prompt(int(c), float(p), float(vv)) for c, p, vv in zip(concepts, p_light, v)]
        keys = [self._key(p) for p in prompts]
        need = {}
        for k, pr in zip(keys, prompts):
            if k in self._mem or k in need:
                continue
            if self.db is not None:
                row = self.db.execute("SELECT prob,nok,fb,nx,tok FROM c WHERE k=?", (k,)).fetchone()
                if row is not None:
                    self._mem[k] = row
                    continue
            need[k] = pr
        if need:
            ks = list(need.keys())
            mb = int(self.cfg.max_batch_prompts)
            for i in range(0, len(ks), mb):
                sub = ks[i:i + mb]
                outs = self._generate([need[k] for k in sub])
                rows = []
                for k, o in zip(sub, outs):
                    prob, nok, fb, nx = self._parse(o)
                    rec = (prob, nok, fb, nx, 0)
                    self._mem[k] = rec
                    rows.append((k,) + rec)
                self.stats["calls"] += len(sub)
                if self.db is not None:
                    self.db.executemany("INSERT OR REPLACE INTO c VALUES (?,?,?,?,?,?)", rows)
                    self.db.commit()
        probs = np.array([self._mem[k][0] if self._mem[k][0] is not None else np.nan for k in keys], dtype=np.float64)
        lr = np.where(np.isnan(probs), np.nan, logit(np.nan_to_num(probs, nan=0.5)))
        if not return_records:
            return lr
        recs = [{"prompt": pr, "prob": self._mem[k][0], "n_ok": self._mem[k][1], "feedback": self._mem[k][2],
                 "next_concept": self._mem[k][3]} for k, pr in zip(keys, prompts)]
        return lr, recs

    def resolve_concept(self, text: str) -> int:
        t = text.lower().strip().strip('"')
        if t in self._name_lc:
            return self._name_lc[t]
        for n, i in self._name_lc.items():
            if n and (n in t or t in n) and len(t) > 3:
                return i
        # [impl] near-identical spelling of an existing concept (e.g. simplified vs traditional character, a typo)
        # refers to that concept; anything less similar counts as a non-existent (hallucinated) concept
        import difflib
        m = difflib.get_close_matches(t, list(self._name_lc), n=1, cutoff=0.85)
        return self._name_lc[m[0]] if m and len(t) > 3 else -1

    def time_single_call(self, c: int, p: float, v: float) -> float:
        """Wall-clock latency of one uncached reasoning call (3 chains)."""
        self._engine_init()
        t0 = time.time()
        self._generate([self.prompt(c, p, v)])
        return time.time() - t0


def _dtype_kw(dt):
    """transformers >= 4.56 renamed torch_dtype -> dtype."""
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dt} if (major, minor) >= (4, 56) else {"torch_dtype": dt}
