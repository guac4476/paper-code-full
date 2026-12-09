"""Windowed sequence datasets.

Training windows cover the training part of each learner (non-overlapping windows of max_len).
Evaluation windows score the validation or test part; each scored block of ≤ max_len/2 positions is
preceded by up to max_len/2 earlier interactions of the same learner as context, so a prediction uses the
learner's own past and never a future interaction (chronological split, Appendix B.1).
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class Flat:
    """Concatenated per-interaction arrays of a processed dataset."""

    def __init__(self, data: Dict):
        seqs = data["seqs"]
        lens = np.array([len(s["c"]) for s in seqs])
        self.offsets = np.concatenate([[0], np.cumsum(lens)])
        cat = lambda k: np.concatenate([s[k] for s in seqs])  # noqa: E731
        self.q, self.c, self.r, self.t = cat("q"), cat("c"), cat("r"), cat("t")
        self.split, self.attempt = cat("split"), cat("attempt")
        self.learner = np.repeat(np.arange(len(seqs)), lens)
        self.n = len(self.c)
        # learner-level descriptors for subgroup analysis (training part only)
        acc, act = np.zeros(len(seqs)), np.zeros(len(seqs))
        for i, s in enumerate(seqs):
            m = s["split"] == 0
            act[i] = m.sum()
            acc[i] = s["r"][m].mean() if m.any() else np.nan
        self.learner_ability, self.learner_activity = acc, act


def apply_split_protocol(data: Dict, protocol: str, fold: int, seed: int = 2022) -> Dict:
    """'paper' (default): per-learner chronological 70/10/20.  'pykt' (Table D12): learner-level 80/20 split,
    the 80% divided into five folds; fold k is validation, the other four folds are training."""
    if protocol in (None, "", "paper"):
        return data
    rng = np.random.default_rng(seed)
    n = len(data["seqs"])
    perm = rng.permutation(n)
    n_test = int(round(0.2 * n))
    test = set(perm[:n_test].tolist())
    rest = perm[n_test:]
    fold_of = {int(l): i % 5 for i, l in enumerate(rest)}
    seqs = []
    for li, s in enumerate(data["seqs"]):
        s = dict(s)
        lab = 2 if li in test else (1 if fold_of[li] == fold % 5 else 0)
        s["split"] = np.full(len(s["c"]), lab, dtype=np.uint8)
        seqs.append(s)
    out = dict(data)
    out["seqs"] = seqs
    return out


def make_windows(flat: Flat, split: int, L: int, train_learners: np.ndarray | None = None) -> np.ndarray:
    """Returns int array [n_windows, 3] = (start, end, score_from) in global coordinates."""
    out: List = []
    half = max(L // 2, 1)
    for li in range(len(flat.offsets) - 1):
        a, b = flat.offsets[li], flat.offsets[li + 1]
        sp = flat.split[a:b]
        pos = np.nonzero(sp == split)[0]
        if len(pos) == 0:
            continue
        if split == 0:
            if train_learners is not None and not train_learners[li]:
                continue
            s0, s1 = a + pos[0], a + pos[-1] + 1
            for st in range(s0, s1, L):
                out.append((st, min(st + L, s1), st))
        else:
            s0, s1 = a + pos[0], a + pos[-1] + 1
            if s0 == a:  # evaluation part starts the learner's sequence (pyKT protocol): first response has no history
                s0 += 1
            for st in range(s0, s1, half):
                en = min(st + half, s1)
                ctx = max(a, en - L)
                out.append((ctx, en, st))
    return np.array(out, dtype=np.int64).reshape(-1, 3)


class WindowDataset(Dataset):
    def __init__(self, flat: Flat, windows: np.ndarray, L: int, time_unit: float):
        self.f, self.w, self.L, self.tu = flat, windows, L, float(time_unit)

    def __len__(self):
        return len(self.w)

    def __getitem__(self, i):
        st, en, sf = self.w[i]
        n = en - st
        L = self.L
        f = self.f
        def pad(x, dtype, fill=0):
            o = np.full(L, fill, dtype=dtype)
            o[:n] = x[st:en]
            return o
        t = np.zeros(L, dtype=np.float64)
        t[:n] = (f.t[st:en] - f.t[st]) / self.tu
        score = np.zeros(L, dtype=bool)
        score[sf - st:n] = True
        valid = np.zeros(L, dtype=bool)
        valid[:n] = True
        att = np.zeros(L, dtype=np.int64)
        att[:n] = np.minimum(f.attempt[st:en], 20)
        gid = np.full(L, -1, dtype=np.int64)
        gid[:n] = np.arange(st, en)
        return {"q": pad(f.q, np.int64), "c": pad(f.c, np.int64), "r": pad(f.r, np.int64),
                "t": t.astype(np.float32), "valid": valid, "score": score, "gid": gid, "attempt": att}


def collate(batch):
    return {k: torch.from_numpy(np.stack([b[k] for b in batch])) for k in batch[0]}


def loader(flat, windows, L, time_unit, batch_size, shuffle, num_workers=0, pin=False, seed=0):
    ds = WindowDataset(flat, windows, L, time_unit)
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=pin,
                      collate_fn=collate, generator=g, drop_last=False, persistent_workers=num_workers > 0)
