"""BKT (Corbett & Anderson 1995) and 3S-BKT (Zhang & Yao 2018) as per-skill hidden Markov models
fitted by EM (Baum-Welch), with scaled forward-backward vectorised over learners.

BKT   : 2 states (unlearned, learned), no forgetting: A = [[1-T, T], [0, 1]]; P(correct|state) = (G, 1-S).
3S-BKT: 3 learning states (unlearned, partially learned, learned), forward-only transitions
        (upper-triangular A), one emission probability per state.
Prediction for an attempt uses only the learner's earlier attempts at the same skill (forward filtering).
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np


def _pad(seqs: List[np.ndarray]):
    T = max(len(s) for s in seqs)
    O = np.zeros((len(seqs), T), dtype=np.int64)
    M = np.zeros((len(seqs), T), dtype=bool)
    for i, s in enumerate(seqs):
        O[i, : len(s)] = s
        M[i, : len(s)] = True
    return O, M


def _init(K, rng):
    pi = np.zeros(K)
    pi[0] = 0.7 + 0.2 * rng.random()
    pi[1:] = (1 - pi[0]) / (K - 1)
    A = np.triu(rng.random((K, K)) * 0.2 + np.eye(K) * 0.8)
    A /= A.sum(1, keepdims=True)
    B = np.sort(rng.uniform(0.15, 0.95, K))  # P(correct | state), increasing with mastery
    return pi, A, B


def em_fit(seqs: List[np.ndarray], K: int, n_iter: int = 100, restarts: int = 5, seed: int = 0, tol: float = 1e-4):
    if not seqs:
        return None
    O, M = _pad(seqs)
    N, T = O.shape
    rng = np.random.default_rng(seed)
    best, best_ll = None, -np.inf
    for _ in range(restarts):
        pi, A, B = _init(K, rng)
        prev = -np.inf
        for _ in range(n_iter):
            E = np.where(O[..., None] == 1, B[None, None], 1 - B[None, None])  # [N,T,K]
            E = np.where(M[..., None], E, 1.0)
            alpha = np.zeros((N, T, K))
            c = np.ones((N, T))
            a = pi[None] * E[:, 0]
            c[:, 0] = a.sum(1)
            alpha[:, 0] = a / c[:, 0:1]
            for t in range(1, T):
                a = (alpha[:, t - 1] @ A) * E[:, t]
                s = a.sum(1)
                c[:, t] = np.where(M[:, t], s, 1.0)
                alpha[:, t] = np.where(M[:, t:t + 1], a / np.maximum(s[:, None], 1e-300), alpha[:, t - 1])
            beta = np.ones((N, T, K))
            for t in range(T - 2, -1, -1):
                b = (A @ (E[:, t + 1] * beta[:, t + 1]).T).T / c[:, t + 1:t + 2]
                beta[:, t] = np.where(M[:, t + 1:t + 2], b, 1.0)
            gamma = alpha * beta
            gamma /= gamma.sum(2, keepdims=True)
            xi = np.zeros((K, K))
            for t in range(T - 1):
                m = M[:, t + 1]
                if not m.any():
                    continue
                x = alpha[m, t][:, :, None] * A[None] * (E[m, t + 1] * beta[m, t + 1])[:, None, :] / c[m, t + 1][:, None, None]
                xi += x.sum(0)
            ll = np.log(np.maximum(c, 1e-300))[M].sum()
            pi = gamma[:, 0].mean(0)
            A = np.triu(xi)
            A = A / np.maximum(A.sum(1, keepdims=True), 1e-12)
            A[K - 1] = 0
            A[K - 1, K - 1] = 1.0  # absorbing learned state (no forgetting)
            g = gamma[M]
            B = np.clip((g * O[M][:, None]).sum(0) / np.maximum(g.sum(0), 1e-12), 1e-3, 1 - 1e-3)
            if ll - prev < tol:
                break
            prev = ll
        if ll > best_ll:
            best_ll, best = ll, (pi.copy(), A.copy(), B.copy())
    return best


def forward_predict(obs: np.ndarray, params):
    """P(correct) at every attempt given earlier attempts only."""
    pi, A, B = params
    belief = pi.copy()
    out = np.zeros(len(obs))
    for t, o in enumerate(obs):
        out[t] = float(belief @ B)
        like = B if o == 1 else 1 - B
        post = belief * like
        post /= max(post.sum(), 1e-300)
        belief = post @ A
    return out


def run_hmm(flat, data, K: int, hp: Dict, seed: int):
    """Fit per-skill HMMs on the training split and predict every interaction (forward filtering)."""
    Nc = data["n_concepts"]
    train_seqs: Dict[int, List[np.ndarray]] = {c: [] for c in range(Nc)}
    per_learner = []
    for li in range(len(flat.offsets) - 1):
        a, b = flat.offsets[li], flat.offsets[li + 1]
        cc, rr, sp = flat.c[a:b], flat.r[a:b], flat.split[a:b]
        per_learner.append((a, cc, rr))
        for c in np.unique(cc):
            m = (cc == c) & (sp == 0)
            if m.any():
                train_seqs[int(c)].append(rr[m])
    params = {}
    glob_fit = em_fit([s for v in train_seqs.values() for s in v][:5000], K, int(hp.get("n_iter", 100)), 2, seed)
    for c in range(Nc):
        seqs = train_seqs[c]
        params[c] = em_fit(seqs, K, int(hp.get("n_iter", 100)), int(hp.get("restarts", 5)), seed + c) if seqs else glob_fit
    p = np.zeros(flat.n)
    for a, cc, rr in per_learner:
        for c in np.unique(cc):
            idx = np.nonzero(cc == c)[0]
            p[a + idx] = forward_predict(rr[idx], params[int(c)] or glob_fit)
    return p
