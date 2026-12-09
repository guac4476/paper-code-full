"""Statistical protocol of Section 4.1 / Appendix B.3.

* paired t-test over seeds (Shapiro–Wilk check first), Holm correction over the four datasets
* learner-level paired bootstrap of the five-seed mean difference (1000 resamples), Holm over reported tests
* Welch's t-test from five-seed summaries (UKT, temperature-scaled and head-equipped comparisons)
* Friedman test on ranks + Nemenyi critical difference (Demšar 2006)
"""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence

import numpy as np
from scipy import stats as st

from .metrics import auc


def holm(pvals: Sequence[float]) -> List[float]:
    p = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def paired_t(a: Sequence[float], b: Sequence[float]) -> Dict:
    a, b = np.asarray(a), np.asarray(b)
    diff = a - b
    sw = st.shapiro(diff) if len(diff) >= 3 else None
    t = st.ttest_rel(a, b)
    return {"diff": float(diff.mean()), "t": float(t.statistic), "p": float(t.pvalue), "df": len(a) - 1,
            "shapiro_p": float(sw.pvalue) if sw is not None else float("nan")}


def welch_from_stats(m1, s1, m2, s2, n1=5, n2=5) -> Dict:
    r = st.ttest_ind_from_stats(m1, s1, n1, m2, s2, n2, equal_var=False)
    return {"diff": float(m1 - m2), "t": float(r.statistic), "p": float(r.pvalue)}


class _SortedAUC:
    """Exact weighted ROC-AUC for many weight vectors over the same (y, score): scores are sorted once, ties are
    grouped, and each evaluation is O(n) (equal to sklearn.metrics.roc_auc_score with sample_weight)."""

    def __init__(self, y, s):
        o = np.argsort(s, kind="mergesort")
        self.o, self.y = o, np.asarray(y)[o].astype(bool)
        ss = np.asarray(s)[o]
        self.grp = np.concatenate([[0], np.cumsum(ss[1:] != ss[:-1])])  # tie groups in ascending score order

    def __call__(self, w):
        w = np.asarray(w, dtype=np.float64)[self.o]
        wp, wn = np.where(self.y, w, 0.0), np.where(self.y, 0.0, w)
        P, N = wp.sum(), wn.sum()
        if P <= 0 or N <= 0:
            return float("nan")
        gp = np.bincount(self.grp, weights=wp)
        gn = np.bincount(self.grp, weights=wn)
        below = np.concatenate([[0.0], np.cumsum(gn)[:-1]])            # negatives with strictly lower score
        return float((gp * (below + 0.5 * gn)).sum() / (P * N))


def learner_bootstrap(y_list, pa_list, pb_list, learner_list, metric: Callable = auc, B: int = 1000, seed: int = 0) -> Dict:
    """Paired bootstrap over learners of mean_seeds(metric(A) − metric(B)).
    Each *_list holds one array per seed over the same test interactions."""
    rng = np.random.default_rng(seed)
    learners = learner_list[0]
    if len(learners) == 0 or len(np.unique(y_list[0])) < 2:
        return {"diff": float("nan"), "ci": [float("nan"), float("nan")], "p": float("nan")}
    uniq, inv = np.unique(learners, return_inverse=True)
    obs = np.mean([metric(y, a) - metric(y, b) for y, a, b in zip(y_list, pa_list, pb_list)])
    diffs = np.empty(B)
    fast = None
    if metric is auc:  # exact fast path (scores sorted once per seed and method)
        fast = [(_SortedAUC(y, a), _SortedAUC(y, b)) for y, a, b in zip(y_list, pa_list, pb_list)]
    for i in range(B):
        cnt = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)))
        w = cnt[inv].astype(np.float64)
        if fast is not None:
            diffs[i] = np.mean([fa(w) - fb(w) for fa, fb in fast])
        else:
            diffs[i] = np.mean([_wmetric(metric, y, a, w) - _wmetric(metric, y, b, w) for y, a, b in zip(y_list, pa_list, pb_list)])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    p = max(p, 1.0 / B)  # resolution limit of B resamples
    return {"diff": float(obs), "ci": [float(lo), float(hi)], "p": float(min(p, 1.0))}


def _wmetric(metric, y, p, w):
    m = w > 0
    try:
        return metric(y[m], p[m], w[m])
    except TypeError:  # metrics without weight support (e.g. ECE): expand by repetition
        idx = np.repeat(np.nonzero(m)[0], w[m].astype(int))
        return metric(y[idx], p[idx])


def friedman_nemenyi(scores: np.ndarray, higher_better: bool = True, alpha: float = 0.05) -> Dict:
    """scores: [N datasets, k methods]."""
    N, k = scores.shape
    s = -scores if higher_better else scores
    ranks = np.vstack([st.rankdata(r) for r in s])
    mean_ranks = ranks.mean(0)
    chi2 = 12 * N / (k * (k + 1)) * (np.sum(mean_ranks ** 2) - k * (k + 1) ** 2 / 4)
    p = 1 - st.chi2.cdf(chi2, k - 1)
    ff = (N - 1) * chi2 / (N * (k - 1) - chi2) if N * (k - 1) - chi2 > 0 else float("inf")
    q = st.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * N))
    return {"mean_ranks": mean_ranks.tolist(), "chi2": float(chi2), "p": float(p), "iman_davenport_F": float(ff), "cd": float(cd)}
