"""Metrics of Section 4.1: AUC, ACC, ECE (15 equal-width bins, Eq. (12)), MCE, NLL, Brier, Tail-AUC,
and post-hoc temperature scaling (fitted on the validation split)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def auc(y, p, w=None):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p, sample_weight=w))


def acc(y, p):
    return float(((np.asarray(p) >= 0.5).astype(int) == np.asarray(y)).mean())


def calibration_bins(y, p, M=15):
    y, p = np.asarray(y, dtype=np.float64), np.asarray(p, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, M + 1)
    b = np.clip(np.digitize(p, edges[1:-1], right=True), 0, M - 1)
    n = np.bincount(b, minlength=M)
    sy = np.bincount(b, weights=y, minlength=M)
    sp = np.bincount(b, weights=p, minlength=M)
    with np.errstate(invalid="ignore", divide="ignore"):
        accb, confb = sy / n, sp / n
    return n, accb, confb


def ece(y, p, M=15):
    """ECE = Σ_m |B_m|/n · |acc(B_m) − conf(B_m)| (Eq. (12)); acc = empirical correctness rate."""
    n, a, c = calibration_bins(y, p, M)
    m = n > 0
    return float((n[m] / n.sum() * np.abs(a[m] - c[m])).sum())


def mce(y, p, M=15):
    n, a, c = calibration_bins(y, p, M)
    m = n > 0
    return float(np.abs(a[m] - c[m]).max())


def nll(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def brier(y, p):
    return float(((np.asarray(p) - np.asarray(y)) ** 2).mean())


def all_metrics(y, p, tail=None, M=15):
    out = {"auc": auc(y, p), "acc": acc(y, p), "ece": ece(y, p, M), "mce": mce(y, p, M), "nll": nll(y, p),
           "brier": brier(y, p), "n": int(len(y))}
    if tail is not None and tail.any():
        out["tail_auc"] = auc(y[tail], p[tail])
    return out


def fit_temperature(y_val, logit_val):
    y_val = np.asarray(y_val, dtype=np.float64)

    def f(T):
        return nll(y_val, sigmoid(logit_val / T))
    r = minimize_scalar(f, bounds=(0.05, 10.0), method="bounded")
    return float(r.x)
