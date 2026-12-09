"""Poincaré-ball operations with learnable curvature (curvature −c, c>0)."""
from __future__ import annotations

import torch

EPS = 1e-5
MAX_NORM_EPS = 1e-3


def _norm(x, dim=-1, keepdim=True):
    return x.norm(dim=dim, keepdim=keepdim).clamp_min(EPS)


def artanh(x):
    x = x.clamp(-1 + 1e-6, 1 - 1e-6)
    return 0.5 * (torch.log1p(x) - torch.log1p(-x))


def project(x, c):
    maxn = (1 - MAX_NORM_EPS) / c.sqrt()
    n = _norm(x)
    return torch.where(n > maxn, x / n * maxn, x)


def expmap0(v, c):
    sc = c.sqrt()
    n = _norm(v)
    return project(torch.tanh(sc * n) * v / (sc * n), c)


def logmap0(y, c):
    sc = c.sqrt()
    n = _norm(y)
    return artanh(sc * n) * y / (sc * n)


def mobius_add(x, y, c):
    xy = (x * y).sum(-1, keepdim=True)
    x2 = (x * x).sum(-1, keepdim=True)
    y2 = (y * y).sum(-1, keepdim=True)
    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    den = 1 + 2 * c * xy + c * c * x2 * y2
    return num / den.clamp_min(EPS)


def dist(x, y, c):
    sc = c.sqrt()
    return 2.0 / sc * artanh(sc * _norm(mobius_add(-x, y, c), keepdim=False))


def dist0(x, c):
    sc = c.sqrt()
    return 2.0 / sc * artanh(sc * _norm(x, keepdim=False))
