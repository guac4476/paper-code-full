"""Concept hierarchy utilities: levels from a prerequisite DAG, prerequisite mining,
hierarchy compression (Table D20) and graph noise (Table D29)."""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, List, Sequence, Tuple

import numpy as np


def break_cycles(n: int, edges: Sequence[Tuple[int, int]], order_key: np.ndarray | None = None):
    """Return a DAG: keep an edge a->b only if it is consistent with a topological order.
    order_key (lower = earlier) is used to orient/decide; falls back to DFS order."""
    if order_key is None:
        # iterative DFS-based removal of back edges
        adj = defaultdict(list)
        for a, b in edges:
            adj[a].append(b)
        color = np.zeros(n, dtype=np.int8)
        keep = set()
        for s in range(n):
            if color[s]:
                continue
            stack = [(s, iter(adj[s]))]
            color[s] = 1
            while stack:
                u, it = stack[-1]
                nxt = next(it, None)
                if nxt is None:
                    color[u] = 2
                    stack.pop()
                    continue
                if color[nxt] == 1:
                    continue  # back edge -> drop
                keep.add((u, nxt))
                if color[nxt] == 0:
                    color[nxt] = 1
                    stack.append((nxt, iter(adj[nxt])))
        return sorted(keep)
    return sorted({(a, b) for a, b in edges if order_key[a] < order_key[b] and a != b})


def levels_from_dag(n: int, edges: Sequence[Tuple[int, int]]) -> np.ndarray:
    """Level = 1 + length of the longest prerequisite chain ending at the concept (roots = 1)."""
    indeg = np.zeros(n, dtype=np.int64)
    adj = defaultdict(list)
    for a, b in edges:
        adj[a].append(b)
        indeg[b] += 1
    lvl = np.ones(n, dtype=np.int64)
    q = deque([i for i in range(n) if indeg[i] == 0])
    seen = 0
    while q:
        u = q.popleft()
        seen += 1
        for v in adj[u]:
            lvl[v] = max(lvl[v], lvl[u] + 1)
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if seen < n:
        raise ValueError("graph has a cycle; call break_cycles first")
    return lvl


def compress_levels(level: np.ndarray, target: int) -> np.ndarray:
    """Map levels 1..D onto 1..target (monotone, proportional)."""
    D = int(level.max())
    if target is None or D <= target:
        return level.copy()
    return np.ceil(level.astype(np.float64) * target / D).astype(np.int64).clip(1, target)


def compress_dag(n: int, edges: Sequence[Tuple[int, int]], level: np.ndarray, target: int):
    """Compress a prerequisite DAG to `target` levels (Table D20): each concept keeps edges only to its
    nearest ancestors that lie in the compressed level directly above it."""
    new_lvl = compress_levels(level, target)
    parents = defaultdict(list)
    for a, b in edges:
        parents[b].append(a)
    new_edges = set()
    for b in range(n):
        if new_lvl[b] == 1:
            continue
        want = new_lvl[b] - 1
        # BFS up the original DAG until reaching ancestors at compressed level `want`
        frontier, seen = list(parents[b]), set()
        while frontier:
            nxt = []
            for a in frontier:
                if a in seen:
                    continue
                seen.add(a)
                if new_lvl[a] == want:
                    new_edges.add((a, b))
                elif new_lvl[a] > want:
                    nxt.extend(parents[a])
            frontier = nxt
    new_edges = sorted(new_edges)
    return new_edges, levels_from_dag(n, new_edges) if new_edges else np.ones(n, dtype=np.int64)


def mine_prerequisites(seqs: List[Dict], n: int, n_edges: int, min_support: int = 20):
    """Mine a prerequisite DAG from training sequences when a dataset releases no concept graph.
    a->b is scored by how consistently learners first practise a before b."""
    before = np.zeros((n, n), dtype=np.float64)
    first_rank_sum = np.zeros(n)
    first_rank_cnt = np.zeros(n)
    for s in seqs:
        m = s["split"] == 0
        c = s["c"][m]
        if len(c) == 0:
            continue
        _, first_idx = np.unique(c, return_index=True)
        order = c[np.sort(first_idx)]
        k = len(order)
        rk = np.arange(k)
        first_rank_sum[order] += rk / max(k - 1, 1)
        first_rank_cnt[order] += 1
        if k > 1:
            # a before b for all i<j in `order`
            ii, jj = np.triu_indices(k, 1)
            np.add.at(before, (order[ii], order[jj]), 1.0)
    sup = before + before.T
    with np.errstate(invalid="ignore", divide="ignore"):
        direction = np.where(sup > 0, (before - before.T) / sup, 0.0)
    score = direction * np.log1p(sup)
    score[sup < min_support] = 0.0
    np.fill_diagonal(score, 0.0)
    mean_rank = np.where(first_rank_cnt > 0, first_rank_sum / np.maximum(first_rank_cnt, 1), 0.5)
    cand = np.argwhere(score > 0)
    vals = score[cand[:, 0], cand[:, 1]]
    order = np.argsort(-vals)
    edges = []
    for idx in order:
        a, b = cand[idx]
        if mean_rank[a] < mean_rank[b]:
            edges.append((int(a), int(b)))
        if len(edges) >= n_edges:
            break
    edges = break_cycles(n, edges, order_key=mean_rank + 1e-9 * np.arange(n))
    return edges


def perturb_edges(n: int, edges: Sequence[Tuple[int, int]], frac: float, rng: np.random.Generator):
    """Delete and rewire a random share `frac` of edges (half deleted, half rewired)."""
    edges = list(edges)
    if frac <= 0 or not edges:
        return edges
    m = int(round(frac * len(edges)))
    idx = rng.permutation(len(edges))[:m]
    n_del = m // 2
    existing = set(edges)
    out = [e for i, e in enumerate(edges) if i not in set(idx)]
    for i in idx[n_del:]:
        a, _ = edges[i]
        for _ in range(100):
            b = int(rng.integers(n))
            if b != a and (a, b) not in existing and (b, a) not in existing:
                out.append((a, b))
                existing.add((a, b))
                break
    return out
