"""Algorithm 1 — offline concept-graph construction (Step 1, run once).

E' = E ∪ {language-model semantic edges};  S = co-occurrence counts within a sliding window w;
for each concept c:  C[c] = (c, top-(K-1) neighbours of c in E' ranked by S[c,·]);  M = filled-slot mask.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict

import numpy as np


# ----------------------------------------------------------------------------- LM embeddings
def concept_embeddings(names, model_name: str, cache_path: str) -> np.ndarray:
    if os.path.exists(cache_path):
        return np.load(cache_path)
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from .reasoning import _dtype_kw
    model = AutoModel.from_pretrained(model_name, **_dtype_kw(torch.bfloat16), low_cpu_mem_usage=True).to(dev).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(names), 64):
            b = tok(list(names[i:i + 64]), padding=True, truncation=True, max_length=64, return_tensors="pt").to(dev)
            h = model(**b).last_hidden_state.float()
            m = b["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
    E = np.concatenate(out)
    del model
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp = f"{cache_path}.{os.getpid()}.tmp.npy"
    np.save(tmp, E)
    os.replace(tmp, cache_path)  # atomic: parallel jobs never read a partial file
    return E


def semantic_edges(emb: np.ndarray, topk: int, min_cos: float):
    sim = emb @ emb.T
    np.fill_diagonal(sim, -np.inf)
    edges = set()
    for c in range(len(emb)):
        order = np.argsort(-sim[c])[:topk]
        for j in order:
            if sim[c, j] >= min_cos:
                edges.add((min(c, int(j)), max(c, int(j))))
    return sorted(edges)


# ----------------------------------------------------------------------------- co-occurrence
def cooccurrence(seqs, n: int, w: int, train_learners=None) -> np.ndarray:
    """Pairs of concepts at most w interactions apart ([impl] reading of 'window of width w'; with this reading
    w=1 still yields adjacent pairs, as Table D22 requires)."""
    S = np.zeros((n, n), dtype=np.float64)
    for li, s in enumerate(seqs):
        if train_learners is not None and not train_learners[li]:
            continue
        c = s["c"][s["split"] == 0]  # training interactions only
        for lag in range(1, w + 1):
            if len(c) > lag:
                np.add.at(S, (c[:-lag], c[lag:]), 1.0)
                np.add.at(S, (c[lag:], c[:-lag]), 1.0)
    np.fill_diagonal(S, 0.0)
    return S


# ----------------------------------------------------------------------------- Algorithm 1
def build_candidate_table(data: Dict, gcfg, cache_dir: str, seed: int = 0, prereq_edges=None, train_learners=None) -> Dict:
    from .hierarchy import perturb_edges

    n = data["n_concepts"]
    K = int(gcfg.K)
    key = json.dumps({k: gcfg[k] for k in sorted(gcfg.keys())}, sort_keys=True, default=str) + f"|{seed}"
    if prereq_edges is not None:
        key += "|" + hashlib.md5(np.asarray(prereq_edges).tobytes()).hexdigest()
    # data fingerprint: learners used (downsampling) and training mask (data-efficiency runs)
    fp = hashlib.md5("\n".join(s["uid"] for s in data["seqs"]).encode())
    fp.update(np.concatenate([s["split"] for s in data["seqs"]]).tobytes())  # split protocol / fold
    if train_learners is not None:
        fp.update(np.asarray(train_learners, dtype=bool).tobytes())
    key += "|" + fp.hexdigest()
    h = hashlib.md5((data["name"] + key).encode()).hexdigest()[:12]
    path = os.path.join(cache_dir, f"graph_{data['name']}_{h}.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        return {k: z[k] for k in z.files}

    rng = np.random.default_rng(seed)
    base = [tuple(e) for e in (data["prereq_edges"] if prereq_edges is None else prereq_edges)]
    if float(gcfg.get("noise_frac", 0.0)) > 0:
        base = perturb_edges(n, base, float(gcfg.noise_frac), rng)
    undirected = {(min(a, b), max(a, b)) for a, b in base if a != b}

    # line 1: graph enrichment with LM semantic edges
    mode = gcfg.semantic_edges
    sem = []
    if mode in ("lm", "random"):
        emb = concept_embeddings(
            data["concept_names"], gcfg.embed_model,
            os.path.join(cache_dir, f"emb_{data['name']}_{hashlib.md5(gcfg.embed_model.encode()).hexdigest()[:8]}.npy"))
        sem = semantic_edges(emb, int(gcfg.semantic_topk), float(gcfg.semantic_min_cos))
        sem = [e for e in sem if e not in undirected]
        if mode == "random":  # same number of random edges (Table D22)
            rnd = set()
            while len(rnd) < len(sem):
                a, b = (int(x) for x in rng.integers(n, size=2))
                if a != b and (min(a, b), max(a, b)) not in undirected:
                    rnd.add((min(a, b), max(a, b)))
            sem = sorted(rnd)
    Eprime = undirected | set(sem)

    # lines 2-7: co-occurrence counts within a sliding window of width w
    S = cooccurrence(data["seqs"], n, int(gcfg.window_w), train_learners)

    # lines 8-12: rank neighbours, self first, top-(K-1)
    nbrs = [[] for _ in range(n)]
    for a, b in Eprime:
        nbrs[a].append(b)
        nbrs[b].append(a)
    # [impl] candidate neighbours = neighbours in E' plus concepts that co-occur within the window (S>0);
    # this makes the fill rate depend on w and on the LM edges as reported in Section 3.4 and Table D22
    for c in range(n):
        nbrs[c].extend(np.nonzero(S[c] > 0)[0].tolist())
    deg = np.array([len(set(x)) for x in nbrs])
    C = np.zeros((n, K), dtype=np.int64)
    M = np.zeros((n, K), dtype=bool)
    for c in range(n):
        nb = np.array(sorted(set(nbrs[c])), dtype=np.int64)
        if gcfg.ranking == "cooccurrence":
            order = nb[np.lexsort((nb, -S[c, nb]))] if len(nb) else nb
        elif gcfg.ranking == "degree":
            order = nb[np.lexsort((nb, -deg[nb]))] if len(nb) else nb
        else:
            order = rng.permutation(nb)
        row = [c] + list(order[: K - 1])
        C[c, : len(row)] = row
        C[c, len(row):] = c  # padding index (masked)
        M[c, : len(row)] = True
    # relation labels for the reasoning-head serialisation
    directed = set(base)
    sem_set = set(sem)
    rel = np.zeros((n, K), dtype=np.int64)  # 0 self/pad, 1 prerequisite-of-target, 2 requires-target, 3 related, 4 semantic
    for c in range(n):
        for k in range(1, K):
            if not M[c, k]:
                continue
            j = int(C[c, k])
            if (j, c) in directed:
                rel[c, k] = 1
            elif (c, j) in directed:
                rel[c, k] = 2
            elif (min(c, j), max(c, j)) in sem_set:
                rel[c, k] = 4
            else:
                rel[c, k] = 3
    fill = float(M.sum()) / (n * K)
    out = {"C": C, "M": M, "rel": rel, "fill": np.array(fill), "n_sem": np.array(len(sem)),
           "edges": np.array(sorted(Eprime), dtype=np.int64).reshape(-1, 2),
           "directed": np.array(sorted(directed), dtype=np.int64).reshape(-1, 2)}
    os.makedirs(cache_dir, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, path)
    print(f"[offline-graph] {data['name']}: |E'|={len(Eprime)} (semantic {len(sem)}), K={K}, fill rate={fill:.3f}")
    return out
