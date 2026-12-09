"""Preprocessing (Section 4.1, Appendix B.1).

* sequences shorter than five interactions removed
* repeated interactions deduplicated
* Junyi and EdNet-KT1 subsampled by learner to the Table-1 learner counts
* hierarchy levels read from each dataset's concept graph *before* semantic enrichment
* per-learner chronological 70/10/20 split, shared by all methods

Output: data/processed/<name>.pkl
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
from typing import Dict, List

import numpy as np
import pandas as pd

from .config import load_config
from .hierarchy import break_cycles, compress_levels, levels_from_dag, mine_prerequisites

SUBSAMPLE_SEED = 20260801


# --------------------------------------------------------------------------------------
# raw readers -> DataFrame[uid, item, concept, correct, ts] + concept metadata
# --------------------------------------------------------------------------------------
def read_assist2009(d: str):
    # The paper deduplicates repeated interactions, i.e. it starts from the ORIGINAL 2009-10 release
    # (skill_builder_data.csv, which contains duplicated records). That file is not script-downloadable any more
    # (legacy Drive link); if you place it in data/raw/assist2009/ it is used, otherwise the provider's corrected
    # file (auto-downloaded) is used. Statistics then differ slightly from Table 1 (see README).
    orig = os.path.join(d, "skill_builder_data.csv")
    path = orig if os.path.exists(orig) else os.path.join(d, "skill_builder_data_corrected.csv")
    print(f"[preprocess] assist2009: reading {os.path.basename(path)}")
    df = pd.read_csv(path, encoding="ISO-8859-1", low_memory=False)
    df = df.dropna(subset=["skill_id"])
    # multi-skill records are duplicated per skill in the release; keep one record per (user, order_id)
    df = df.sort_values(["user_id", "order_id"]).drop_duplicates(["user_id", "order_id"], keep="first")
    names = df.groupby("skill_id")["skill_name"].first().to_dict()
    out = pd.DataFrame({
        "uid": df["user_id"].astype(str),
        "item": df["problem_id"].astype(str),
        "concept": df["skill_id"].astype(str),
        "correct": df["correct"].astype(int).clip(0, 1),
        # ASSIST2009 has no timestamps: order_id gives the order; each interaction = one time unit
        "ts": df["order_id"].astype(np.int64),
        "ts_is_index": True,
    })
    cname = {str(k): str(v) for k, v in names.items()}
    return out, cname, None


def read_assist2017(d: str):
    path = os.path.join(d, "anonymized_full_release_competition_dataset.csv")
    df = pd.read_csv(path, encoding="ISO-8859-1", low_memory=False,
                     usecols=["studentId", "skill", "problemId", "correct", "startTime", "action_num"])
    df = df.dropna(subset=["skill"])
    out = pd.DataFrame({
        "uid": df["studentId"].astype(str),
        "item": df["problemId"].astype(str),
        "concept": df["skill"].astype(str),
        "correct": df["correct"].astype(int).clip(0, 1),
        "ts": df["startTime"].astype(np.float64),  # seconds
        "order": df["action_num"].astype(np.int64),
    })
    cname = {c: c.replace("-", " ") for c in out["concept"].unique()}
    return out, cname, None


def _to_seconds(x: pd.Series) -> pd.Series:
    """Epoch timestamps in s / ms / µs -> seconds (unit detected from magnitude)."""
    x = pd.to_numeric(x, errors="coerce").astype(np.float64)
    med = float(np.nanmedian(x.to_numpy())) if len(x) else 0.0
    if med > 1e14:
        return x / 1e6
    if med > 1e11:
        return x / 1e3
    return x


def _find(d: str, name: str) -> str:
    hits = [h for h in glob.glob(os.path.join(d, "**", name), recursive=True) if "__MACOSX" not in h]
    if not hits:
        raise FileNotFoundError(f"{name} not found under {d}")
    return hits[0]


def _col(df: pd.DataFrame, *names) -> str:
    low = {c.lower().strip(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    raise KeyError(f"none of {names} in columns {list(df.columns)}")


def read_junyi(d: str, n_sub=None, min_len: int = 5, dedup_rule: str = "event"):
    """Junyi 2015 (official release: junyi_ProblemLog_original.csv, 25.9M rows; junyi_Exercise_table.csv).

    The log is too large for string columns in memory, so dedup / length filter / learner subsampling are done here
    on integer codes with exactly the rule build() applies (same sorted-uid order, same seed), and only the kept
    learners are turned into the generic string frame (meta['already_subsampled'] = True)."""
    path = _find(d, "junyi_ProblemLog_original.csv")
    head = pd.read_csv(path, nrows=5)
    cu, ce, cp = _col(head, "user_id"), _col(head, "exercise"), _col(head, "problem_type")
    ct, cc = _col(head, "time_done"), _col(head, "correct")
    parts = []
    for ch in pd.read_csv(path, usecols=[cu, ce, cp, ct, cc], chunksize=2_000_000, low_memory=False,
                          dtype={cu: str, ce: "category", cp: "category", cc: str}):
        corr = ch[cc].astype(str).str.lower().isin(["true", "1", "t"])
        parts.append(pd.DataFrame({"uid": ch[cu].astype("category"), "ex": ch[ce], "pt": ch[cp],
                                   "correct": corr.to_numpy(np.int8),
                                   "ts": pd.to_numeric(ch[ct], errors="coerce").to_numpy(np.float64)}))
        del ch
    from pandas.api.types import union_categoricals
    log = pd.DataFrame({k: (union_categoricals([p_[k] for p_ in parts]) if k in ("uid", "ex", "pt")
                            else np.concatenate([p_[k].to_numpy() for p_ in parts])) for k in parts[0].columns})
    del parts
    med = float(np.nanmedian(log["ts"].to_numpy()))
    log["ts"] = log["ts"] / (1e6 if med > 1e14 else 1e3 if med > 1e11 else 1.0)
    log = log[log["ts"].notna() & (log["uid"].cat.codes >= 0) & (log["ex"].cat.codes >= 0)]
    u, e, t = log["uid"].cat.codes.to_numpy(np.int64), log["ex"].cat.codes.to_numpy(np.int64), log["pt"].cat.codes.to_numpy(np.int64)
    item = e * (int(t.max()) + 2) + (t + 1)
    # order by (uid, ts), stable (same as build): uid order is irrelevant here, only within-learner order matters
    order = np.lexsort((log["ts"].to_numpy(), u))
    u, item, ts = u[order], item[order], log["ts"].to_numpy()[order]
    key = pd.DataFrame({"u": u, "i": item, "t": ts})
    keep = np.ones(len(key), bool) if dedup_rule == "none" else ~key.duplicated(["u", "i", "t"]).to_numpy()
    if dedup_rule == "user_item":
        keep &= ~key.duplicated(["u", "i"]).to_numpy()
    sel = order[keep]
    cnt = np.bincount(u[keep], minlength=len(log["uid"].cat.categories))
    ok_u = np.flatnonzero(cnt >= min_len)
    names = np.asarray(log["uid"].cat.categories.astype(str))
    if n_sub:
        uids = np.array(sorted(names[ok_u]))          # identical to build(): sorted string uids, same RNG
        if len(uids) > n_sub:
            rng = np.random.default_rng(SUBSAMPLE_SEED)
            chosen = set(rng.choice(uids, n_sub, replace=False))
            ok_u = np.array([c for c in ok_u if names[c] in chosen])
    mask = np.isin(log["uid"].cat.codes.to_numpy()[sel], ok_u)
    sub = log.iloc[np.sort(sel[mask])]
    all_ex = sorted(log["ex"].cat.categories[np.unique(log["ex"].cat.codes[log["ex"].cat.codes >= 0])].astype(str))
    del log
    out = pd.DataFrame({
        "uid": sub["uid"].astype(str).to_numpy(),
        "item": (sub["ex"].astype(str) + "|" + sub["pt"].astype(str)).to_numpy(),
        "concept": sub["ex"].astype(str).to_numpy(),
        "correct": sub["correct"].to_numpy(np.int64),
        "ts": sub["ts"].to_numpy(),
    })
    ex = pd.read_csv(_find(d, "junyi_Exercise_table.csv"), low_memory=False)
    exname = _col(ex, "name")
    namecol = "pretty_display_name" if "pretty_display_name" in ex.columns else exname
    precol = _col(ex, "prerequisites")
    cname = {str(r[exname]): str(r[namecol]) for _, r in ex.iterrows()}
    prereq = []
    for _, r in ex.iterrows():
        p = r.get(precol)
        if isinstance(p, str) and p.strip():
            for a_ in p.split(","):
                a_ = a_.strip()
                if a_:
                    prereq.append((a_, str(r[exname])))
    return out, cname, {"prereq_names": prereq, "already_subsampled": bool(n_sub), "all_concepts": all_ex}


def read_ednet(d: str, n_learners: int, min_len: int, user_item_dedup: bool = False):
    q = pd.read_csv(os.path.join(d, "contents", "questions.csv"))
    q["tag0"] = q["tags"].astype(str).str.split(";").str[0].astype(int)
    q = q[q["tag0"] >= 0]
    ans = dict(zip(q["question_id"], q["correct_answer"]))
    tag = dict(zip(q["question_id"], q["tag0"]))
    part = dict(zip(q["question_id"], q["part"]))
    files = sorted(glob.glob(os.path.join(d, "KT1", "u*.csv")))
    rng = np.random.default_rng(SUBSAMPLE_SEED)
    rng.shuffle(files)
    frames, kept = [], 0
    for f in files:
        u = pd.read_csv(f)
        u = u[u["question_id"].isin(tag)]
        u = u.drop_duplicates(["timestamp", "question_id"])
        if user_item_dedup:
            u = u.sort_values("timestamp", kind="mergesort").drop_duplicates(["question_id"], keep="first")
        if len(u) < min_len:
            continue
        uid = os.path.basename(f)[1:-4]
        frames.append(pd.DataFrame({
            "uid": uid,
            "item": u["question_id"].astype(str),
            "concept": u["question_id"].map(tag).astype(int).astype(str),
            "correct": (u["user_answer"] == u["question_id"].map(ans)).astype(int),
            "ts": u["timestamp"].astype(np.float64) / 1e3,
        }))
        kept += 1
        if n_learners and kept >= n_learners:
            break
    out = pd.concat(frames, ignore_index=True)
    tag_part = {}
    for qid, tags in zip(q["question_id"], q["tags"].astype(str).str.split(";")):
        for t in tags:
            if t.lstrip("-").isdigit() and int(t) >= 0:
                tag_part.setdefault(int(t), part[qid])
    cname = {str(t): f"TOEIC Part {tag_part[t]} skill tag {t}" for t in tag_part}
    # all tags of the question bank (188 = Table 1 '#Conc'); a question's concept is its first tag
    return out, cname, {"already_subsampled": True, "all_concepts": [str(t) for t in tag_part]}


def read_xes3g5m(d: str):
    """XES3G5M (ai4ed): question-level sequences; the concept tree comes from questions.json, whose 'kc_routes'
    are paths 'root----...----KC name'; kc_routes_map.json maps KC ids to KC names."""
    root = os.path.join(d, "XES3G5M")
    meta = os.path.dirname(glob.glob(os.path.join(root, "**", "kc_routes_map.json"), recursive=True)[0])
    kc_name = {str(k): str(v) for k, v in json.load(open(os.path.join(meta, "kc_routes_map.json"), encoding="utf-8")).items()}
    questions = json.load(open(os.path.join(meta, "questions.json"), encoding="utf-8"))
    name_to_kc = {}
    for k, v in kc_name.items():
        name_to_kc.setdefault(v, k)
    route_of = {}
    for q in questions.values():
        for rt in q.get("kc_routes", []) or []:
            segs = [x for x in str(rt).split("----") if x]
            if segs and segs[-1] in name_to_kc:
                kid = name_to_kc[segs[-1]]
                if kid not in route_of or len(segs) > len(route_of[kid]):
                    route_of[kid] = segs
    files = [f for f in glob.glob(os.path.join(root, "**", "*quelevel*.csv"), recursive=True)
             if "window" not in os.path.basename(f) and "__MACOSX" not in f]
    frames = []
    for f in files:
        df = pd.read_csv(f, usecols=["uid", "questions", "concepts", "responses", "timestamps"])
        for col in ("questions", "concepts", "responses", "timestamps"):
            df[col] = df[col].astype(str).str.split(",")
        df = df.explode(["questions", "concepts", "responses", "timestamps"], ignore_index=True)
        df = df[(df["responses"] != "-1") & (df["questions"] != "-1")]
        frames.append(pd.DataFrame({
            "uid": df["uid"].astype(str), "item": df["questions"].astype(str),
            "concept": df["concepts"].astype(str).str.split("_").str[0],
            "correct": df["responses"].astype(int).clip(0, 1),
            "ts": df["timestamps"].astype(np.float64) / 1e3}))
    out = pd.concat(frames, ignore_index=True).drop_duplicates(["uid", "ts", "item"])
    cname = {k: kc_name.get(k, k) for k in out["concept"].unique()}
    routes = {k: route_of.get(k, [cname[k]]) for k in cname}
    return out, cname, {"routes": routes}


# --------------------------------------------------------------------------------------
def build(name: str, cfg) -> Dict:
    raw = os.path.join(cfg.project.data_root, "raw", name)
    min_len = cfg.data.min_seq_len
    n_sub = (cfg.data.subsample_learners or {}).get(name)
    if name == "assist2009":
        df, cname, meta = read_assist2009(raw)
    elif name == "assist2017":
        df, cname, meta = read_assist2017(raw)
    elif name == "junyi":
        rule = (cfg.data.get("dedup_rule") or {}).get(name, "event")
        df, cname, meta = read_junyi(raw, n_sub, min_len, ("user_item" if rule == "user_item" else "event")
                                     if cfg.data.deduplicate else "none")
    elif name == "ednet":
        df, cname, meta = read_ednet(raw, n_sub, min_len, (cfg.data.get("dedup_rule") or {}).get(name) == "user_item")
    elif name == "xes3g5m":
        df, cname, meta = read_xes3g5m(raw)
    else:
        raise ValueError(name)
    meta = meta or {}
    ts_is_index = bool(df.pop("ts_is_index").iloc[0]) if "ts_is_index" in df else False

    # ---- dedupe repeated interactions + order
    sort_cols = ["uid", "ts"] + (["order"] if "order" in df else [])
    df = df.sort_values(sort_cols, kind="mergesort")
    if cfg.data.deduplicate:
        df = df.drop_duplicates(["uid", "item", "ts"], keep="first")
        # [impl] which interactions count as "repeated" is not specified; per dataset, the rule that reproduces the
        # Table-1 interaction count is used ('event': same learner/item/time; 'user_item': repeated attempts at the
        # same question keep the first; EdNet-KT1: 2.31M vs 2.34M in Table 1, 'event' would give 2.77M)
        if (cfg.data.get("dedup_rule") or {}).get(name, "event") == "user_item":
            df = df.drop_duplicates(["uid", "item"], keep="first")
    # ---- min length
    cnt = df.groupby("uid")["item"].transform("size")
    df = df[cnt >= min_len]
    # ---- subsample by learner
    if n_sub and not meta.get("already_subsampled"):
        uids = np.array(sorted(df["uid"].unique()))
        if len(uids) > n_sub:
            rng = np.random.default_rng(SUBSAMPLE_SEED)
            keep = set(rng.choice(uids, n_sub, replace=False))
            df = df[df["uid"].isin(keep)]

    # ---- vocabularies
    concepts = sorted(df["concept"].unique())
    if (cfg.data.get("concept_vocab") or {}).get(name) in ("all_tags", "all_logged") and meta.get("all_concepts"):
        concepts = sorted(set(concepts) | set(meta["all_concepts"]))
    cidx = {c: i for i, c in enumerate(concepts)}
    items = sorted(df["item"].unique())
    iidx = {q: i for i, q in enumerate(items)}
    Nc = len(concepts)

    # ---- per-learner sequences with chronological split
    s_tr, s_va, _ = cfg.data.split
    seqs: List[Dict] = []
    for uid, g in df.groupby("uid", sort=True):
        n = len(g)
        c = g["concept"].map(cidx).to_numpy(np.int64)
        t = np.arange(n, dtype=np.float64) * cfg.data.time_unit_seconds if ts_is_index else g["ts"].to_numpy(np.float64)
        n_tr = int(round(n * s_tr))
        n_va = int(round(n * (s_tr + s_va))) - n_tr
        split = np.zeros(n, dtype=np.uint8)
        split[n_tr:n_tr + n_va] = 1
        split[n_tr + n_va:] = 2
        att = np.zeros(n, dtype=np.int64)
        seen: Dict[int, int] = {}
        for i, cc in enumerate(c):
            seen[cc] = seen.get(cc, 0) + 1
            att[i] = seen[cc]
        seqs.append({
            "uid": uid,
            "q": g["item"].map(iidx).to_numpy(np.int64),
            "c": c,
            "r": g["correct"].to_numpy(np.int64),
            "t": t,
            "split": split,
            "attempt": att,
        })

    # ---- concept graph (before semantic enrichment) and hierarchy levels
    depth_target = (cfg.data.hierarchy_depth or {}).get(name)
    if "prereq_names" in meta:
        edges = [(cidx[a], cidx[b]) for a, b in meta["prereq_names"] if a in cidx and b in cidx and a != b]
        edges = break_cycles(Nc, sorted(set(edges)))
        graph_source = "released prerequisite graph"
    elif "routes" in meta:
        # concept tree: connect each concept to the concepts whose route is its parent route, plus siblings
        routes = meta["routes"]
        by_parent: Dict[tuple, List[int]] = {}
        level = np.ones(Nc, dtype=np.int64)
        for c, i in cidx.items():
            r = routes.get(c, [c])
            level[i] = max(1, len(r))
            by_parent.setdefault(tuple(r[:-1]), []).append(i)
        name_to_idx = {}
        for c, i in cidx.items():
            r = routes.get(c, [c])
            name_to_idx[tuple(r)] = i
        edges = set()
        for c, i in cidx.items():
            r = tuple(routes.get(c, [c]))
            if r[:-1] in name_to_idx:
                edges.add((name_to_idx[r[:-1]], i))
        for sib in by_parent.values():
            for a, b in zip(sib[:-1], sib[1:]):
                edges.add((min(a, b), max(a, b)))
        edges = sorted(edges)
        graph_source = "released concept tree (routes)"
    else:
        dens = (cfg.data.target_density or {}).get(name)
        n_edges = int(round(dens * Nc * (Nc - 1) / 2)) if dens else 2 * Nc
        edges = mine_prerequisites(seqs, Nc, n_edges, cfg.data.prereq_min_support)
        graph_source = "mined prerequisite DAG (dataset releases no graph)"

    if "routes" in meta:
        lvl_raw = level
    else:
        lvl_raw = levels_from_dag(Nc, edges) if edges else np.ones(Nc, dtype=np.int64)
    level = compress_levels(lvl_raw, depth_target) if depth_target else lvl_raw
    if depth_target and int(lvl_raw.max()) != int(depth_target):
        print(f"[preprocess] WARNING {name}: graph depth {int(lvl_raw.max())} differs from the Table-1 depth {depth_target}; "
              + ("levels compressed proportionally." if lvl_raw.max() > depth_target else "levels kept as read (cannot deepen)."))

    # ---- training frequency, tail definition (Section 4.1)
    freq = np.zeros(Nc, dtype=np.int64)
    for s in seqs:
        np.add.at(freq, s["c"][s["split"] == 0], 1)
    q20 = np.quantile(freq, 0.2)
    low_freq = freq <= q20
    max_depth = int(level.max())
    tail_defined = max_depth > 3
    tail_concept = ((level >= 4) | low_freq) if tail_defined else np.zeros(Nc, dtype=bool)

    n_inter = int(sum(len(s["c"]) for s in seqs))
    density = 2 * len(edges) / max(Nc * (Nc - 1), 1)
    stats = {
        "learners": len(seqs), "interactions": n_inter, "concepts": Nc, "items": len(items),
        "avg_len": n_inter / max(len(seqs), 1), "density": density, "depth": max_depth,
        "depth_raw": int(lvl_raw.max()), "graph_source": graph_source, "n_edges": len(edges),
    }
    print(f"[preprocess] {name}: " + json.dumps(stats))
    return {
        "name": name, "concept_names": [cname.get(c, str(c)) for c in concepts], "concept_keys": concepts,
        "n_items": len(items), "n_concepts": Nc, "level": level, "level_raw": lvl_raw,
        "prereq_edges": np.array(edges, dtype=np.int64).reshape(-1, 2), "freq": freq,
        "low_freq": low_freq, "tail_concept": tail_concept, "tail_defined": tail_defined,
        "seqs": seqs, "stats": stats,
    }


def processed_path(cfg, name: str) -> str:
    return os.path.join(cfg.project.data_root, "processed", f"{name}.pkl")


def load_processed(cfg, name: str) -> Dict:
    p = processed_path(cfg, name)
    if not os.path.exists(p):
        save_processed(cfg, name)
    with open(p, "rb") as f:
        return pickle.load(f)


def save_processed(cfg, name: str) -> Dict:
    data = build(name, cfg)
    p = processed_path(cfg, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + f".{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        pickle.dump(data, f, protocol=4)
    os.replace(tmp, p)
    with open(p.replace(".pkl", "_stats.json"), "w") as f:
        json.dump(data["stats"], f, indent=2)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper.yaml")
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    for n in a.datasets or list(cfg.project.datasets) + list(cfg.project.external_datasets or []):
        save_processed(cfg, n)


if __name__ == "__main__":
    main()
