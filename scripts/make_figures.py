"""Result figures of the paper (Figs. 7-11 and D1) from outputs/.

    python scripts/make_figures.py --config configs/paper.yaml
Writes <output_root>/figures/fig7.pdf ... figD1.pdf (+ .png). A panel whose runs are missing shows "n/a" instead of
failing, so the script can be run at any stage of the reproduction.
"""
import argparse
import json
import os
import sys
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grace.config import load_config  # noqa: E402
from grace.metrics import auc, calibration_bins  # noqa: E402
from grace.report import DS, DSN, bl_preds, bl_runs, common_gids, get, load_runs, ms, preds  # noqa: E402
from grace.stats import friedman_nemenyi, learner_bootstrap  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
OURS, BASE, GREY = "#c0392b", "#2c6fbb", "#8c8c8c"


def m_(runs, key, scale=1.0):
    _, a, b = ms(runs, key, scale)
    return (np.nan if a is None else a), (np.nan if b is None else b)


def gm(runs, key):
    """mean over runs of a nested value, ignoring missing entries"""
    v = [get(r, key) for r in runs]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else np.nan


def panel(ax, title, fn):
    ax.set_title(title, loc="left")
    try:
        fn(ax)
    except Exception as e:  # never crash: mark the panel
        ax.clear()
        ax.set_title(title, loc="left")
        ax.text(0.5, 0.5, f"n/a\n({type(e).__name__})", ha="center", va="center", transform=ax.transAxes, color=GREY)
        ax.set_xticks([]); ax.set_yticks([])
        if os.environ.get("FIG_DEBUG"):
            traceback.print_exc()


def need(x):
    if x is None or (isinstance(x, float) and np.isnan(x)) or (isinstance(x, (list, tuple)) and len(x) == 0):
        raise ValueError("missing")
    return x


def methods_available(root):
    from grace.baselines.models import DISPLAY
    return [m for m in DISPLAY if os.path.isdir(os.path.join(root, "baselines", "main", m))], DISPLAY


def save(fig, root, name):
    out = os.path.join(root, "figures")
    os.makedirs(out, exist_ok=True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"[figures] {os.path.join(out, name)}.pdf")


# ------------------------------------------------------------------------------------------------ Fig. 7
def fig7(root, full):
    meths, DISPLAY = methods_available(root)
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.5))
    for i, ds in enumerate(DS):
        ax = axs.flat[i] if i < 3 else axs.flat[3]
        def f(ax, ds=ds):
            pts = 0
            for m in meths:
                r = bl_runs(root, "main", m, ds)
                (a, sa), (e, se) = m_(r, "test.auc"), m_(r, "test.ece", 100)
                if a is not None:
                    ax.errorbar(e, a, xerr=se, yerr=sa, fmt="o", ms=3, color=BASE, alpha=0.7, lw=0.6)
                    ax.annotate(DISPLAY[m], (e, a), fontsize=5, alpha=0.7)
                    pts += 1
            (a, sa), (e, se) = m_(full[ds], "gated.auc"), m_(full[ds], "gated.ece", 100)
            need(a)
            ax.errorbar(e, a, xerr=se, yerr=sa, fmt="*", ms=9, color=OURS, label="GRACE-KT")
            ax.invert_xaxis(); ax.set_xlabel("ECE (×10⁻², reversed)"); ax.set_ylabel("AUC")
        panel(ax, f"({'abcd'[i]}) {DSN[ds]}", f)
    def fe(ax):
        pg = need(preds(root, "full", "assist2017"))[0]
        bp = bl_preds(root, "main", "bdgkt", "assist2017")
        for lab, y, p, col in ([("GRACE-KT", pg["y"], pg["p_gated"], OURS)] + ([("BDGKT", bp[0]["y"], bp[0]["p"], BASE)] if bp else [])):
            n, a, c = calibration_bins(y, p, 15)
            k = n > 0
            ax.plot(c[k], a[k], "o-", ms=3, color=col, label=lab)
        ax.plot([0, 1], [0, 1], ":", color=GREY); ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.legend(frameon=False)
    panel(axs.flat[4], "(e) Reliability, ASSIST2017", fe)
    def ff(ax):
        x = np.arange(len(DS))
        series = [("BDGKT", [bl_runs(root, "main", "bdgkt", d) for d in DS], "test.ece", "temperature_scaled.ece", BASE),
                  ("UKT", [bl_runs(root, "main", "ukt", d) for d in DS], "test.ece", "temperature_scaled.ece", "#27ae60"),
                  ("GRACE-KT", [full[d] for d in DS], "gated.ece", "temperature_scaled.gated.ece", OURS)]
        any_ = False
        for j, (lab, runs, k0, k1, col) in enumerate(series):
            b = [ms(r, k0, 100)[1] for r in runs]; a = [ms(r, k1, 100)[1] for r in runs]
            if all(v is None for v in b):
                continue
            any_ = True
            ax.scatter(x + 0.2 * (j - 1), [np.nan if v is None else v for v in b], facecolors="none", edgecolors=col, label=f"{lab} before")
            ax.scatter(x + 0.2 * (j - 1), [np.nan if v is None else v for v in a], color=col, label=f"{lab} after")
        need(any_ or None)
        ax.set_xticks(x, [DSN[d] for d in DS], rotation=20); ax.set_ylabel("ECE (×10⁻²)"); ax.legend(frameon=False, fontsize=5)
    panel(axs.flat[5], "(f) Temperature scaling", ff)
    save(fig, root, "fig7")


# ------------------------------------------------------------------------------------------------ Fig. 8
COMP = ["euclidean", "fixed_radius", "const_tau_ret", "const_tau_fus", "fixed_budget_k32", "point_estimate", "dot_product",
        "fixed_forgetting", "wo_probit", "wo_brier", "wo_var_anchor", "symmetric_keys", "random_routing"]


def comp_delta(root, full, e, ds, key):
    if e == "random_routing":
        a, b = ms(full[ds], key.replace("gated", "random_routing"))[1], ms(full[ds], key)[1]
    elif e == "fixed_budget_k32":
        a, b = ms(load_runs(root, e, ds), key)[1], ms(load_runs(root, "full_k32", ds), key)[1]
    else:
        a, b = ms(load_runs(root, e, ds), key)[1], ms(full[ds], key)[1]
    return None if a is None or b is None else a - b


def fig8(root, full, strongest):
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    def fa(ax):
        y = np.arange(len(COMP)); ok = False
        for j, (ds, key, lab) in enumerate([("assist2017", "gated.auc", "AUC A17"), ("junyi", "gated.auc", "AUC Junyi"),
                                            ("junyi", "gated.tail_auc", "Tail Junyi"), ("ednet", "gated.tail_auc", "Tail EdNet")]):
            d = [comp_delta(root, full, e, ds, key) for e in COMP]
            ok |= any(v is not None for v in d)
            ax.barh(y + 0.2 * (j - 1.5), [0 if v is None else 1e3 * v for v in d], height=0.2, label=lab)
        need(ok or None)
        ax.set_yticks(y, COMP); ax.axvline(0, color="k", lw=0.5); ax.set_xlabel("Δ vs full (×10⁻³)"); ax.legend(frameon=False, fontsize=6)
    panel(axs[0, 0], "(a) ΔAUC and ΔTail-AUC", fa)
    def fb(ax):
        y = np.arange(len(COMP)); ok = False
        for j, ds in enumerate(["assist2017", "junyi", "ednet"]):
            d = [comp_delta(root, full, e, ds, "gated.ece") for e in COMP]
            ok |= any(v is not None for v in d)
            ax.barh(y + 0.25 * (j - 1), [0 if v is None else 100 * v for v in d], height=0.25, label=DSN[ds])
        need(ok or None)
        ax.set_yticks(y, COMP); ax.axvline(0, color="k", lw=0.5); ax.set_xlabel("ΔECE (×10⁻²)"); ax.legend(frameon=False, fontsize=6)
    panel(axs[0, 1], "(b) ΔECE", fb)
    def fc(ax):
        x = np.arange(len(DS)); dep, unc = [], []
        for ds in DS:
            f = ms(full[ds], "gated.auc")[1]
            d = f - (ms(load_runs(root, "wo_dcr", ds), "gated.auc")[1] or f)
            u = (f - (ms(load_runs(root, "point_estimate", ds), "gated.auc")[1] or f)) + (f - (ms(load_runs(root, "fixed_forgetting", ds), "gated.auc")[1] or f)) \
                + (f - ms(full[ds], "light.auc")[1])
            dep.append(d); unc.append(u)
        ax.bar(x, dep, label="depth side", color=BASE); ax.bar(x, unc, bottom=dep, label="uncertainty side", color=OURS)
        for i, (d, u) in enumerate(zip(dep, unc)):
            if d + u > 0:
                ax.text(i, d + u, f"{100 * u / (d + u):.0f}%", ha="center", va="bottom", fontsize=6)
            mg = strongest.get(DS[i])
            if mg is not None:
                ax.scatter(i, mg, marker="D", color="k", s=12)
        ax.set_xticks(x, [DSN[d] for d in DS], rotation=20); ax.set_ylabel("AUC gain"); ax.legend(frameon=False, fontsize=6)
    panel(axs[1, 0], "(c) Within-model gain split", fc)
    def fd(ax):
        x = np.arange(2); w = 0.2
        for j, (lab, e, op) in enumerate([("Full", "full", "gated"), ("w/o DCR", "wo_dcr", "gated"), ("w/o gate", "full", "always"), ("w/o both", "wo_dcr", "always")]):
            vals = [m_(load_runs(root, e, d), f"{op}.tail_auc") for d in ("junyi", "ednet")]
            need(vals[0][0])
            ax.bar(x + w * (j - 1.5), [v[0] for v in vals], w, yerr=[v[1] for v in vals], label=lab)
        ax.set_xticks(x, ["Junyi", "EdNet-KT1"]); ax.set_ylabel("Tail-AUC"); ax.legend(frameon=False, fontsize=6)
        lo = min(min(m_(load_runs(root, e, d), f"{o}.tail_auc")[0] or 1 for d in ("junyi", "ednet")) for e, o in [("full", "gated"), ("wo_dcr", "always")])
        ax.set_ylim(lo - 0.02, None)
    panel(axs[1, 1], "(d) Mechanism-level Tail-AUC", fd)
    save(fig, root, "fig8")


# ------------------------------------------------------------------------------------------------ Fig. 9
def fig9(root, full):
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.5))
    def fa(ax):
        x = np.arange(len(DS))
        for j, k in enumerate(("a_ret", "a_rad", "a_fus")):
            v = [m_(full[d], f"depth_diag.{k}") for d in DS]
            need(v[0][0])
            ax.bar(x + 0.25 * (j - 1), [a[0] for a in v], 0.25, yerr=[a[1] for a in v], label=k)
        ax.axhline(0, color="k", lw=0.5); ax.set_xticks(x, [DSN[d] for d in DS], rotation=20); ax.legend(frameon=False, fontsize=6)
    panel(axs[0, 0], "(a) Learned depth slopes", fa)
    def fb(ax):
        x = np.arange(len(DS))
        for j, k in enumerate(("rho_rhat_level", "rho_neff_level", "rho_rhat_logfreq")):
            v = [m_(full[d], f"depth_diag.{k}")[0] for d in DS]
            need(v[0])
            ax.bar(x + 0.25 * (j - 1), v, 0.25, label=k.replace("rho_", "ρ "))
        ax.axhline(0, color="k", lw=0.5); ax.set_xticks(x, [DSN[d] for d in DS], rotation=20); ax.legend(frameon=False, fontsize=6)
    panel(axs[0, 1], "(b) Spearman correlations", fb)
    for pi, ds in enumerate(("junyi", "ednet")):
        def fcd(ax, ds=ds):
            subs = ["deep_only", "lowfreq_only", "deep_and_lowfreq", "head"]; x = np.arange(4)
            f = [ms(full[ds], f"tail_split.{s}.auc")[1] for s in subs]
            need(f[0])
            for j, e in enumerate(("wo_dcr", "euclidean")):
                v = [ms(load_runs(root, e, ds), f"tail_split.{s}.auc")[1] for s in subs]
                ax.bar(x + 0.35 * (j - 0.5), [0 if (a is None or b is None) else 1e3 * (b - a) for a, b in zip(v, f)], 0.35, label=e)
            ax.set_xticks(x, subs, rotation=20); ax.set_ylabel("AUC loss (×10⁻³)"); ax.legend(frameon=False, fontsize=6)
        panel(axs[0, 2] if pi == 0 else axs[1, 0], f"({'cd'[pi]}) Tail split, {DSN[ds]}", fcd)
    def fe(ax):
        cells = [("orig/full", "full", "wo_dcr"), ("orig/down", "junyi_down", "junyi_down_wo_dcr"),
                 ("3-lvl/full", "junyi_compressed", "junyi_compressed_wo_dcr"), ("3-lvl/down", "junyi_down_compressed", "junyi_down_compressed_wo_dcr")]
        vals = []
        for lab, a, b in cells:
            ra, rb = load_runs(root, a, "junyi"), load_runs(root, b, "junyi")
            d = [get(x, "gated.tail_auc") - get(y, "gated.tail_auc") for x, y in zip(ra, rb) if get(x, "gated.tail_auc") is not None and get(y, "gated.tail_auc") is not None]
            vals.append((np.mean(d), np.std(d, ddof=1) if len(d) > 1 else 0) if d else (np.nan, 0))
        need(None if all(np.isnan(v[0]) for v in vals) else vals)
        ax.bar(range(4), [v[0] for v in vals], yerr=[v[1] for v in vals], color=[OURS, OURS, GREY, GREY])
        ax.set_xticks(range(4), [c[0] for c in cells], rotation=20); ax.set_ylabel("ΔTail-AUC (full − w/o DCR)")
    panel(axs[1, 1], "(e) Hierarchy × scale (Junyi)", fe)
    def ff(ax):
        labs = [("K=8", "full"), ("K=32 depth", "full_k32"), ("K=32 fixed", "fixed_budget_k32")]
        v = [m_(load_runs(root, e, "junyi"), "gated.tail_auc") for _, e in labs]
        need(v[0][0])
        ax.errorbar(range(3), [a[0] for a in v], yerr=[a[1] for a in v], fmt="o", color=OURS)
        for i, (_, e) in enumerate(labs):
            n = ms(load_runs(root, e, "junyi"), "depth_diag.n_ret_mean")[1]
            if n is not None and v[i][0] is not None:
                ax.text(i, v[i][0], f"N_ret={n:.1f}", fontsize=6, ha="center", va="bottom")
        ax.set_xticks(range(3), [l for l, _ in labs]); ax.set_ylabel("Junyi Tail-AUC")
    panel(axs[1, 2], "(f) Retrieval budget", ff)
    save(fig, root, "fig9")


# ------------------------------------------------------------------------------------------------ Fig. 10
def fig10(root, full):
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.5))
    runs = full["ednet"]
    def fa(ax):
        lad = need(get(need(runs)[0], "gate_ladder"))
        for sig, sty in zip(("random", "confidence", "mc_dropout", "variance", "oracle"), ("x--", "s-", "^-", "o-", "d:")):
            if sig not in lad:
                continue
            ks = sorted((k for k in lad[sig] if k.startswith("r")), key=lambda k: lad[sig][k]["call_rate"])
            ax.plot([100 * gm(runs, f"gate_ladder.{sig}.{k}.call_rate") for k in ks], [gm(runs, f"gate_ladder.{sig}.{k}.auc") for k in ks], sty, ms=3, label=sig)
        ax.axhline(ms(runs, "light.auc")[1], ls=":", color=GREY); ax.axhline(ms(runs, "always.auc")[1], ls=":", color="k")
        ax.set_xlabel("call rate (%)"); ax.set_ylabel("AUC"); ax.legend(frameon=False, fontsize=6)
    panel(axs[0, 0], "(a) Gate signals", fa)
    def fb(ax):
        lad = need(get(need(runs)[0], "gate_ladder"))
        sigs = [s for s in ("random", "confidence", "mc_dropout", "variance", "oracle") if s in lad]
        x = np.arange(len(sigs))
        for j, (k, lab) in enumerate((("recovered", "gain recovered"), ("p_err_given_call", "P(err|call)"), ("p_call_given_err", "P(call|err)"))):
            ax.bar(x + 0.25 * (j - 1), [100 * gm(runs, f"gate_ladder.{s}.r20.{k}") for s in sigs], 0.25, label=lab)
        ax.set_xticks(x, sigs, rotation=20); ax.set_ylabel("%"); ax.legend(frameon=False, fontsize=6)
    panel(axs[0, 1], "(b) At 20% call rate", fb)
    def fc(ax):
        x = np.arange(len(DS))
        ref = [ms(bl_runs(root, "main", "bdgkt", d), "test.auc")[1] for d in DS]
        need(ref[0])
        for j, (lab, op_open, op_fill, src) in enumerate([("BDGKT", "test.auc", "with_head.auc", "bdgkt"), ("UKT", "test.auc", "with_head.auc", "ukt"),
                                                          ("GRACE-KT", "light.auc", "gated.auc", None)]):
            o = [ms(full[d] if src is None else bl_runs(root, "main", src, d), op_open)[1] for d in DS]
            f = [ms(full[d] if src is None else bl_runs(root, "main", src, d), op_fill)[1] for d in DS]
            ax.scatter(x + 0.2 * (j - 1), [np.nan if (a is None or r is None) else a - r for a, r in zip(o, ref)], facecolors="none", edgecolors=f"C{j}")
            ax.scatter(x + 0.2 * (j - 1), [np.nan if (a is None or r is None) else a - r for a, r in zip(f, ref)], color=f"C{j}", label=lab)
        ax.axhline(0, color="k", lw=0.5); ax.set_xticks(x, [DSN[d] for d in DS], rotation=20); ax.set_ylabel("AUC − BDGKT"); ax.legend(frameon=False, fontsize=6)
    panel(axs[0, 2], "(c) Equal access to the head", fc)
    def fd(ax):
        lat = need(get(need(runs)[0], "latency"))
        pts = [("light", lat["light_ms"][0], ms(runs, "light.auc")[1]), ("gated", lat["gated_ms"][0], ms(runs, "gated.auc")[1]),
               ("always", lat["light_ms"][0] + lat["reason_call_ms"][0], ms(runs, "always.auc")[1])]
        ax.plot([p[1] for p in pts], [p[2] for p in pts], "*-", color=OURS, label="GRACE-KT")
        meths, DISPLAY = methods_available(root)
        for m in meths:
            r = bl_runs(root, "main", m, "ednet")
            l, a = ms(r, "latency_ms")[1], ms(r, "test.auc")[1]
            if l is not None and a is not None:
                ax.scatter(l, a, color=BASE, s=10); ax.annotate(DISPLAY[m], (l, a), fontsize=5)
        ax.set_xscale("log"); ax.set_xlabel("latency (ms)"); ax.set_ylabel("AUC"); ax.legend(frameon=False, fontsize=6)
    panel(axs[1, 0], "(d) AUC vs latency (EdNet-KT1)", fd)
    def fe(ax):
        cs = json.load(open(os.path.join(root, "chains_study", "ednet", "chains.json")))
        x = np.arange(3)
        for j, mode in enumerate(("alone", "default")):
            v = [np.mean([r["auc_routed"] for r in cs.get(f"chains{c}_{mode}", [{"auc_routed": np.nan}])]) for c in (1, 3, 5)]
            ax.bar(x + 0.35 * (j - 0.5), v, 0.35, label="with light state" if mode == "default" else "without")
        tk = [np.mean([r["tokens_per_call"] for r in cs.get(f"chains{c}_default", [{"tokens_per_call": np.nan}])]) for c in (1, 3, 5)]
        ax.set_xticks(x, [f"{c} chains\n{t:.0f} tok" for c, t in zip((1, 3, 5), tk)]); ax.set_ylabel("routed-subset AUC"); ax.legend(frameon=False, fontsize=6)
    panel(axs[1, 1], "(e) Reasoning chains", fe)
    def ff(ax):
        cs = json.load(open(os.path.join(root, "full", "ednet", "seed0", "case_studies.json")))
        txt = []
        for k in ("success", "failure"):
            for c in cs.get(k, [])[:1]:
                txt.append(f"{k.upper()}: target “{c['target'][:40]}”, y={c['y']}, light p={c['p_light']:.2f}, v={c['v']:.3f} "
                           f"→ after reasoning {c['p_after_reasoning']:.2f}\n  {c['chains'][0][:160]}")
        need(txt)
        ax.axis("off"); ax.text(0, 1, "\n\n".join(txt), va="top", fontsize=5.5, wrap=True, family="monospace")
    panel(axs[1, 2], "(f) Success and failure case", ff)
    save(fig, root, "fig10")


# ------------------------------------------------------------------------------------------------ Fig. 11
def fig11(root, full, B):
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.5))
    buckets = [("1-5", lambda a: a <= 5), ("6-20", lambda a: (a >= 6) & (a <= 20)), ("21-50", lambda a: (a >= 21) & (a <= 50)), (">50", lambda a: a > 50)]
    def fa(ax):
        pf, pb = need(preds(root, "full", "junyi")), bl_preds(root, "main", "bdgkt", "junyi")
        g = [[auc(p["y"][f(p["attempt"])], p["p_gated"][f(p["attempt"])]) for p in pf] for _, f in buckets]
        ax.errorbar(range(4), [np.nanmean(x) for x in g], yerr=[np.nanstd(x) for x in g], fmt="o-", color=OURS, label="GRACE-KT")
        if pb:
            b = [[auc(p["y"][f(p["attempt"])], p["p"][f(p["attempt"])]) for p in pb] for _, f in buckets]
            ax.errorbar(range(4), [np.nanmean(x) for x in b], yerr=[np.nanstd(x) for x in b], fmt="s-", color=BASE, label="BDGKT")
            for i in range(4):
                ax.text(i, np.nanmean(g[i]), f"{np.nanmean(g[i]) - np.nanmean(b[i]):+.4f}", color=OURS, fontsize=6, va="bottom")
        cr = [ms(full["junyi"], f"cold_start.{k}.call_rate", 100)[1] for k, _ in buckets]
        ax.set_xticks(range(4), [f"{k}\n{c:.0f}% calls" if c is not None else k for (k, _), c in zip(buckets, cr)]); ax.set_ylabel("AUC"); ax.legend(frameon=False, fontsize=6)
    panel(axs[0, 0], "(a) Junyi AUC by attempt index", fa)
    def fb(ax):
        rows = []
        for ds in ("junyi", "ednet"):
            pf, px = preds(root, "full", ds), preds(root, "fixed_forgetting", ds)
            if not (pf and px):
                continue
            k = min(len(pf), len(px))
            pf, px = common_gids(pf[:k], px[:k])
            if not pf or len(pf[0]["gid"]) < 50:
                continue
            m = pf[0]["attempt"] <= 5
            for lab, mm in (("cold 1-5", m), ("all", np.ones_like(m))):
                r = learner_bootstrap([p["y"][mm] for p in pf[:k]], [p["p_gated"][mm] for p in pf[:k]], [q["p_gated"][mm] for q in px[:k]],
                                      [p["learner"][mm] for p in pf[:k]], auc, B)
                rows.append((f"{DSN[ds]}\n{lab}", r["diff"], r["ci"]))
        need(rows)
        ax.errorbar(range(len(rows)), [r[1] for r in rows], yerr=[[r[1] - r[2][0] for r in rows], [r[2][1] - r[1] for r in rows]], fmt="o", color=OURS)
        ax.axhline(0, color="k", lw=0.5); ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=6); ax.set_ylabel("ΔAUC coupled − fixed")
    panel(axs[0, 1], "(b) Coupled vs fixed forgetting", fb)
    def fc(ax):
        meths, _ = methods_available(root)
        ok = False
        for ds in ("junyi", "ednet"):
            ys = []
            for f in (10, 25, 50, 75, 100):
                g = ms(load_runs(root, "full" if f == 100 else f"frac{f}", ds), "gated.auc")[1]
                c = [ms(bl_runs(root, "main" if f == 100 else f"frac{f}", m, ds), "test.auc")[1] for m in meths]
                c = [x for x in c if x is not None]
                ys.append(g - max(c) if (g is not None and c) else np.nan)
            ok |= not all(np.isnan(ys))
            ax.plot([10, 25, 50, 75, 100], ys, "o-", label=DSN[ds])
        need(ok or None)
        ax.axhline(0, color="k", lw=0.5); ax.set_xlabel("training fraction (%)"); ax.set_ylabel("AUC margin over strongest baseline"); ax.legend(frameon=False, fontsize=6)
    panel(axs[0, 2], "(c) Data efficiency", fc)
    def fd(ax):
        import pickle
        pf, pb = need(preds(root, "full", "ednet")), need(bl_preds(root, "main", "tgmn", "ednet"))
        dd = pickle.load(open(os.path.join(CFG.project.data_root, "processed", "ednet.pkl"), "rb"))
        abil = np.array([s["r"][s["split"] == 0].mean() if (s["split"] == 0).any() else np.nan for s in dd["seqs"]])
        actv = np.array([(s["split"] == 0).sum() for s in dd["seqs"]])
        qa, qv = np.nanquantile(abil, [0.25, 0.75]), np.quantile(actv, [0.25, 0.75])
        groups = {"abil low": lambda l: abil[l] <= qa[0], "abil mid": lambda l: (abil[l] > qa[0]) & (abil[l] < qa[1]), "abil high": lambda l: abil[l] >= qa[1],
                  "act low": lambda l: actv[l] <= qv[0], "act mid": lambda l: (actv[l] > qv[0]) & (actv[l] < qv[1]), "act high": lambda l: actv[l] >= qv[1]}
        d = []
        for g, f in groups.items():
            a = np.nanmean([auc(p["y"][f(p["learner"])], p["p_gated"][f(p["learner"])]) for p in pf])
            b = np.nanmean([auc(p["y"][f(p["learner"])], p["p"][f(p["learner"])]) for p in pb])
            d.append(a - b)
        ax.bar(range(6), d, color=OURS); ax.set_xticks(range(6), list(groups), rotation=20); ax.set_ylabel("AUC margin over TGMN")
    panel(axs[1, 0], "(d) EdNet-KT1 subgroups", fd)
    def fe(ax):
        base = need(ms(full["junyi"], "gated.auc")[1])
        lv = [0, 10, 20, 30]
        ax.plot(lv, [0] + [(ms(load_runs(root, f"noise{n}", "junyi"), "gated.auc")[1] or np.nan) - base for n in lv[1:]], "o-", color=OURS, label="GRACE-KT")
        for m, col in (("bdgkt", BASE), ("metapath_kt", "#27ae60")):
            b0 = ms(bl_runs(root, "main", m, "junyi"), "test.auc")[1]
            if b0 is not None:
                ax.plot(lv, [0] + [(ms(bl_runs(root, f"noise{n}", m, "junyi"), "test.auc")[1] or np.nan) - b0 for n in lv[1:]], "s-", color=col, label=m)
        ax.set_xlabel("perturbed edges (%)"); ax.set_ylabel("ΔAUC vs clean"); ax.legend(frameon=False, fontsize=6)
    panel(axs[1, 1], "(e) Concept-graph noise (Junyi)", fe)
    def ff(ax):
        from grace.experiments import TRANSFER
        labs, zs, ft = [], [], []
        for s_, t_ in TRANSFER:
            gz = ms(load_runs(root, f"transfer_zs_{s_}_to_{t_}", t_), "gated.auc")[1]
            bz = ms(bl_runs(root, f"transfer_zs_{s_}_to_{t_}", "bdgkt", t_), "test.auc")[1]
            gf = ms(load_runs(root, f"transfer_ft_{s_}_to_{t_}", t_), "gated.auc")[1]
            bf = ms(bl_runs(root, f"transfer_ft_{s_}_to_{t_}", "bdgkt", t_), "test.auc")[1]
            labs.append(f"{DSN[s_][:6]}→{DSN[t_][:6]}")
            zs.append(np.nan if None in (gz, bz) else gz - bz); ft.append(np.nan if None in (gf, bf) else gf - bf)
        need(None if all(np.isnan(zs + ft)) else zs)
        x = np.arange(len(labs))
        ax.bar(x - 0.2, zs, 0.4, label="zero-shot"); ax.bar(x + 0.2, ft, 0.4, label="fine-tuned 10%")
        ax.axhline(0, color="k", lw=0.5); ax.set_xticks(x, labs, rotation=20, fontsize=6); ax.set_ylabel("GRACE-KT − BDGKT"); ax.legend(frameon=False, fontsize=6)
    panel(axs[1, 2], "(f) Transfer", ff)
    save(fig, root, "fig11")


# ------------------------------------------------------------------------------------------------ Fig. D1
def figD1(root, full):
    meths, DISPLAY = methods_available(root)
    names = [DISPLAY[m] for m in meths] + ["GRACE-KT"]
    A = np.array([[ms(bl_runs(root, "main", m, d), "test.auc")[1] or np.nan for m in meths] + [ms(full[d], "gated.auc")[1] or np.nan] for d in DS])
    fig, ax = plt.subplots(figsize=(10, 3.5))
    def f(ax):
        if np.isnan(A).any() or A.shape[1] < 3:
            raise ValueError("missing")
        fr = friedman_nemenyi(A, True)
        r = np.array(fr["mean_ranks"]); o = np.argsort(r)
        ax.set_xlim(1, len(names)); ax.set_ylim(0, 1); ax.set_yticks([]); ax.invert_xaxis()
        for i, idx in enumerate(o):
            y = 0.9 - 0.8 * i / len(o)
            ax.plot([r[idx], r[idx]], [1, y], color=OURS if names[idx] == "GRACE-KT" else GREY, lw=0.6)
            ax.text(r[idx], y, f"{names[idx]} ({r[idx]:.2f})", fontsize=6, ha="left" if i < len(o) / 2 else "right", va="center")
        ax.plot([r[o[0]], r[o[0]] + fr["cd"]], [0.97, 0.97], color="k", lw=2)
        ax.text(r[o[0]] + fr["cd"] / 2, 0.99, f"CD = {fr['cd']:.2f}", ha="center", fontsize=7)
        ax.set_xlabel("mean AUC rank (1 = best)")
    panel(ax, "Fig. D1 Critical-difference diagram", f)
    save(fig, root, "figD1")


def main():
    global CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper.yaml")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    CFG = load_config(a.config, a.overrides)
    root = CFG.project.output_root
    full = {ds: load_runs(root, "full", ds) for ds in DS + ["xes3g5m"]}
    meths, _ = methods_available(root)
    strongest = {}
    for ds in DS:
        c = [ms(bl_runs(root, "main", m, ds), "test.auc")[1] for m in meths]
        c = [x for x in c if x is not None]
        g = ms(full[ds], "gated.auc")[1]
        if c and g is not None:
            strongest[ds] = g - max(c)
    for fn, args in ((fig7, (root, full)), (fig8, (root, full, strongest)), (fig9, (root, full)), (fig10, (root, full)),
                     (fig11, (root, full, int(CFG.eval.bootstrap))), (figD1, (root, full))):
        try:
            fn(*args)
        except Exception:
            traceback.print_exc()
            print(f"[figures] {fn.__name__} skipped")


if __name__ == "__main__":
    main()
