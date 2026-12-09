"""Registry of every GRACE-KT run reported in the paper.

Each experiment = config overrides + the datasets it is run on (5 seeds each unless stated).
Evaluation-only variants (w/o gate = always-on pole, w/o both = always-on pole of w/o DCR, random routing,
light-only pole, gate-signal ladder) are computed from the trained models of 'full' / 'wo_dcr' and need no
extra training.
"""
ALL4 = ["assist2009", "assist2017", "junyi", "ednet"]
DEEP = ["junyi", "ednet"]

EXPERIMENTS = {
    # ---------------- RQ1 / main result (Tables 2-4, 6, 7, D1-D11, D14, D17, D23-D25, D27)
    "full": {"overrides": {}, "datasets": ALL4, "suite": "main"},
    "xes3g5m": {"overrides": {}, "datasets": ["xes3g5m"], "suite": "main", "exp_name": "full"},

    # ---------------- RQ2 mechanism-level ablation (Table 5)
    "wo_dcr": {"overrides": {"model.retriever": "fixed_scope"}, "datasets": ALL4, "suite": "ablation"},

    # ---------------- RQ2 component-level ablation (Tables D15, D16, Fig. 8)
    "euclidean": {"overrides": {"model.geometry": "euclidean"}, "datasets": ALL4, "suite": "ablation"},
    "fixed_radius": {"overrides": {"model.freeze_slopes": ["rad"]}, "datasets": ALL4, "suite": "ablation"},
    "const_tau_ret": {"overrides": {"model.freeze_slopes": ["ret"]}, "datasets": ALL4, "suite": "ablation"},
    "const_tau_fus": {"overrides": {"model.freeze_slopes": ["fus"]}, "datasets": ALL4, "suite": "ablation"},
    "point_estimate": {"overrides": {"model.state": "point"}, "datasets": ALL4, "suite": "ablation"},
    "dot_product": {"overrides": {"model.kernel": "dot"}, "datasets": ALL4, "suite": "ablation"},
    "fixed_forgetting": {"overrides": {"model.lambda_couple": 0.0}, "datasets": ALL4, "suite": "ablation"},
    "wo_probit": {"overrides": {"model.probit": False}, "datasets": ALL4, "suite": "ablation"},
    "wo_brier": {"overrides": {"loss.lambda_c": 0.0}, "datasets": ALL4, "suite": "ablation"},
    "wo_var_anchor": {"overrides": {"loss.lambda_var": 0.0}, "datasets": ALL4, "suite": "ablation"},
    "symmetric_keys": {"overrides": {"model.symmetric_keys": True}, "datasets": ALL4, "suite": "ablation"},
    # budget binds only when K > B(c) (Table D21); no ASSIST2009 run in the paper
    "full_k32": {"overrides": {"graph.K": 32}, "datasets": ["assist2017", "junyi", "ednet"], "suite": "ablation"},
    "fixed_budget_k32": {"overrides": {"graph.K": 32, "model.budget": "fixed"}, "datasets": ["assist2017", "junyi", "ednet"], "suite": "ablation"},

    # ---------------- RQ3 (Tables D18-D22)
    "junyi_compressed": {"overrides": {"graph.compress_hierarchy": 3}, "datasets": ["junyi"], "suite": "rq3"},
    "junyi_compressed_wo_dcr": {"overrides": {"graph.compress_hierarchy": 3, "model.retriever": "fixed_scope"}, "datasets": ["junyi"], "suite": "rq3"},
    "junyi_down": {"overrides": {"data.downsample_learners": 2400}, "datasets": ["junyi"], "suite": "rq3"},
    "junyi_down_wo_dcr": {"overrides": {"data.downsample_learners": 2400, "model.retriever": "fixed_scope"}, "datasets": ["junyi"], "suite": "rq3"},
    "junyi_down_compressed": {"overrides": {"data.downsample_learners": 2400, "graph.compress_hierarchy": 3}, "datasets": ["junyi"], "suite": "rq3"},
    "junyi_down_compressed_wo_dcr": {"overrides": {"data.downsample_learners": 2400, "graph.compress_hierarchy": 3, "model.retriever": "fixed_scope"}, "datasets": ["junyi"], "suite": "rq3"},
    "sem_none": {"overrides": {"graph.semantic_edges": "none"}, "datasets": ["assist2017", "junyi", "ednet"], "suite": "rq3"},
    "sem_random": {"overrides": {"graph.semantic_edges": "random"}, "datasets": ["assist2017", "junyi", "ednet"], "suite": "rq3"},
    "rank_degree": {"overrides": {"graph.ranking": "degree"}, "datasets": ["assist2017", "junyi", "ednet"], "suite": "rq3"},
    "rank_random": {"overrides": {"graph.ranking": "random"}, "datasets": ["assist2017", "junyi", "ednet"], "suite": "rq3"},
    "window1": {"overrides": {"graph.window_w": 1}, "datasets": ["assist2017", "junyi", "ednet"], "suite": "rq3"},
    "window5": {"overrides": {"graph.window_w": 5}, "datasets": ["assist2017", "junyi", "ednet"], "suite": "rq3"},

    # ---------------- RQ5 (Tables D26, D29, D31)
    **{f"frac{int(f*100)}": {"overrides": {"train.train_fraction": f}, "datasets": DEEP, "suite": "rq5"} for f in (0.10, 0.25, 0.50, 0.75)},
    **{f"noise{int(f*100)}": {"overrides": {"graph.noise_frac": f}, "datasets": ["junyi"], "suite": "rq5"} for f in (0.10, 0.20, 0.30)},
    **{f"lambda{str(l).replace('.', 'p')}": {"overrides": {"model.lambda_couple": l}, "datasets": ["assist2017"], "suite": "rq5"} for l in (0.1, 0.5, 1.0)},
    **{f"b0_{b}_k32": {"overrides": {"graph.K": 32, "model.B0": b}, "datasets": ["assist2017", "junyi", "ednet"], "suite": "rq5"} for b in (16, 24, 48, 64)},
    # Table D12: pyKT split protocol (learner-level 80/20, five folds -> 'seed' = fold)
    "pykt_protocol": {"overrides": {"data.split_protocol": "pykt"}, "datasets": ALL4, "suite": "baselines_extra"},
    "curv_lr_1e-3": {"overrides": {"train.curvature_lr": 0.001}, "datasets": ["assist2017"], "suite": "rq5"},
}

# reasoning-chain study (Table D24) and transfer (Table D30) are separate scripts (scripts/chains_study.py,
# scripts/transfer.py) because they re-use trained checkpoints.
TRANSFER = [("assist2009", "assist2017"), ("assist2017", "assist2009"), ("junyi", "ednet"), ("ednet", "junyi")]
