"""Table 7 from a rating sheet (LLM raters: audit_sample_rated.csv; human raters: audit_sample_human.csv).

    python scripts/table7.py outputs/full/junyi/seed0/audit_sample_rated.csv
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grace.raters import CRITERIA, compute_table7  # noqa: E402

path = sys.argv[1]
r = compute_table7(pd.read_csv(path), "human" if "human" in os.path.basename(path) else "llm", [])
print(f"Sampled for review / excluded for parse failure / evaluated: {r['sampled']} / {r['excluded_parse_failure']} / {r['evaluated']}")
print(f"Prerequisite-legal rate (evaluated sample): {r['legal']}/{r['evaluated']} = {100 * r['legal'] / max(r['evaluated'], 1):.1f}%")
print(f"Hallucinated-concept rate: {r['hallucinated']}/{r['evaluated']} = {100 * r['hallucinated'] / max(r['evaluated'], 1):.1f}%")
for c in CRITERIA:
    if c in r:
        print(f"{c.capitalize()} (1-5, mean±std; quadratic-weighted Cohen's κ): {r[c]['mean']:.2f}±{r[c]['std']:.2f}; κ={r[c]['kappa']:.2f}")
    else:
        print(f"{c}: not rated")
print(json.dumps(r, indent=2))
