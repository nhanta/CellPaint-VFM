"""Paired comparisons reported in the paper (exact McNemar + bootstrap CI, see compare.py).

  python paper_stats.py            -> results/paper_stats.csv and a printed table

Prediction files are looked up in every results/**/eval directory, so new runs are picked up.
"""
import glob
import os

import pandas as pd

from compare import compare

ROOT = os.path.dirname(os.path.abspath(__file__))
PRED = {}
for f in glob.glob(os.path.join(ROOT, "results", "**", "*_pred.csv"), recursive=True):
    PRED.setdefault(os.path.basename(f), f)  # first hit wins; names are unique per config

PC, RGB = "perchannel_pct_t256", "rgb_pct_t256"
BACKBONES = ["resnet50_in1k", "dinov2_s", "dinov2_b", "dinov2_l", "dinov3_s", "dinov3_b", "dinov3_l"]
CA, HPA, CP = "celldino_ca_perchannel_pct_t256", "celldino_hpa_native_pct_t256", "celldino_cp_native_pct_t128"
REF = ["dinov2_b_" + PC, "dinov3_l_" + PC]

pairs = []  # (question, A, B, norm)
for m in BACKBONES:
    for n in ("none", "tvn_pooled"):
        pairs.append(("per-channel vs colour", f"{m}_{PC}", f"{m}_{RGB}", n))
for m in BACKBONES:
    for mode in (PC, RGB):
        pairs.append(("tvn_pooled vs none", f"{m}_{mode}", f"{m}_{mode}", ("tvn_pooled", "none")))
OP = "openphenom_native_pct_t256"
for c in (CA, HPA, CP, OP):
    pairs.append(("tvn_pooled vs none", c, c, ("tvn_pooled", "none")))
    for r in REF:
        for n in ("none", "tvn_pooled"):
            pairs.append(("Cell-DINO vs natural", c, r, n))
for n in ("none", "tvn_pooled"):
    pairs.append(("DINOv3 vs DINOv2", "dinov3_l_" + PC, "dinov2_b_" + PC, n))
    pairs.append(("DINOv3 vs DINOv2", "dinov3_l_" + RGB, "dinov2_b_" + RGB, n))
    pairs.append(("ResNet vs DINOv2", "resnet50_in1k_" + PC, "dinov2_b_" + PC, n))
    for mode in ("perchannel", "rgb"):
        for inp in ("plate", "plate_sqrt"):
            pairs.append(("plate scaling vs pct", f"dinov2_b_{mode}_{inp}_t256", f"dinov2_b_{mode}_pct_t256", n))
    for c in ("celldino_ca_perchannel", "celldino_hpa_native", "openphenom_native"):
        for inp in ("plate", "plate_sqrt"):
            pairs.append(("plate scaling vs pct", f"{c}_{inp}_t256", f"{c}_pct_t256", n))

rows = []
for q, a, b, n in pairs:
    na, nb = n if isinstance(n, tuple) else (n, n)
    for rule in ("nsc", "nscb"):
        fa, fb = PRED.get(f"{a}__{na}_{rule}_pred.csv"), PRED.get(f"{b}__{nb}_{rule}_pred.csv")
        if fa is None or fb is None:
            continue
        r = compare(fa, fb)
        rows.append({"question": q, "A": f"{a} [{na}]", "B": f"{b} [{nb}]", "rule": rule.upper(),
                     **{k: v for k, v in r.items() if k != "diff_ci95"},
                     "ci_low": r["diff_ci95"][0], "ci_high": r["diff_ci95"][1]})
out = pd.DataFrame(rows)
out.to_csv(os.path.join(ROOT, "results", "paper_stats.csv"), index=False)
pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_colwidth", 60)
print(out.to_string(index=False))
