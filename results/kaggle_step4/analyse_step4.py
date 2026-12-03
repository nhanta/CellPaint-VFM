"""Summarise the fine-tuning controls (step4): standard augmentations followed by percentile scaling,
and re-imaging with one step only. Compared with the frozen model and with the E0 runs on the same
training set (step3_ablation_a E0 re-imaging, step3_ablation_c E0 standard augmentations).

  python results/kaggle_step4/analyse_step4.py   ->  step4_summary.csv, step4_pairs.csv next to this script
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent
sys.path.insert(0, str(RES.parent))
from cluster_stats import compare  # noqa: E402

EMB = "celldino_ca_perchannel_pct_t256"
RUNS = {"frozen": RES / "kaggle_step1/celldino/eval",
        "E0 re-imaging": RES / "kaggle_step3/a/eval_E0_phys",
        "E0 standard": RES / "kaggle_step3/c/eval_E0_std"}
HIST = {"E0 re-imaging": RES / "kaggle_step3/a/ablation/history_E0_phys_s0.json",
        "E0 standard": RES / "kaggle_step3/c/ablation/history_E0_std_s0.json"}
for s in (0, 1, 2):
    RUNS[f"standard then scaling s{s}"] = HERE / f"a/eval_std_rescale_s{s}"
    HIST[f"standard then scaling s{s}"] = HERE / f"a/controls/history_std_rescale_std_s{s}.json"
for nb, views in (("b1", ("thin", "blur", "xtalk")), ("b2", ("illum", "camera"))):
    for v in views:
        RUNS[f"only {v}"] = HERE / f"{nb}/eval_{v}_s0"
        HIST[f"only {v}"] = HERE / f"{nb}/controls/history_{v}_phys_s0.json"


def main():
    runs = {k: d for k, d in RUNS.items() if (d / f"{EMB}__none_nsc_pred.csv").exists()}
    rows = []
    for k, d in runs.items():
        r = {"run": k}
        for norm in ("none", "tvn_pooled"):
            for rule in ("nsc", "nscb"):
                x = pd.read_csv(d / f"{EMB}__{norm}_{rule}_pred.csv")
                r[f"{norm}_{rule}"] = round(100 * (x.pred == x.moa).mean(), 1)
        if k in HIST and HIST[k].exists():
            h = json.loads(HIST[k].read_text())["history"]
            r.update(val_field_start=round(h[0]["val_field"], 4), val_field_end=round(h[-1]["val_field"], 4),
                     val_plate_end=round(h[-1]["val_plate"], 4))
        rows.append(r)
    pd.DataFrame(rows).to_csv(HERE / "step4_summary.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    rng = np.random.default_rng(0)
    pairs = []
    for k, d in runs.items():
        for ref in ("frozen", "E0 re-imaging", "E0 standard"):
            if k in ("frozen", ref) or (k.startswith("E0") and ref != "frozen"):
                continue
            for norm in ("none", "tvn_pooled"):
                for rule in ("nsc", "nscb"):
                    pairs.append({"norm": norm, **compare(
                        "step4", k, lambda rule, d=d, n=norm: d / f"{EMB}__{n}_{rule}_pred.csv",
                        ref, lambda rule, n=norm, r=runs[ref]: r / f"{EMB}__{n}_{rule}_pred.csv", rule, rng)})
    p = pd.DataFrame(pairs).drop(columns="question")
    p.to_csv(HERE / "step4_pairs.csv", index=False)
    print(p[p.norm == "none"][["A", "B", "rule", "acc_A", "acc_B", "A_only", "B_only", "p_mcnemar",
                               "compounds_for_A", "compounds_for_B", "p_signflip_compound"]].to_string(index=False))


if __name__ == "__main__":
    main()
