"""Summarise the step-3 data-size and diversity ablation (E0-E3) of fine-tuning.

  python results/kaggle_step3/analyse_step3.py

Reads the per-treatment predictions written by evaluate.py, the training histories and the
plate and batch accuracies of results/leak_all_local.csv (all probes computed on one machine
by leak_all_local.py), and writes step3_summary.csv and step3_mcnemar.csv next to this script. Reference runs: frozen CA (kaggle_step1) and the three original
re-imaging runs on 8 plates x 96 fields (kaggle_step2 v2, s1, s2).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent
sys.path.insert(0, str(RES.parent))
from compare import compare  # noqa: E402

EMB = "celldino_ca_perchannel_pct_t256"
RUNS = {
    "frozen": RES / "kaggle_step1/celldino/eval",
    "orig_phys_s0": RES / "kaggle_step2/v2/eval_phys",
    "orig_phys_s1": RES / "kaggle_step2/s1/eval_phys",
    "orig_phys_s2": RES / "kaggle_step2/s2/eval_phys",
    "E0_phys": HERE / "a/eval_E0_phys",
    "E1_phys": HERE / "a/eval_E1_phys",
    "E2_phys": HERE / "a/eval_E2_phys",
    "E3_phys": HERE / "b/eval_E3_phys",
    "E3_std": HERE / "b/eval_E3_std",
    "E0_std": HERE / "c/eval_E0_std",
}
HIST = {
    "E0_phys": HERE / "a/ablation/history_E0_phys_s0.json",
    "E1_phys": HERE / "a/ablation/history_E1_phys_s0.json",
    "E2_phys": HERE / "a/ablation/history_E2_phys_s0.json",
    "E3_phys": HERE / "b/ablation/history_E3_phys_s0.json",
    "E3_std": HERE / "b/ablation/history_E3_std_s0.json",
    "E0_std": HERE / "c/ablation/history_E0_std_s0.json",
}
LEAK = RES / "leak_all_local.csv"
LEAK_NAMES = {"frozen": "frozen", "orig_phys_s0": "step2 v2 re-imaging", "orig_phys_s1": "step2 s1 re-imaging",
              "orig_phys_s2": "step2 s2 re-imaging", "E0_phys": "step3 E0 re-imaging (original 8x96)",
              "E1_phys": "step3 E1 re-imaging (double 8x192)", "E2_phys": "step3 E2 re-imaging (triple 8x288)",
              "E3_phys": "step3 E3 re-imaging (23 plates)", "E3_std": "step3 E3 standard (23 plates)",
              "E0_std": "step3 E0 standard (original 8x96)"}


def pred(run: str, norm: str, rule: str) -> Path:
    return RUNS[run] / f"{EMB}__{norm}_{rule}_pred.csv"


def acc(path: Path) -> float:
    d = pd.read_csv(path)
    return round(100 * (d["pred"] == d["moa"]).mean(), 1)


def leak() -> dict:
    """Plate and batch accuracy (percent) with the default PCA solver, as in Tables 2 and 4."""
    d = pd.read_csv(LEAK).set_index("config")
    return {run: (round(d.loc[name, "plate_randomized"], 1), round(d.loc[name, "batch_randomized"], 1))
            for run, name in LEAK_NAMES.items()}


def main():
    lk = leak()
    rows = []
    for run in RUNS:
        r = {"run": run}
        for norm in ("none", "tvn_pooled"):
            for rule in ("nsc", "nscb"):
                r[f"{norm}_{rule}"] = acc(pred(run, norm, rule))
        if run in HIST:
            h = json.loads(HIST[run].read_text())
            last = h["history"][-1] if "history" in h else {}
            r.update(n_plates=len(h["plates"]), n_fields=h["n_fields"], n_tiles=h["n_tiles"],
                     n_val_fields=h["n_val_fields"], val_plate_name=h["val_plate"],
                     val_field_end=last.get("val_field"), val_plate_end=last.get("val_plate"),
                     train_loss_end=last.get("train_loss"))
            first = h["history"][0] if "history" in h else {}
            r.update(val_field_start=first.get("val_field"), val_plate_start=first.get("val_plate"))
        if run in lk:
            r["plate_acc"], r["batch_acc"] = lk[run]
        rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(HERE / "step3_summary.csv", index=False)
    print(summ.to_string(index=False))

    pairs = [(e, ref) for e in ("E0_phys", "E1_phys", "E2_phys", "E3_phys")
             for ref in ("frozen", "orig_phys_s0")]
    pairs += [("E3_phys", "E3_std"), ("E3_std", "frozen"), ("E0_phys", "E0_std"), ("E0_std", "frozen"),
              ("E2_phys", "E0_phys"),
              ("E3_phys", "E2_phys"), ("E3_phys", "E0_phys")]
    mc = []
    for a, b in pairs:
        for norm in ("none", "tvn_pooled"):
            for rule in ("nsc", "nscb"):
                c = compare(str(pred(a, norm, rule)), str(pred(b, norm, rule)), boot=2000)
                mc.append({"A": a, "B": b, "profile": norm, "rule": rule, **c})
    mc = pd.DataFrame(mc)
    mc.to_csv(HERE / "step3_mcnemar.csv", index=False)
    print(mc.to_string(index=False))


if __name__ == "__main__":
    main()
