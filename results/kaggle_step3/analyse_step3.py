"""Summarise the step-3 data-size and diversity ablation (E0-E3) of fine-tuning.

  python results/kaggle_step3/analyse_step3.py

Reads the per-treatment predictions written by evaluate.py, the training histories and the
leak-probe lines of the two Kaggle logs, and writes step3_summary.csv and step3_mcnemar.csv
next to this script. Reference runs: frozen CA (kaggle_step1) and the three original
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
}
HIST = {
    "E0_phys": HERE / "a/ablation/history_E0_phys_s0.json",
    "E1_phys": HERE / "a/ablation/history_E1_phys_s0.json",
    "E2_phys": HERE / "a/ablation/history_E2_phys_s0.json",
    "E3_phys": HERE / "b/ablation/history_E3_phys_s0.json",
    "E3_std": HERE / "b/ablation/history_E3_std_s0.json",
}
LOGS = [HERE / "a/cpvfm-step3-ablation-a.log", HERE / "b/cpvfm-step3-ablation-b.log"]


def pred(run: str, norm: str, rule: str) -> Path:
    return RUNS[run] / f"{EMB}__{norm}_{rule}_pred.csv"


def acc(path: Path) -> float:
    d = pd.read_csv(path)
    return round(100 * (d["pred"] == d["moa"]).mean(), 1)


def leak() -> dict:
    out = {}
    pat = re.compile(r"emb_(E\d_\w+?)/\S+: n=\d+ plate-acc=([\d.]+) batch-acc=([\d.]+)")
    for log in LOGS:
        for m in pat.finditer(log.read_text(encoding="utf-8")):
            out[m.group(1)] = (round(100 * float(m.group(2)), 1), round(100 * float(m.group(3)), 1))
    return out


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
    pairs += [("E3_phys", "E3_std"), ("E3_std", "frozen"), ("E2_phys", "E0_phys"),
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
