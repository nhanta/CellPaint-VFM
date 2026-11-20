"""Paired comparison of two configurations on the same treatments.

  python compare.py <A_pred.csv> <B_pred.csv> [--boot 10000]

Inputs are *_nsc_pred.csv or *_nscb_pred.csv files written by evaluate.py (one row per
treatment with columns compound, concentration, moa, pred). For each treatment, A and B are
either correct or not; only discordant treatments carry information about the difference.
  exact McNemar test   two-sided binomial test on the discordant pairs (b = A right, B wrong;
                       c = A wrong, B right), p = P(Bin(b+c, 1/2) as or more extreme)
  bootstrap interval   95% percentile interval of accuracy(A) - accuracy(B), resampling
                       treatments with replacement
"""
from __future__ import annotations

import argparse
from math import comb

import numpy as np
import pandas as pd


def correct(path: str) -> pd.Series:
    d = pd.read_csv(path)
    key = d["compound"].astype(str) + "@" + d["concentration"].astype(str)
    return pd.Series((d["pred"] == d["moa"]).to_numpy(), index=key)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def compare(a_path: str, b_path: str, boot: int = 10000, seed: int = 0) -> dict:
    a, b = correct(a_path), correct(b_path)
    common = a.index.intersection(b.index)
    if len(common) != len(a) or len(common) != len(b):
        raise ValueError(f"treatment sets differ: {len(a)}, {len(b)}, common {len(common)}")
    a, b = a[common].to_numpy(), b[common].to_numpy()
    n_b, n_c = int((a & ~b).sum()), int((~a & b).sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (boot, len(a)))
    diff = (a[idx].mean(1) - b[idx].mean(1)) * 100
    return {"n": len(a), "acc_A": round(a.mean() * 100, 1), "acc_B": round(b.mean() * 100, 1),
            "A_only": n_b, "B_only": n_c, "p_mcnemar": round(mcnemar_exact(n_b, n_c), 4),
            "diff_ci95": (round(float(np.percentile(diff, 2.5)), 1),
                          round(float(np.percentile(diff, 97.5)), 1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    print(compare(args.a, args.b, args.boot))


if __name__ == "__main__":
    main()
