"""Harmony as a batch-correction baseline on the BBBC021 well profiles (comparison added for the journal).

Harmony (Korsunsky et al. 2019) is a batch-correction method that is used as a baseline for Cell Painting
profiles (for example by Yan et al. 2025). It is applied here on principal components:

  field embeddings -> well mean (as in evaluate.py) -> PCA, 50 components, fitted on all wells
  -> Harmony with the plate, or with the batch (week), as the batch variable -> treatment mean -> 1-NN.

All settings were fixed before any result was seen: 50 components, default Harmony parameters of harmonypy,
random seeds 0 to 4, both batch variables reported. No MoA label enters the correction. The row "pca50" is
the same pipeline without Harmony, so that the effect of the reduction to 50 components can be separated.
Raw profiles and pooled TVN are recomputed here with evaluate.py for the paired comparisons, which use the
exact McNemar test over treatments and the exact sign-flip test and bootstrap over compounds (seed 0 of Harmony).

  python harmony_baseline.py   ->  results/harmony_baseline.csv, results/harmony_baseline_pairs.csv
"""
from __future__ import annotations

from pathlib import Path

import harmonypy
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.decomposition import PCA

import evaluate as ev
from cluster_stats import signflip_p

R = Path("results")
N_PC, SEEDS = 50, (0, 1, 2, 3, 4)
CA = "celldino_ca_perchannel_pct_t256.npz"
RUNS = {p.stem: p for d in ("celldino", "dinov3", "openphenom", "step1")
        for p in sorted((R / "kaggle_step1" / d / "emb").glob("*_pct_t*.npz"))}
RUNS = {"frozen " + k: v for k, v in RUNS.items()}
for run in ("v2", "s1", "s2"):
    RUNS[f"re-imaging {run}"] = R / f"kaggle_step2/{run}/emb_phys" / CA
    RUNS[f"standard {run}"] = R / f"kaggle_step2/{run}/emb_std" / CA


def harmony(Z: np.ndarray, wells: pd.DataFrame, key: str, seed: int) -> np.ndarray:
    meta = pd.DataFrame({key: wells[key].astype(str).values})
    ho = harmonypy.run_harmony(Z, meta, [key], random_state=seed, verbose=False)
    C = np.asarray(ho.Z_corr)
    return C.T if C.shape[0] != len(Z) else C


def predict(wells, X):
    T, P = ev.treatment_profiles(wells, X)
    out = {}
    for rule, ba in (("NSC", False), ("NSCB", True)):
        _, Tp = ev.nn_accuracy(T, P, ba)
        out[rule] = pd.Series((Tp.moa == Tp.pred).to_numpy(),
                              index=pd.MultiIndex.from_frame(Tp[["compound", "concentration"]]))
    return out


def compare(A: pd.Series, B: pd.Series, rng) -> dict:
    B = B.reindex(A.index)
    comp = A.index.get_level_values(0).to_numpy()
    a_only, b_only = (A & ~B).to_numpy(), (~A & B).to_numpy()
    x, y = int(a_only.sum()), int(b_only.sum())
    d = pd.Series(a_only.astype(int) - b_only.astype(int)).groupby(comp).sum()
    groups = [np.flatnonzero(comp == c) for c in pd.unique(comp)]
    Av, Bv = A.to_numpy(), B.to_numpy()
    diffs = []
    for _ in range(10000):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        diffs.append(100 * (Av[idx].mean() - Bv[idx].mean()))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(n=len(A), acc_A=round(100 * A.mean(), 1), acc_B=round(100 * B.mean(), 1),
                diff=round(100 * (A.mean() - B.mean()), 1), ci_low=round(lo, 1), ci_high=round(hi, 1),
                A_only=x, B_only=y, p_mcnemar=round(binomtest(x, x + y, 0.5).pvalue if x + y else 1.0, 4),
                compounds_for_A=int((d > 0).sum()), compounds_for_B=int((d < 0).sum()),
                p_signflip_compound=round(signflip_p(d.to_numpy()), 4))


def main():
    rng = np.random.default_rng(0)
    acc, pairs = [], []
    for name, path in RUNS.items():
        meta, emb = ev.load(path)
        wells, X = ev.well_profiles(meta, emb)
        Z = PCA(n_components=N_PC, random_state=0).fit_transform(X)
        P = {"raw": predict(wells, X), "pooled TVN": predict(wells, ev.normalise(wells, X, "tvn_pooled")),
             "pca50": predict(wells, Z)}
        for key in ("plate", "batch"):
            for seed in SEEDS:
                P[f"harmony {key} s{seed}"] = predict(wells, harmony(Z, wells, key, seed))
        for method, pr in P.items():
            acc.append(dict(model=name, method=method, NSC=round(100 * pr["NSC"].mean(), 1),
                            NSCB=round(100 * pr["NSCB"].mean(), 1)))
        for key in ("plate", "batch"):
            for rule in ("NSC", "NSCB"):
                h = P[f"harmony {key} s0"][rule]
                for other in ("raw", "pca50", "pooled TVN"):
                    pairs.append(dict(model=name, rule=rule, A=f"harmony {key}", B=other, **compare(h, P[other][rule], rng)))
        hs = [a for a in acc if a["model"] == name]
        f = lambda m, r: [a[r] for a in hs if a["method"].startswith(m)]
        print(f"{name:45s} NSC raw {f('raw','NSC')[0]:5.1f} pca50 {f('pca50','NSC')[0]:5.1f} "
              f"harmony plate {min(f('harmony plate','NSC')):5.1f}-{max(f('harmony plate','NSC')):5.1f} "
              f"batch {min(f('harmony batch','NSC')):5.1f}-{max(f('harmony batch','NSC')):5.1f} tvn {f('pooled TVN','NSC')[0]:5.1f} | "
              f"NSCB raw {f('raw','NSCB')[0]:5.1f} plate {min(f('harmony plate','NSCB')):5.1f}-{max(f('harmony plate','NSCB')):5.1f} "
              f"batch {min(f('harmony batch','NSCB')):5.1f}-{max(f('harmony batch','NSCB')):5.1f} tvn {f('pooled TVN','NSCB')[0]:5.1f}", flush=True)
    pd.DataFrame(acc).to_csv(R / "harmony_baseline.csv", index=False)
    pd.DataFrame(pairs).to_csv(R / "harmony_baseline_pairs.csv", index=False)
    print("written results/harmony_baseline.csv and results/harmony_baseline_pairs.csv")


if __name__ == "__main__":
    main()
