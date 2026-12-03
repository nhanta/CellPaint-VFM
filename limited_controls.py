"""Accuracy when the DMSO wells available for normalisation are limited (new analysis).

Pooled TVN in the paper whitens the profiles with the covariance of all 330 DMSO wells of BBBC021,
from all ten batches, i.e. including the batches being evaluated. In practice a new batch may come
without enough control wells for this. This script compares the frozen channel-adaptive Cell-DINO
with the models fine-tuned with re-imaged tiles and with standard augmentations in two such cases:

  one_batch   the whitening is estimated on the DMSO wells of one batch (week) only and applied
              to all plates; each plate is still centred on its own DMSO mean. Repeated for each of
              the ten batches as the source.
  k_dmso      each plate is centred on k randomly chosen DMSO wells (k = 1, 2, 3) instead of six,
              without whitening (centre) and with the whitening estimated on the chosen wells
              (tvn); 20 random draws per k.

No MoA label is used to build any normalisation. Paired comparisons use the exact McNemar test over
treatments and the exact sign-flip test over compounds (cluster_stats.signflip_p).

  python limited_controls.py   ->  results/limited_controls.csv, results/limited_controls_pairs.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

import evaluate as ev
from cluster_stats import signflip_p

R = Path("results")
EMB = "celldino_ca_perchannel_pct_t256.npz"
RUNS = {
    "frozen": R / "kaggle_step1/celldino/emb",
    "reimaging_s0": R / "kaggle_step2/v2/emb_phys", "reimaging_s1": R / "kaggle_step2/s1/emb_phys",
    "reimaging_s2": R / "kaggle_step2/s2/emb_phys",
    "standard_s0": R / "kaggle_step2/v2/emb_std", "standard_s1": R / "kaggle_step2/s1/emb_std",
    "standard_s2": R / "kaggle_step2/s2/emb_std",
}


def whiten(Xc: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Same result for cosine similarity as evaluate.normalise(..., 'tvn_pooled') with covariance of C,
    computed from the thin SVD of C (rank <= number of wells), which is much faster in 6,144 dimensions.
    Whitening is Xc U diag((lam + eps)^-1/2) U^T up to a rotation, with eps = 1e-2 * mean eigenvalue;
    directions outside the span of C have lam = 0."""
    Cc = (C - C.mean(0)) / np.sqrt(len(C) - 1)
    _, s, Vt = np.linalg.svd(Cc, full_matrices=False)
    lam = s ** 2
    eps = 1e-2 * lam.sum() / C.shape[1]
    P = Xc @ Vt.T
    return Xc / np.sqrt(eps) + (P * (1 / np.sqrt(lam + eps) - 1 / np.sqrt(eps))) @ Vt


def main():
    D = {}
    for k, d in RUNS.items():
        meta, emb = ev.load(d / EMB)
        D[k] = ev.well_profiles(meta, emb)
    w = D["frozen"][0]
    for k in RUNS:
        assert (D[k][0][["plate", "well"]].values == w[["plate", "well"]].values).all()
    ctrl = w["is_control"].values.astype(bool)
    plates = list(w.groupby("plate").indices.values())
    batch = w["batch"].values

    def centre(X, use):
        Xc = np.empty_like(X)
        for idx in plates:
            Xc[idx] = X[idx] - X[idx[(ctrl & use)[idx]]].mean(0)
        return Xc

    def predict(X):
        T, P = ev.treatment_profiles(w, X)
        out = {}
        for rule, ba in (("NSC", False), ("NSCB", True)):
            _, Tp = ev.nn_accuracy(T, P, ba)
            out[rule] = Tp.set_index(["compound", "concentration"])
        return out

    scenarios = {}  # name -> function(X) -> normalised X
    allw = np.ones(len(w), bool)
    scenarios["pooled TVN (all 330 DMSO wells, as in the paper)"] = lambda X: (lambda Xc: whiten(Xc, Xc[ctrl]))(centre(X, allw))
    for b in sorted(set(batch), key=lambda s: int(s[4:])):
        scenarios[f"one_batch {b}"] = (lambda b: lambda X: (lambda Xc: whiten(Xc, Xc[ctrl & (batch == b)]))(centre(X, allw)))(b)
    rng = np.random.default_rng(0)
    for k in (1, 2, 3):
        for rep in range(20):
            use = np.zeros(len(w), bool)
            for idx in plates:
                c = idx[ctrl[idx]]
                use[rng.choice(c, k, replace=False)] = True
            scenarios[f"k_dmso centre k={k} draw{rep}"] = (lambda u: lambda X: centre(X, u))(use)
            if k > 1:
                scenarios[f"k_dmso tvn k={k} draw{rep}"] = (lambda u: lambda X: (lambda Xc: whiten(Xc, Xc[ctrl & u]))(centre(X, u)))(use)

    acc_rows, pair_rows = [], []
    totals = {}  # (family, A, B, rule) -> list of per-treatment (A correct, B correct) over scenarios
    for name, f in scenarios.items():
        preds = {r: predict(f(D[r][1].astype(np.float64))) for r in RUNS}
        for r in RUNS:
            acc_rows.append({"scenario": name, "run": r,
                             **{rule: round(100 * (p.pred == p.moa).mean(), 1) for rule, p in preds[r].items()}})
        for a in [r for r in RUNS if r.startswith("reimaging")]:
            for b in ("frozen", "standard_" + a.split("_")[1]):
                for rule in ("NSC", "NSCB"):
                    A = preds[a][rule].pred == preds[a][rule].moa
                    B = (preds[b][rule].pred == preds[b][rule].moa).reindex(A.index)
                    ao, bo = A & ~B, ~A & B
                    x, y = int(ao.sum()), int(bo.sum())
                    comp = A.index.get_level_values(0)
                    fam = "one_batch" if name.startswith("one_batch") else name.rsplit(" draw", 1)[0]
                    totals.setdefault((fam, a, b, rule), []).append((A.to_numpy(), B.to_numpy(), comp.to_numpy()))
                    d = (ao.astype(int) - bo.astype(int)).groupby(comp).sum()
                    pair_rows.append({"scenario": name, "A": a, "B": b, "rule": rule,
                                      "acc_A": round(100 * A.mean(), 1), "acc_B": round(100 * B.mean(), 1),
                                      "A_only": x, "B_only": y,
                                      "p_mcnemar": round(binomtest(x, x + y, 0.5).pvalue, 4) if x + y else 1.0,
                                      "compounds_for_A": int((d > 0).sum()), "compounds_for_B": int((d < 0).sum()),
                                      "p_signflip_compound": round(signflip_p(d.to_numpy()), 4)})
        print(name, {r: (acc_rows[-len(RUNS) + i]["NSC"], acc_rows[-len(RUNS) + i]["NSCB"])
                     for i, r in enumerate(RUNS)}, flush=True)
    pd.DataFrame(acc_rows).to_csv(R / "limited_controls.csv", index=False)
    # Each family of scenarios (the ten source batches; the 20 draws of one k) is summarised by the mean
    # accuracy over its scenarios. Compound-level test of that mean: per compound, sum over scenarios of
    # (treatments only A predicts correctly - treatments only B predicts correctly), exact sign-flip over
    # compounds; 95% interval of the mean difference by a bootstrap over compounds.
    rng = np.random.default_rng(1)
    fam_rows = []
    for (fam, a, b, rule), L in totals.items():
        if fam.startswith("pooled"):
            continue
        comp = L[0][2]
        A = np.stack([x[0] for x in L]).astype(float)
        B = np.stack([x[1] for x in L]).astype(float)
        d = pd.Series(((A > B).astype(int) - (B > A).astype(int)).sum(0)).groupby(comp).sum()
        diff_t = (A - B).mean(0)  # per treatment, mean over scenarios
        groups = [np.flatnonzero(comp == c) for c in pd.unique(comp)]
        boots = [100 * diff_t[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])].mean()
                 for _ in range(10000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        fam_rows.append({"family": fam, "n_scenarios": len(L), "A": a, "B": b, "rule": rule,
                         "mean_acc_A": round(100 * A.mean(), 1), "mean_acc_B": round(100 * B.mean(), 1),
                         "compounds_for_A": int((d > 0).sum()), "compounds_for_B": int((d < 0).sum()),
                         "p_signflip_compound": round(signflip_p(d.to_numpy()), 4),
                         "ci_low": round(lo, 1), "ci_high": round(hi, 1)})
    fam = pd.DataFrame(fam_rows)
    fam.to_csv(R / "limited_controls_families.csv", index=False)
    print(fam.to_string(index=False))
    pd.DataFrame(pair_rows).to_csv(R / "limited_controls_pairs.csv", index=False)


if __name__ == "__main__":
    main()
