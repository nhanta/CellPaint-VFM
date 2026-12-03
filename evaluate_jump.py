"""Second test set: CPJUMP1 compound plates not used for fine-tuning (embeddings from extract_jump.py).

Plates are analysed in three groups of the same cell type and time point (A549 48 h, U2OS 24 h,
U2OS 48 h). Field embeddings are averaged within each well. All plates share one plate map, with one
well per compound (a few compounds have two) and 64 DMSO wells per plate.

Tasks, each within one group
  replicate  for each treated well, the nearest treated well on another plate of the group must be
             the same compound (tests whether a well is recognised across plates)
  moa        compound profile = mean of its wells over the plates of the group; for each compound with
             a single Repurposing Hub MoA that at least one other compound shares, the nearest other
             compound must have the same MoA (as NSC on BBBC021)
  target     as moa with the gene target of the CPJUMP1 annotation; every target has two compounds
Normalisations: none; tvn_pooled (each plate centred on its DMSO wells, whitening with the covariance
of the DMSO wells of all plates of the group); centre_k1, centre_k2, centre_k3 (each plate centred on
k random DMSO wells, 20 draws, without whitening).
Comparisons of two models use the exact McNemar test over queries and the exact sign-flip test over
compounds (for replicate, the queries of a compound are its wells on the different plates).

Annotations in data/jump_meta: JUMP-Target-1_compound_metadata_targets.tsv from the CPJUMP1 repository
(github.com/jump-cellpainting/2024_Chandrasekaran_NatureMethods, metadata/external_metadata) and
repurposing_drugs_20200324.txt of the Drug Repurposing Hub (data.clue.io/repurposing/downloads).
With several draws the McNemar p value counts each draw as a query and is only indicative; the
compound-level test sums the differences of each compound over the draws.

  python evaluate_jump.py results/kaggle_step5/jump_emb  ->  results/jump_test_*.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from cluster_stats import signflip_p
from limited_controls import whiten

GROUPS = {"A549 48 h": ["BR00117015", "BR00117016", "BR00117017", "BR00117019"],
          "U2OS 24 h": ["BR00117024", "BR00117025", "BR00117026"],
          "U2OS 48 h": ["BR00117012", "BR00117013"]}
META = Path("data/jump_meta")
N_DRAWS = int(__import__("os").environ.get("N_DRAWS", 20))


def annotations() -> pd.DataFrame:
    t = pd.read_csv(META / "JUMP-Target-1_compound_metadata_targets.tsv", sep="\t")
    rh = pd.read_csv(META / "repurposing_drugs_20200324.txt", sep="\t", comment="!")
    t = t.merge(rh[["pert_iname", "moa"]], on="pert_iname", how="left")
    t.loc[t.moa.fillna("").str.contains(r"\|"), "moa"] = np.nan  # several MoAs: not used
    t.loc[t.pert_type != "trt", ["moa", "target"]] = np.nan
    return t[["broad_sample", "pert_iname", "moa", "target"]]


def wells(emb_dir: Path, model: str, plates: list[str]):
    recs, X = [], []
    for p in plates:
        z = np.load(emb_dir / model / f"{p}.npz")["emb"]
        m = pd.read_csv(emb_dir / model / f"{p}_meta.csv")
        for (pl, w), idx in m.groupby(["plate", "well"]).indices.items():
            r = m.iloc[idx[0]]
            recs.append({"plate": pl, "well": w, "broad_sample": r.broad_sample, "is_dmso": bool(r.is_dmso)})
            X.append(z[idx].mean(0))
    return pd.DataFrame(recs), np.stack(X).astype(np.float64)


def normalise(W: pd.DataFrame, X: np.ndarray, how: str, use: np.ndarray | None = None) -> np.ndarray:
    if how == "none":
        return X
    ctrl = W.is_dmso.values & (use if use is not None else True)
    Xc = np.empty_like(X)
    for _, idx in W.groupby("plate").indices.items():
        Xc[idx] = X[idx] - X[idx[ctrl[idx]]].mean(0)
    return whiten(Xc, Xc[ctrl]) if how == "tvn_pooled" else Xc


def unit(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def replicate_task(W, X):
    """One row per treated well: correct if its nearest treated well on another plate is the same compound."""
    q = np.flatnonzero(~W.is_dmso.values & W.broad_sample.notna().values)
    S = unit(X[q]) @ unit(X[q]).T
    plate, comp = W.plate.to_numpy(str)[q], W.broad_sample.to_numpy(str)[q]
    S[plate[:, None] == plate[None, :]] = -np.inf
    nn = S.argmax(1)
    return pd.DataFrame({"query": [f"{plate[i]}:{w}" for i, w in enumerate(W.well.to_numpy(str)[q])],
                         "compound": comp, "correct": comp[nn] == comp})


def label_task(W, X, ann, label):
    """One row per compound: correct if its nearest other compound shares the label."""
    T = W[~W.is_dmso.values].assign(i=np.flatnonzero(~W.is_dmso.values)).merge(ann, on="broad_sample")
    T = T.dropna(subset=[label])
    keep = T.groupby(label).broad_sample.transform("nunique") >= 2
    T = T[keep]
    comps = sorted(T.broad_sample.unique())
    P = np.stack([X[T.i[T.broad_sample == c].values].mean(0) for c in comps])
    lab = T.groupby("broad_sample")[label].first().reindex(comps).to_numpy(str)
    S = unit(P) @ unit(P).T
    np.fill_diagonal(S, -np.inf)
    nn = S.argmax(1)
    return pd.DataFrame({"query": comps, "compound": comps, "correct": lab[nn] == lab})


def compare(a: pd.DataFrame, b: pd.DataFrame):
    m = a.merge(b, on=["query", "compound"], suffixes=("_a", "_b"))
    ao, bo = m.correct_a & ~m.correct_b, ~m.correct_a & m.correct_b
    x, y = int(ao.sum()), int(bo.sum())
    d = (ao.astype(int) - bo.astype(int)).groupby(m.compound).sum()
    return {"A_only": x, "B_only": y, "p_mcnemar": round(binomtest(x, x + y, 0.5).pvalue, 4) if x + y else 1.0,
            "compounds_for_A": int((d > 0).sum()), "compounds_for_B": int((d < 0).sum()),
            "p_signflip_compound": round(signflip_p(d.to_numpy()), 4)}


def main():
    emb_dir = Path(sys.argv[1])
    models = sorted(p.name for p in emb_dir.iterdir() if p.is_dir())
    ann = annotations()
    rng = np.random.default_rng(0)
    acc_rows, pair_rows = [], []
    for group, plates in GROUPS.items():
        plates = [p for p in plates if all((emb_dir / m / f"{p}.npz").exists() for m in models)]
        if len(plates) < 2:
            print(group, "skipped: fewer than two plates", flush=True)
            continue
        data = {m: wells(emb_dir, m, plates) for m in models}
        W = data[models[0]][0]
        for m in models:
            assert (data[m][0][["plate", "well"]].values == W[["plate", "well"]].values).all()
        draws = {}
        for k in (1, 2, 3):
            for r in range(N_DRAWS):
                use = np.zeros(len(W), bool)
                for _, idx in W.groupby("plate").indices.items():
                    c = idx[W.is_dmso.values[idx]]
                    use[rng.choice(c, k, replace=False)] = True
                draws.setdefault(f"centre_k{k}", []).append(use)
        settings = {"none": [None], "tvn_pooled": [None], **draws}
        for norm, uses in settings.items():
            how = "none" if norm == "none" else ("tvn_pooled" if norm == "tvn_pooled" else "centre")
            res = {m: {"replicate": [], "moa": [], "target": []} for m in models}
            for use in uses:
                for m in models:
                    Xn = normalise(W, data[m][1], how, use)
                    res[m]["replicate"].append(replicate_task(W, Xn))
                    res[m]["moa"].append(label_task(W, Xn, ann, "moa"))
                    res[m]["target"].append(label_task(W, Xn, ann, "target"))
            for task in ("replicate", "moa", "target"):
                # several draws: stack them, each draw a separate query of the same compound
                tab = {m: pd.concat([d.assign(query=d["query"] + f"#{j}") for j, d in enumerate(res[m][task])])
                       for m in models}
                for m in models:
                    acc_rows.append({"group": group, "plates": len(plates), "norm": norm, "task": task, "model": m,
                                     "n_queries": len(res[m][task][0]), "accuracy": round(100 * tab[m].correct.mean(), 1)})
                for a in [m for m in models if m != "frozen"]:
                    for b in [m for m in models if m != a and (m == "frozen" or a < m)]:
                        pair_rows.append({"group": group, "norm": norm, "task": task, "A": a, "B": b,
                                          "acc_A": round(100 * tab[a].correct.mean(), 1),
                                          "acc_B": round(100 * tab[b].correct.mean(), 1), **compare(tab[a], tab[b])})
            print(group, norm, [(r["task"], r["model"], r["accuracy"]) for r in acc_rows if r["group"] == group and r["norm"] == norm],
                  flush=True)
    pd.DataFrame(acc_rows).to_csv("results/jump_test_accuracy.csv", index=False)
    pd.DataFrame(pair_rows).to_csv("results/jump_test_pairs.csv", index=False)
    print(pd.DataFrame(pair_rows).to_string(index=False))


if __name__ == "__main__":
    main()
