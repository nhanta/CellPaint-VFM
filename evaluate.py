"""MoA retrieval on BBBC021: NSC and NSCB 1-NN accuracy (cosine).

field embeddings -> well mean -> per-plate normalisation against DMSO wells
-> treatment (compound, concentration) mean -> 1-NN over treatments.

  NSC   neighbour must be a different compound                 (103 treatments)
  NSCB  different compound AND no shared batch (Week); the two
        single-batch MoAs are removed                           (92 treatments)

Normalisations
  none     raw embeddings
  dmso_z   per-plate z-score w.r.t. DMSO wells
  tvn      dmso_z + whitening on DMSO wells (typical variation normalisation)
  center         subtract the plate's DMSO mean only
  center_pooled  center, then divide by the DMSO standard deviation pooled over all plates
  tvn_pooled     center, then whiten with the covariance of DMSO wells pooled over all plates
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cpvfm.data import NSCB_EXCLUDED_MOA

NORMS = ("none", "dmso_z", "tvn", "center", "center_pooled", "tvn_pooled")


def load(npz_path: Path):
    z = np.load(npz_path)
    meta = pd.read_csv(str(npz_path)[:-4] + "_meta.csv")
    meta = meta.iloc[z["row"]].reset_index(drop=True)
    return meta, z["emb"]


def well_profiles(meta: pd.DataFrame, emb: np.ndarray):
    cols = ["plate", "well", "batch", "compound", "concentration", "moa", "is_control"]
    recs, X = [], []
    for _, idx in meta.groupby(["plate", "well"]).indices.items():  # rows and X built together
        recs.append(meta.iloc[idx[0]][cols])
        X.append(emb[idx].mean(0))
    return pd.DataFrame(recs).reset_index(drop=True), np.stack(X)


def _center_per_plate(wells: pd.DataFrame, X: np.ndarray) -> np.ndarray:
    """Subtract the mean of the plate's DMSO wells (a mean is stable with 6 wells)."""
    Xc = np.empty_like(X)
    for _, idx in wells.groupby("plate").indices.items():
        ctrl = idx[wells["is_control"].values[idx]]
        ref = X[ctrl] if len(ctrl) >= 2 else X[idx]
        Xc[idx] = X[idx] - ref.mean(0)
    return Xc


def normalise(wells: pd.DataFrame, X: np.ndarray, how: str) -> np.ndarray:
    """BBBC021 has 6 DMSO wells per plate, too few to estimate a per-plate scale for each of
    thousands of features (dmso_z and tvn divide by such estimates and amplify near-constant
    features). The *_pooled variants estimate only the per-plate mean and take the scale or
    covariance from the DMSO wells of all plates together (330 wells)."""
    if how == "none":
        return X
    if how in ("center", "center_pooled", "tvn_pooled"):
        Xc = _center_per_plate(wells, X)
        if how == "center":
            return Xc
        C = Xc[wells["is_control"].values]
        if how == "center_pooled":
            return Xc / (C.std(0) + 1e-6 * np.abs(C).mean() + 1e-12)
        lam, U = np.linalg.eigh(np.cov(C, rowvar=False))
        lam = np.clip(lam, 0, None)
        eps = 1e-2 * lam.mean()
        return Xc @ U / np.sqrt(lam + eps)
    Xn = np.empty_like(X)
    for plate, idx in wells.groupby("plate").indices.items():
        ctrl = idx[wells["is_control"].values[idx]]
        ref = X[ctrl] if len(ctrl) >= 2 else X[idx]
        Xn[idx] = (X[idx] - ref.mean(0)) / (ref.std(0) + 1e-6)
    if how == "tvn":
        C = Xn[wells["is_control"].values]
        mu = C.mean(0)
        lam, U = np.linalg.eigh(np.cov(C - mu, rowvar=False))
        lam = np.clip(lam, 0, None)
        eps = 1e-2 * lam.mean()
        Xn = (Xn - mu) @ U / np.sqrt(lam + eps)
    return Xn


def treatment_profiles(wells: pd.DataFrame, X: np.ndarray):
    trt = wells[~wells["is_control"].astype(bool)]
    recs, P = [], []
    for (comp, conc), idx in trt.groupby(["compound", "concentration"]).indices.items():
        rows = trt.iloc[idx]
        recs.append({"compound": comp, "concentration": conc, "moa": rows["moa"].iloc[0],
                     "batches": frozenset(rows["batch"])})
        P.append(X[rows.index].mean(0))
    return pd.DataFrame(recs), np.stack(P)


def nn_accuracy(T: pd.DataFrame, P: np.ndarray, batch_aware: bool):
    keep = ~T["moa"].isin(NSCB_EXCLUDED_MOA) if batch_aware else np.ones(len(T), bool)
    T, P = T[keep].reset_index(drop=True), P[keep]
    Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
    S = Pn @ Pn.T
    comp = T["compound"].values
    preds = []
    for i in range(len(T)):
        ok = comp != comp[i]
        if batch_aware:
            ok &= np.array([not (b & T["batches"][i]) for b in T["batches"]])
        s = np.where(ok, S[i], -np.inf)
        preds.append(T["moa"][int(np.argmax(s))])
    T = T.assign(pred=preds)
    return float((T["pred"] == T["moa"]).mean()), T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("emb", nargs="+", type=Path, help="npz files from extract.py")
    ap.add_argument("--norms", nargs="+", choices=NORMS, default=list(NORMS))
    ap.add_argument("--out", default="results/eval")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in args.emb:
        meta, emb = load(path)
        wells, Xw = well_profiles(meta, emb)
        for norm in args.norms:
            T, P = treatment_profiles(wells, normalise(wells, Xw, norm))
            nsc, Tn = nn_accuracy(T, P, batch_aware=False)
            nscb, Tb = nn_accuracy(T, P, batch_aware=True)
            tag = f"{path.stem}__{norm}"
            Tn.drop(columns="batches").to_csv(out / f"{tag}_nsc_pred.csv", index=False)
            Tb.drop(columns="batches").to_csv(out / f"{tag}_nscb_pred.csv", index=False)
            rows.append({"embedding": path.stem, "norm": norm, "dim": P.shape[1],
                         "NSC": round(nsc, 4), "n_NSC": len(Tn),
                         "NSCB": round(nscb, 4), "n_NSCB": len(Tb)})
            print(json.dumps(rows[-1]), flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False)
    try:
        print("\n" + df.to_markdown(index=False))
    except ImportError:  # tabulate not installed
        print("\n" + df.to_string(index=False))


if __name__ == "__main__":
    main()
