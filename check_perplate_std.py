"""Why does per-plate standardisation lower NSC accuracy? Test on the 18 frozen configurations.

1. For each component, compare the per-plate DMSO standard deviation s (6 wells) with the pooled
   within-plate DMSO standard deviation sigma (all 330 wells, after per-plate centring).
   Count how many components have s < sigma/2 (chi-square theory with 5 df gives about 6%).
2. Repeat per-plate standardisation with s floored at sigma/2 (dmso_z_floor). If small s is the
   cause, the floor should recover most of the lost NSC accuracy.
"""
from pathlib import Path
import numpy as np, pandas as pd
from evaluate import load, well_profiles, normalise, treatment_profiles, nn_accuracy

R = Path("results/kaggle_step1")
import sys as _sys
if not Path("results/kaggle_step1/celldino/emb/celldino_ca_perchannel_pct_t256.npz").exists():
    _sys.exit("The field embeddings (results/*/emb/*.npz) are not in the repository. "
              "Recreate them with extract.py (README, section Reproducing) and run from the project root.")
FILES = sorted(R.glob("*/emb/*_pct_t*.npz"))  # the 18 frozen configurations, percentile scaling

def zfloor(wells, X):
    Xc = normalise(wells, X, "center")
    ctrl = wells["is_control"].values
    sigma = Xc[ctrl].std(0)
    Xn = np.empty_like(X); frac = []
    for _, idx in wells.groupby("plate").indices.items():
        c = idx[ctrl[idx]]
        s = X[c].std(0)
        frac.append(np.mean(s < sigma / 2))
        Xn[idx] = (X[idx] - X[c].mean(0)) / (np.maximum(s, sigma / 2) + 1e-12)
    return Xn, float(np.mean(frac))

rows = []
for p in FILES:
    meta, emb = load(p)
    wells, Xw = well_profiles(meta, emb)
    n_ctrl = wells[wells.is_control.astype(bool)].groupby("plate").size()
    res = {"config": p.stem, "ctrl_wells_per_plate": f"{n_ctrl.min()}-{n_ctrl.max()}"}
    for norm in ("none", "dmso_z", "center_pooled"):
        T, P = treatment_profiles(wells, normalise(wells, Xw, norm))
        res[f"{norm}_NSC"] = nn_accuracy(T, P, False)[0]; res[f"{norm}_NSCB"] = nn_accuracy(T, P, True)[0]
    Xf, frac = zfloor(wells, Xw)
    T, P = treatment_profiles(wells, Xf)
    res["floor_NSC"] = nn_accuracy(T, P, False)[0]; res["floor_NSCB"] = nn_accuracy(T, P, True)[0]
    res["frac_s_below_half_sigma"] = frac
    rows.append(res); print(res, flush=True)
df = pd.DataFrame(rows)
df.to_csv("results/perplate_std_check.csv", index=False)
pd.set_option("display.width", 250)
print(df.round(3).to_string(index=False))
