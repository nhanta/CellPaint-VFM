"""Recompute the plate and batch probes of Tables 2 and 4 for every Cell-DINO CA embedding in one
environment, with the PCA solver fixed, so that frozen and fine-tuned models are measured the same way.

Same classifier as batch_leak.py and leak_probe.py: logistic regression (C=0.1) on 50 principal
components of the standardised DMSO-field embeddings; plate predicted for held-out wells and batch
for held-out plates, GroupKFold(5). Run from the project root: python leak_all_local.py
"""
import numpy as np, pandas as pd, sklearn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pathlib import Path
F = "celldino_ca_perchannel_pct_t256.npz"
import sys as _sys
if not Path("results/kaggle_step1/celldino/emb/celldino_ca_perchannel_pct_t256.npz").exists():
    _sys.exit("The field embeddings (results/*/emb/*.npz) are not in the repository. "
              "Recreate them with extract.py (README, section Reproducing) and run from the project root.")
CFGS = [("frozen", "kaggle_step1/celldino/emb/")]
CFGS += [(f"step2 {r} re-imaging", f"kaggle_step2/{r}/emb_phys/") for r in ("v2", "s1", "s2")]
CFGS += [(f"step2 {r} standard", f"kaggle_step2/{r}/emb_std/") for r in ("v2", "s1", "s2")]
CFGS += [("step3 E0 re-imaging (original 8x96)", "kaggle_step3/a/emb_E0_phys/"),
         ("step3 E1 re-imaging (double 8x192)", "kaggle_step3/a/emb_E1_phys/"),
         ("step3 E2 re-imaging (triple 8x288)", "kaggle_step3/a/emb_E2_phys/"),
         ("step3 E3 re-imaging (23 plates)", "kaggle_step3/b/emb_E3_phys/"),
         ("step3 E3 standard (23 plates)", "kaggle_step3/b/emb_E3_std/"),
         ("step3 E0 standard (original 8x96)", "kaggle_step3/c/emb_E0_std/")]
print("sklearn", sklearn.__version__)
rows = []
for name, d in CFGS:
    z = np.load("results/" + d + F); m = pd.read_csv("results/" + d + F.replace(".npz", "_meta.csv"))
    k = m.is_control.values.astype(bool); X, mm = z["emb"][k], m[k]
    res = {"config": name}
    for solver in ("full", "randomized"):
        clf = make_pipeline(StandardScaler(), PCA(50, svd_solver=solver, random_state=0),
                            LogisticRegression(max_iter=3000, C=0.1))
        res[f"plate_{solver}"] = 100 * cross_val_score(clf, X, mm.plate, groups=mm.plate + mm.well, cv=GroupKFold(5)).mean()
        res[f"batch_{solver}"] = 100 * cross_val_score(clf, X, mm.batch, groups=mm.plate, cv=GroupKFold(5)).mean()
    rows.append(res); print({a: (round(b, 1) if isinstance(b, float) else b) for a, b in res.items()}, flush=True)
pd.DataFrame(rows).to_csv("results/leak_all_local.csv", index=False)
