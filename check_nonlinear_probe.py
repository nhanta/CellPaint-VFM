"""Does a non-linear classifier find more plate information than the linear one of Table 4?

Same data and cross-validation as batch_leak.py (1,320 DMSO fields, plate predicted for held-out
wells, GroupKFold(5)). Compared classifiers, all after scaling each dimension:
  linear50   logistic regression (C=0.1) on 50 principal components   (the classifier of Table 4)
  linear200  logistic regression (C=0.1) on 200 principal components
  rbf50      support vector machine with RBF kernel (C=10) on 50 principal components
  mlp50      two-layer perceptron (256 hidden units) on 50 principal components
Run from the project root: python check_nonlinear_probe.py
"""
import os
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from pathlib import Path
R = "results/"
import sys as _sys
if not Path("results/kaggle_step1/celldino/emb/celldino_ca_perchannel_pct_t256.npz").exists():
    _sys.exit("The field embeddings (results/*/emb/*.npz) are not in the repository. "
              "Recreate them with extract.py (README, section Reproducing) and run from the project root.")
CFGS = [("frozen DINOv2 B/14 per channel", "kaggle_step1/step1/emb/dinov2_b_perchannel_pct_t256"),
        ("frozen DINOv2 B/14 colour", "kaggle_step1/step1/emb/dinov2_b_rgb_pct_t256"),
        ("frozen Cell-DINO CA", "kaggle_step1/celldino/emb/celldino_ca_perchannel_pct_t256"),
        ("frozen Cell-DINO HPA", "kaggle_step1/celldino/emb/celldino_hpa_native_pct_t256"),
        ("frozen OpenPhenom", "kaggle_step1/openphenom/emb/openphenom_native_pct_t256")]
for run in ("v2", "s1", "s2"):
    CFGS += [(f"fine-tuned re-imaging {run}", f"kaggle_step2/{run}/emb_phys/celldino_ca_perchannel_pct_t256"),
             (f"fine-tuned standard {run}", f"kaggle_step2/{run}/emb_std/celldino_ca_perchannel_pct_t256")]

CLFS = {
    "linear50": lambda: make_pipeline(StandardScaler(), PCA(50, random_state=0), LogisticRegression(max_iter=3000, C=0.1)),
    "linear200": lambda: make_pipeline(StandardScaler(), PCA(200, random_state=0), LogisticRegression(max_iter=3000, C=0.1)),
    "rbf50": lambda: make_pipeline(StandardScaler(), PCA(50, random_state=0), StandardScaler(), SVC(C=10, gamma="scale")),
    "mlp50": lambda: make_pipeline(StandardScaler(), PCA(50, random_state=0), StandardScaler(),
                                   MLPClassifier((256,), alpha=1e-2, max_iter=2000, early_stopping=True, random_state=0)),
}
rows = []
for name, stem in CFGS:
    p = R + stem + ".npz"
    if not os.path.exists(p):
        continue
    z = np.load(p); m = pd.read_csv(R + stem + "_meta.csv")
    if "row" in z.files:
        m = m.iloc[z["row"]].reset_index(drop=True)
    k = m.is_control.values.astype(bool); X = z["emb"][k]; mm = m[k]
    res = {"config": name, "n": len(X)}
    for c, f in CLFS.items():
        res[c] = 100 * cross_val_score(f(), X, mm.plate, groups=mm.plate + mm.well, cv=GroupKFold(5)).mean()
    rows.append(res); print({k_: (round(v, 1) if isinstance(v, float) else v) for k_, v in res.items()}, flush=True)
df = pd.DataFrame(rows)
df.to_csv(R + "nonlinear_probe_check.csv", index=False)
print(df.round(1).to_string(index=False))
