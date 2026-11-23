"""Plate and batch information in the DMSO embeddings of one extract.py output (as batch_leak.py).

  python leak_probe.py <emb.npz> [<emb.npz> ...]
Logistic regression on 50 principal components of the standardised embeddings of the DMSO fields;
plate predicted with 5-fold cross-validation grouped by well, batch with folds grouped by plate.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

for f in sys.argv[1:]:
    z = np.load(f)
    m = pd.read_csv(f.replace(".npz", "_meta.csv"))
    k = m.is_control.values
    X, mm = z["emb"][k], m[k]
    clf = make_pipeline(StandardScaler(), PCA(50, random_state=0), LogisticRegression(max_iter=3000, C=0.1))
    a_plate = cross_val_score(clf, X, mm.plate, groups=mm.plate + mm.well, cv=GroupKFold(5)).mean()
    a_batch = cross_val_score(clf, X, mm.batch, groups=mm.plate, cv=GroupKFold(5)).mean()
    print(f"{f}: n={len(X)} plate-acc={a_plate:.3f} batch-acc={a_batch:.3f}", flush=True)
