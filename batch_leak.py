"""Plate and batch information in DMSO embeddings (Table 4): logistic regression on PCA-50.
Run from the project root: python batch_leak.py"""
import numpy as np, pandas as pd, sys
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
R="results/kaggle_step1/"
cfgs=[("step1","dinov2_b_perchannel"),("step1","dinov2_b_rgb"),("celldino","celldino_ca_perchannel"),("celldino","celldino_hpa_native"),("openphenom","openphenom_native")]
for d,c in cfgs:
    for inp in ["pct","plate","plate_sqrt"]:
        dd = d if inp=="pct" or d in ("step1","openphenom") else "celldino_plate"
        import os
        if not os.path.exists(f"{R}{dd}/emb/{c}_{inp}_t256.npz"): continue
        z=np.load(f"{R}{dd}/emb/{c}_{inp}_t256.npz"); m=pd.read_csv(f"{R}{dd}/emb/{c}_{inp}_t256_meta.csv")
        assert len(m)==len(z['emb'])
        k=m.is_control.values; X=z['emb'][k]; mm=m[k]
        clf=make_pipeline(StandardScaler(),PCA(50,random_state=0),LogisticRegression(max_iter=3000,C=0.1))
        a_plate=cross_val_score(clf,X,mm.plate,groups=mm.plate+mm.well,cv=GroupKFold(5)).mean()
        a_week=cross_val_score(clf,X,mm.batch,groups=mm.plate,cv=GroupKFold(5)).mean()
        print(f"{c:24s} {inp:10s} n={len(X)} plate-acc={a_plate:.3f} (chance {1/mm.plate.nunique():.3f})  week-acc(leave-plate-out)={a_week:.3f} (chance {1/mm.batch.nunique():.3f})",flush=True)
