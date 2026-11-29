"""Package the BBBC021 field embeddings for Zenodo (OpenPhenom excluded, see README).

Run from the project root:  python zenodo/build_zenodo.py
Writes zenodo/CellPaint-VFM_embeddings.zip and zenodo/MANIFEST.csv.
"""
import hashlib, json, zipfile
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "zenodo"
files = sorted(p for p in (ROOT / "results").rglob("*.npz") if "openphenom" not in p.name)

def licence(name: str) -> str:
    if name.startswith(("dinov2", "resnet50")):
        return "Apache-2.0"
    if name.startswith("dinov3"):
        return "DINOv3 License"
    if name.startswith("celldino"):
        return "FAIR Noncommercial Research License"
    raise ValueError(name)

def model_state(rel: str) -> str:
    if "kaggle_step2" in rel:
        run = rel.split("/")[2]
        return f"fine-tuned, {'re-imaging' if 'emb_phys' in rel else 'standard augmentations'}, run {run}"
    if "kaggle_step3" in rel:
        tag = rel.split("/")[3].replace("emb_", "")
        sets = {"E0": "original set 8x96", "E1": "double set 8x192", "E2": "triple set 8x288", "E3": "23-plate set"}
        e, v = tag.split("_")
        return f"fine-tuned, {'re-imaging' if v == 'phys' else 'standard augmentations'}, {sets[e]}"
    return "frozen"

rows = []
zpath = OUT / "CellPaint-VFM_embeddings.zip"
with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
    for p in files:
        rel = p.relative_to(ROOT).as_posix()
        meta = p.with_name(p.stem + "_meta.csv")
        z = np.load(p)
        cfg = json.loads(str(z["config"]))
        md5 = hashlib.md5(p.read_bytes()).hexdigest()
        zf.write(p, "embeddings/" + rel)
        zf.write(meta, "embeddings/" + meta.relative_to(ROOT).as_posix())
        rows.append({"file": "embeddings/" + rel, "model:mode:input": cfg.get("config"), "model_state": model_state(rel),
                     "n_fields": z["emb"].shape[0], "dim": z["emb"].shape[1], "tile": cfg.get("tile"),
                     "licence_of_model": licence(p.name), "md5": md5})
    man = pd.DataFrame(rows)
    man.to_csv(OUT / "MANIFEST.csv", index=False)
    zf.write(OUT / "MANIFEST.csv", "MANIFEST.csv")
    zf.write(OUT / "README.md", "README.md")
    for lic in sorted((OUT / "LICENSES").iterdir()):
        zf.write(lic, "LICENSES/" + lic.name)
print(len(rows), "embedding files,", round(zpath.stat().st_size / 1e9, 2), "GB ->", zpath)
print(man.groupby("licence_of_model").size().to_string())
