"""Sanity check for evaluate.py on synthetic embeddings built on the real metadata.

emb = MoA centroid + strong per-plate offset + noise.
Expect: 'none' is hurt by the plate offset, 'dmso_z' removes it; pure-noise
embeddings give near-chance accuracy (~1/12).
Usage: python tests/test_evaluate_synthetic.py <dir with BBBC021 csvs>
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpvfm.data import load_metadata  # noqa: E402

root = Path(sys.argv[1])
meta = load_metadata(root)
rng = np.random.default_rng(0)
D = 64
moas = sorted(meta.moa.unique())
centroid = {m: (0 if m == "DMSO" else 1.0) * rng.normal(size=D) for m in moas}
plate_off = {p: 3.0 * rng.normal(size=D) for p in meta.plate.unique()}

signal = np.stack([centroid[m] + plate_off[p] + rng.normal(size=D)
                   for m, p in zip(meta.moa, meta.plate)]).astype(np.float32)
noise = rng.normal(size=(len(meta), D)).astype(np.float32)

with tempfile.TemporaryDirectory() as d:
    for name, emb in [("signal", signal), ("noise", noise)]:
        np.savez(Path(d) / f"{name}.npz", emb=emb, row=np.arange(len(meta)))
        meta.to_csv(Path(d) / f"{name}_meta.csv", index=False)
    here = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(here / "evaluate.py"), f"{d}/signal.npz",
                    f"{d}/noise.npz", "--out", f"{d}/eval"], check=True, cwd=here)
    s = pd.read_csv(f"{d}/eval/summary.csv").set_index(["embedding", "norm"])

assert s.loc[("signal", "dmso_z"), "NSC"] > 0.9, s
assert s.loc[("signal", "dmso_z"), "NSC"] > s.loc[("signal", "none"), "NSC"], s
assert s.loc[("noise", "dmso_z"), "NSC"] < 0.35, s
assert s.loc[("signal", "dmso_z"), "n_NSC"] == 103 and s.loc[("signal", "dmso_z"), "n_NSCB"] == 92, s
print("OK")
