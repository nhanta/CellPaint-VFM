"""Example BBBC021 images for the preprint (fig_samples.pdf, fig_samples_vi.pdf).

(a, b) raw DNA channel of a DMSO field on the dimmest and the brightest plate (DMSO level k of
DAPI from calib.csv), shown with the same grey range, so the batch effect is visible.
(c, d, e) one field after percentile scaling, per-plate scaling and its square root, as RGB
composites (actin red, tubulin green, DNA blue), using the same functions as the experiments.

Downloads 6 TIFFs (2 fields x 3 channels) by HTTP range requests into data/bbbc021_samples/.
Run: python -I make_sample_figure.py [--vi]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cpvfm.data import CHANNELS, load_metadata, read_raw, scale_pct, scale_plate
from cpvfm.remote import BBBC021_BASE, fetch_plate_files

VI = "--vi" in sys.argv
DATA = ROOT / "data" / "bbbc021_samples"
CAL = ROOT / "results" / "kaggle_step1" / "celldino_plate" / "calib"
OUT = ROOT / "paper" / "figs"
DIM, BRIGHT = "Week9_39301", "Week7_34661"
CROP = 480  # centre crop in pixels

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42})

T = {
    "a": ("(a) Week 9 plate, raw DNA", "(a) Đĩa tuần 9, DNA thô"),
    "b": ("(b) Week 7 plate, raw DNA", "(b) Đĩa tuần 7, DNA thô"),
    "c": ("(c) percentile", "(c) phân vị"),
    "d": ("(d) per-plate $(I-\\hat b)/k$", "(d) theo đĩa $(I-\\hat b)/k$"),
    "e": ("(e) per-plate, square root", "(e) theo đĩa, căn bậc hai"),
}
L = lambda k: T[k][1 if VI else 0]


def fetch():
    DATA.mkdir(parents=True, exist_ok=True)
    for f in ("BBBC021_v1_image.csv", "BBBC021_v1_moa.csv"):
        if not (DATA / f).exists():
            r = requests.get(f"{BBBC021_BASE}/{f}", timeout=120)
            r.raise_for_status()
            (DATA / f).write_bytes(r.content)
    meta = load_metadata(DATA)
    rows = {}
    for plate in (DIM, BRIGHT):
        d = meta[(meta.plate == plate) & meta.is_control].sort_values(["well", "path_DAPI"])
        row = d.iloc[0]
        fetch_plate_files(plate, [Path(row[f"path_{c}"]).name for c in CHANNELS], DATA / "images")
        rows[plate] = row
    return rows


def crop(x):
    h, w = x.shape[-2:]
    i, j = (h - CROP) // 2, (w - CROP) // 2
    return x[..., i:i + CROP, j:j + CROP]


def rgb(x3):  # x3: (3, H, W) in [0, 1], channels DAPI, Tubulin, Actin
    dna, tub, act = x3
    return np.clip(np.stack([act, tub, dna], -1), 0, 1)


def main():
    rows = fetch()
    cal = pd.read_csv(CAL / "calib.csv")
    ymax = json.loads((CAL / "calib.json").read_text())["ymax"]
    ymax = np.array([ymax[c] for c in CHANNELS], np.float32)

    def bk(plate):
        c = cal[cal.plate == plate].set_index("channel")
        return (np.array([c.loc[ch, "b"] for ch in CHANNELS], np.float32),
                np.array([c.loc[ch, "k"] for ch in CHANNELS], np.float32))

    raw = {p: read_raw(r) for p, r in rows.items()}
    for p, r in rows.items():
        print(p, r["well"], Path(r["path_DAPI"]).name, "DNA mean", raw[p][0].mean().round(1))
    lo = min(bk(DIM)[0][0], bk(BRIGHT)[0][0])
    hi = np.percentile(raw[BRIGHT][0], 99.5)
    b, k = bk(DIM)
    x = raw[DIM]
    panels = [
        ("a", np.clip((crop(raw[DIM][0]) - lo) / (hi - lo), 0, 1), "gray"),
        ("b", np.clip((crop(raw[BRIGHT][0]) - lo) / (hi - lo), 0, 1), "gray"),
        ("c", rgb(crop(scale_pct(x))), None),
        ("d", rgb(crop(scale_plate(x, b, k, ymax))), None),
        ("e", rgb(crop(scale_plate(x, b, k, ymax, sqrt=True))), None),
    ]
    fig, axs = plt.subplots(1, 5, figsize=(7.0, 1.62))
    for ax, (key, img, cmap) in zip(axs, panels):
        ax.imshow(img, cmap=cmap, vmin=0, vmax=1, interpolation="lanczos")
        ax.set_title(L(key), fontsize=7.5, pad=2.5)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.4)
    fig.subplots_adjust(left=0.003, right=0.997, bottom=0.01, top=0.88, wspace=0.04)
    name = "fig_samples" + ("_vi" if VI else "") + ".pdf"
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight", pad_inches=0.01)
    print("wrote", OUT / name)


if __name__ == "__main__":
    main()
