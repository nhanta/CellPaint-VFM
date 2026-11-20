"""BBBC021 metadata + image loading.

Layout on disk (after get_bbbc021.sh):
    <root>/BBBC021_v1_image.csv, BBBC021_v1_moa.csv
    <root>/images/<plate>/<file>.tif      e.g. images/Week10_40111/...w1....tif
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CHANNELS = ("DAPI", "Tubulin", "Actin")  # w1, w2, w4

# MoAs that only occur in one batch: excluded from NSCB (Ljosa 2013 / Ando 2017 convention)
NSCB_EXCLUDED_MOA = ("Kinase inhibitors", "Cholesterol-lowering")


def load_metadata(root: str | Path, moa_only: bool = True) -> pd.DataFrame:
    """One row per field of view, with MoA label, batch (Week) and 3 channel paths."""
    root = Path(root)
    img = pd.read_csv(root / "BBBC021_v1_image.csv")
    moa = pd.read_csv(root / "BBBC021_v1_moa.csv")

    img = img.rename(columns={
        "Image_Metadata_Compound": "compound",
        "Image_Metadata_Concentration": "concentration",
        "Image_Metadata_Plate_DAPI": "plate",
        "Image_Metadata_Well_DAPI": "well",
        "Replicate": "replicate",
    })
    img["conc_key"] = img["concentration"].round(6)
    moa["conc_key"] = moa["concentration"].round(6)
    df = img.merge(moa[["compound", "conc_key", "moa"]], on=["compound", "conc_key"], how="left")
    df["batch"] = df["plate"].str.split("_").str[0]  # "Week4_27481" -> "Week4"
    df["is_control"] = df["compound"].eq("DMSO")

    for ch in CHANNELS:
        plate_dir = df[f"Image_PathName_{ch}"].str.split("/").str[-1]
        df[f"path_{ch}"] = [str(root / "images" / p / f) for p, f in
                            zip(plate_dir, df[f"Image_FileName_{ch}"])]

    if moa_only:
        # keep MoA-annotated treatments, plus DMSO only on plates that carry them
        treated = df["moa"].notna() & ~df["is_control"]
        plates = set(df.loc[treated, "plate"])
        df = df[treated | (df["is_control"] & df["plate"].isin(plates))]
        df.loc[df["is_control"], "moa"] = "DMSO"

    keep = ["plate", "well", "replicate", "batch", "compound", "concentration", "moa",
            "is_control"] + [f"path_{c}" for c in CHANNELS]
    return df[keep].reset_index(drop=True)


def drop_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Keep fields whose three TIFFs exist on disk, and report how many were dropped."""
    ok = np.ones(len(df), bool)
    for c in CHANNELS:
        ok &= np.array([Path(p).exists() for p in df[f"path_{c}"]])
    if not ok.all():
        print(f"WARNING: {int((~ok).sum())} of {len(df)} fields have missing files and are skipped")
    return df[ok].reset_index(drop=True)


INPUTS = ("pct", "plate", "plate_sqrt")
# pct         per-image, per-channel percentile scaling (scale invariant: Theorem 5 applies)
# plate       per-plate background b and DMSO level k (calibrate.py), then one fixed map per
#             channel shared by all plates: keeps absolute intensity within and across plates
# plate_sqrt  as plate, followed by a square root (variance stabilisation without a gain estimate)


def read_raw(row: pd.Series) -> np.ndarray:
    """(3, H, W) float32 raw grey levels."""
    import tifffile

    return np.stack([tifffile.imread(row[f"path_{ch}"]).astype(np.float32) for ch in CHANNELS], 0)


def scale_pct(raw: np.ndarray, p_low: float = 1.0, p_high: float = 99.9) -> np.ndarray:
    out = np.empty_like(raw)
    for c in range(raw.shape[0]):
        lo, hi = np.percentile(raw[c], [p_low, p_high])
        out[c] = np.clip((raw[c] - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return out


def scale_plate(raw: np.ndarray, b: np.ndarray, k: np.ndarray, ymax: np.ndarray,
                sqrt: bool = False) -> np.ndarray:
    """y = (raw - b) / k per channel (b, k from the plate's DMSO fields); then y / ymax with one
    ymax per channel for all plates (or sqrt(y) / sqrt(ymax)); clipped to [0, 1]."""
    y = np.maximum(raw - b[:, None, None], 0.0) / k[:, None, None]
    if sqrt:
        y, ymax = np.sqrt(y), np.sqrt(ymax)
    return np.clip(y / ymax[:, None, None], 0.0, 1.0).astype(np.float32)


def read_field(row: pd.Series, p_low: float = 1.0, p_high: float = 99.9) -> np.ndarray:
    """(3, H, W) float32 in [0, 1]; per-image, per-channel percentile scaling."""
    return scale_pct(read_raw(row), p_low, p_high)


def tile_field(x: np.ndarray, tile: int, min_dapi_frac: float = 0.01,
               dapi_thr: float = 0.2) -> np.ndarray:
    """Non-overlapping tiles (K, 3, tile, tile); drop tiles with almost no nuclei."""
    c, h, w = x.shape
    tiles = [x[:, i:i + tile, j:j + tile]
             for i in range(0, h - tile + 1, tile)
             for j in range(0, w - tile + 1, tile)]
    tiles = np.stack(tiles, 0)
    if min_dapi_frac > 0:
        keep = (tiles[:, 0] > dapi_thr).mean(axis=(1, 2)) >= min_dapi_frac
        if keep.any():
            tiles = tiles[keep]
    return tiles
