"""CPJUMP1 (cpg0000-jump-pilot, Cell Painting Gallery, CC0) metadata and image access over HTTPS.

Primary batch 2020_11_04_CPJUMP1: 51 plates of 384 wells, 9 sites per well, 1080x1080 16-bit
TIFFs (LZW, needs the imagecodecs package). Compound plates have 64 DMSO wells.
Fluorescence channels are ordered by emission wavelength: DNA, ER, RNA, AGP, Mito.
"""
from __future__ import annotations

import io
import time
import urllib.request

import numpy as np
import pandas as pd

S3 = "https://cellpainting-gallery.s3.amazonaws.com/"
WS = S3 + "cpg0000-jump-pilot/source_4/workspace/"
BATCH = "2020_11_04_CPJUMP1"
CHANNELS = ["DNA", "ER", "RNA", "AGP", "Mito"]


def _get(url: str, tries: int = 5) -> bytes:
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def plates(kind: str = "compound") -> list[str]:
    bm = pd.read_csv(io.BytesIO(_get(WS + f"metadata/platemaps/{BATCH}/barcode_platemap.csv")))
    return sorted(bm.loc[bm.Plate_Map_Name.str.contains(kind), "Assay_Plate_Barcode"].tolist())


def platemap(kind: str = "compound") -> pd.DataFrame:
    pm = pd.read_csv(io.BytesIO(_get(WS + f"metadata/platemaps/{BATCH}/platemap/JUMP-Target-1_{kind}_platemap.txt")),
                     sep="\t")
    pm["is_dmso"] = pm.broad_sample.isna()
    return pm.rename(columns={"well_position": "well"})


def fields(plate: str) -> pd.DataFrame:
    """One row per site with https URLs of the five fluorescence channels."""
    ld = pd.read_csv(io.BytesIO(_get(WS + f"load_data_csv/{BATCH}/{plate}/load_data.csv")))
    out = pd.DataFrame({"plate": ld.Metadata_Plate, "well": ld.Metadata_Well, "site": ld.Metadata_Site})
    for c in CHANNELS:
        out[c] = ld["URL_Orig" + c].str.replace("s3://cellpainting-gallery/", S3, regex=False)
    return out


def read_field(row) -> np.ndarray:
    """(5, 1080, 1080) uint16 in CHANNELS order."""
    import tifffile
    return np.stack([tifffile.imread(io.BytesIO(_get(row[c]))) for c in CHANNELS])
