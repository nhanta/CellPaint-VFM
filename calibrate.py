"""Per-plate intensity calibration from DMSO fields (input variants `plate` and `plate_sqrt`).

For plate p and channel c, using only the DMSO fields of that plate:
  b[p,c]  background level: 1st percentile of the pooled DMSO pixels
  k[p,c]  DMSO level: median over DMSO fields of the field mean of (raw - b)
Under assumption A2 (the DMSO biology is the same on every plate) k[p,c] is proportional to the
product of gain and photon budget g*t of that plate, so y = (raw - b) / k removes it.
One ymax[c] for all plates maps y to [0, 1]: the 99.9th percentile of pooled DMSO y values times
a headroom factor, so that treated cells brighter than DMSO (for example 4N nuclei) are not clipped.

Output: calib.csv (plate, channel, b, k, n_fields) and calib.json (ymax per channel, headroom).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cpvfm.data import CHANNELS, drop_missing, load_metadata, read_raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/calib")
    ap.add_argument("--max-fields", type=int, default=24, help="DMSO fields per plate")
    ap.add_argument("--headroom", type=float, default=2.0)
    ap.add_argument("--pixels", type=int, default=20000, help="sampled pixels per field")
    ap.add_argument("--skip-missing", action="store_true")
    args = ap.parse_args()

    meta = load_metadata(args.data)
    if args.skip_missing:
        meta = drop_missing(meta)
    rng = np.random.default_rng(0)
    rows, pooled = [], {c: [] for c in CHANNELS}
    for plate, d in meta[meta["is_control"]].groupby("plate"):
        d = d.head(args.max_fields)
        raws = [read_raw(r) for _, r in d.iterrows()]
        samp = [x.reshape(3, -1)[:, rng.integers(0, x[0].size, args.pixels)] for x in raws]
        S = np.concatenate(samp, 1)
        b = np.percentile(S, 1, axis=1)
        k = np.median(np.stack([np.maximum(x - b[:, None, None], 0).mean((1, 2)) for x in raws]), 0)
        for ci, c in enumerate(CHANNELS):
            rows.append({"plate": plate, "channel": c, "b": float(b[ci]), "k": float(k[ci]),
                         "n_fields": len(raws)})
            pooled[c].append((np.maximum(S[ci] - b[ci], 0) / k[ci]))
        print(f"{plate}: b={np.round(b, 1)} k={np.round(k, 1)} ({len(raws)} DMSO fields)", flush=True)

    ymax = {c: float(np.percentile(np.concatenate(pooled[c]), 99.9) * args.headroom) for c in CHANNELS}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "calib.csv", index=False)
    (out / "calib.json").write_text(json.dumps({"ymax": ymax, "headroom": args.headroom}, indent=1))
    print("ymax", ymax)


def load_calib(path: str | Path):
    """-> dict plate -> (b[3], k[3]) and ymax[3] in CHANNELS order."""
    path = Path(path)
    df = pd.read_csv(path / "calib.csv")
    ymax = json.loads((path / "calib.json").read_text())["ymax"]
    table = {}
    for plate, d in df.groupby("plate"):
        d = d.set_index("channel").loc[list(CHANNELS)]
        table[plate] = (d["b"].to_numpy(np.float32), d["k"].to_numpy(np.float32))
    return table, np.array([ymax[c] for c in CHANNELS], np.float32)


if __name__ == "__main__":
    main()
