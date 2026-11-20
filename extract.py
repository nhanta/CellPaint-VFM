"""Extract frozen-backbone embeddings for BBBC021 fields of view.

Each 1024x1280 field is cut into non-overlapping native-resolution tiles (background tiles dropped),
each tile is resized to --size and embedded; the field embedding is the mean over its tiles.
Every field is read once and embedded by all requested configurations in the same pass.

Channel modes
  rgb         DNA/Tubulin/Actin -> R/G/B, one forward pass
  perchannel  each channel as a grey image (x3), three passes, concatenated
              (Cell-DINO channel-adaptive model: one channel per pass, no copy)
  native      Cell-DINO HPA / CP models: stains placed in the model's own channels
              (cpvfm.celldino.CHANNEL_MAP), self-normalised as in the official notebook
Input scalings (cpvfm.data.INPUTS)
  pct, plate, plate_sqrt   (plate variants need calibrate.py output via --calib)
Tile selection always uses the pct-scaled DNA channel, so all scalings embed the same tiles.

--configs takes model:mode:input triples, e.g. dinov2_b:perchannel:plate
Output per configuration: <out>/<model>_<mode>_<input>_t<tile>.npz + matching _meta.csv
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from cpvfm.data import INPUTS, drop_missing, load_metadata, read_raw, scale_pct, scale_plate
from cpvfm.models import MODELS, MODES, Backbone

DEFAULT_CONFIGS = [f"{m}:{mode}:pct" for m in MODELS if not m.startswith("celldino")
                   for mode in ("rgb", "perchannel")] + [
    f"dinov2_b:{mode}:{inp}" for mode in ("rgb", "perchannel") for inp in ("plate", "plate_sqrt")]


def tile_index(h, w, tile):
    return [(i, j) for i in range(0, h - tile + 1, tile) for j in range(0, w - tile + 1, tile)]


class Fields(Dataset):
    def __init__(self, meta, inputs, tile, size, min_dapi_frac, dapi_thr=0.2, calib=None):
        self.meta, self.inputs, self.tile, self.size = meta, inputs, tile, size
        self.min_dapi, self.thr, self.calib = min_dapi_frac, dapi_thr, calib

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        row = self.meta.iloc[i]
        raw = read_raw(row)
        pct = scale_pct(raw)
        idx = tile_index(*raw.shape[1:], self.tile)
        keep = [(a, b) for a, b in idx
                if (pct[0, a:a + self.tile, b:b + self.tile] > self.thr).mean() >= self.min_dapi]
        idx = keep or idx  # no tile passes: keep all
        out = {}
        for inp in self.inputs:
            if inp == "pct":
                x = pct
            else:
                b, k = self.calib[0][row["plate"]]
                x = scale_plate(raw, b, k, self.calib[1], sqrt=inp == "plate_sqrt")
            t = torch.from_numpy(np.stack([x[:, a:a + self.tile, c:c + self.tile] for a, c in idx]))
            if self.tile != self.size:
                t = F.interpolate(t, size=(self.size, self.size), mode="bilinear",
                                  antialias=True, align_corners=False)
            out[inp] = t
        return out, i


def collate(batch):
    inputs = batch[0][0].keys()
    return ({k: torch.cat([b[0][k] for b in batch]) for k in inputs},
            torch.tensor([len(next(iter(b[0].values()))) for b in batch]),
            torch.tensor([b[1] for b in batch]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="bbbc021 root (csv + images/)")
    ap.add_argument("--out", default="results/emb")
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS, help="model:mode:input")
    ap.add_argument("--calib", default=None, help="calibrate.py output dir (plate inputs)")
    ap.add_argument("--tile", type=int, default=256, help="native-pixel tile size")
    ap.add_argument("--size", type=int, default=224, help="network input size")
    ap.add_argument("--min-dapi-frac", type=float, default=0.01)
    ap.add_argument("--batch-images", type=int, default=8)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N fields")
    ap.add_argument("--skip-missing", action="store_true", help="drop fields with missing files")
    args = ap.parse_args()

    cfgs = [tuple(c.split(":")) for c in args.configs]
    for m, mode, inp in cfgs:
        assert m in MODELS and mode in MODES[m] and inp in INPUTS, (m, mode, inp)
    inputs = sorted({c[2] for c in cfgs})
    calib = None
    if any(i != "pct" for i in inputs):
        from calibrate import load_calib
        assert args.calib, "--calib required for plate inputs"
        calib = load_calib(args.calib)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = lambda c: f"{c[0]}_{c[1]}_{c[2]}_t{args.tile}"
    cfgs = [c for c in cfgs if not (out / f"{name(c)}.npz").exists()]
    if not cfgs:
        print("all configurations already extracted")
        return

    meta = load_metadata(args.data)
    if args.skip_missing:
        meta = drop_missing(meta)
    if args.limit:
        meta = meta.iloc[: args.limit].reset_index(drop=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # bf16 only on Ampere or newer (T4 and P100 emulate it slowly); fp16 otherwise
    dtype = (torch.bfloat16 if dev == "cuda" and torch.cuda.get_device_capability()[0] >= 8
             else torch.float16)
    print(f"{len(meta)} fields | {len(cfgs)} configs | inputs={inputs} device={dev} "
          f"dtype={dtype} workers={args.workers}", flush=True)

    models = {m: Backbone(m, args.size).to(dev) for m in sorted({c[0] for c in cfgs})}
    loader = DataLoader(Fields(meta, inputs, args.tile, args.size, args.min_dapi_frac, calib=calib),
                        batch_size=args.batch_images, num_workers=args.workers,
                        collate_fn=collate, pin_memory=dev == "cuda")

    embs, rows, n_tiles = defaultdict(list), [], []
    t0 = time.time()
    for b, (tiles, counts, idx) in enumerate(loader):
        tiles = {k: v.to(dev, non_blocking=True) for k, v in tiles.items()}
        for c in cfgs:
            m, mode, inp = c
            x = tiles[inp]
            with torch.autocast("cuda", dtype=dtype, enabled=dev == "cuda"):
                z = models[m].embed(x, mode)
            for chunk in torch.split(z.float().cpu(), counts.tolist()):
                embs[c].append(chunk.mean(0).numpy())
        rows += idx.tolist()
        n_tiles += counts.tolist()
        if b % 20 == 0:
            print(f"  {len(rows)}/{len(meta)} fields  {time.time() - t0:.0f}s", flush=True)

    for c in cfgs:
        cfg = dict(vars(args), config=":".join(c))
        np.savez_compressed(out / f"{name(c)}.npz", emb=np.stack(embs[c]).astype(np.float32),
                            row=np.array(rows), n_tiles=np.array(n_tiles), config=json.dumps(cfg))
        meta.to_csv(out / f"{name(c)}_meta.csv", index=False)
        print(f"saved {name(c)}  dim={embs[c][0].shape[0]}", flush=True)
    print(f"mean tiles/field={np.mean(n_tiles):.1f}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
