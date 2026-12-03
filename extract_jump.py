"""Embeddings of CPJUMP1 compound plates as a second test set (new script).

Every field is read once over HTTPS (cpvfm.jump), scaled per channel to [0, 1] with the 1st and 99.9th
percentiles, cut into non-overlapping 256x256 tiles (tiles without nuclei dropped, as in extract.py),
resized to 224 and embedded by each model in --models, one channel per pass (channel-adaptive
Cell-DINO, five channels DNA, ER, RNA, AGP, Mito). The field embedding is the mean over its tiles.

--models takes name=weights pairs; 'frozen' or an empty path means the released weights.
One file per model and plate: <out>/<name>/<plate>.npz with emb (fields x 10240) and the field table,
so a session that stops keeps the plates already done.

  python extract_jump.py --plates BR00117012,BR00117013 --sites 1,5 \
      --models frozen= reimaging=/tmp/ca_phys.pth standard=/tmp/ca_std.pth --out /kaggle/working/jump_emb
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cpvfm import celldino, jump
from cpvfm.data import scale_pct


def tiles_of(raw: np.ndarray, tile: int, size: int, thr: float = 0.2, min_frac: float = 0.01) -> torch.Tensor:
    pct = scale_pct(raw.astype(np.float32))
    h, w = pct.shape[1:]
    idx = [(a, b) for a in range(0, h - tile + 1, tile) for b in range(0, w - tile + 1, tile)]
    keep = [(a, b) for a, b in idx if (pct[0, a:a + tile, b:b + tile] > thr).mean() >= min_frac] or idx
    t = torch.from_numpy(np.stack([pct[:, a:a + tile, b:b + tile] for a, b in keep]))
    return F.interpolate(t, size=(size, size), mode="bilinear", antialias=True, align_corners=False)


@torch.no_grad()
def embed(net, x: torch.Tensor) -> torch.Tensor:
    """(T, C, S, S) -> (T, C*2048): [CLS, mean patch] of each channel, channels concatenated."""
    out = []
    for c in range(x.shape[1]):
        t = net.forward_features(celldino.self_normalise(x[:, c:c + 1]))
        out.append(torch.cat([t[:, 0], t[:, net.num_prefix_tokens:].mean(1)], 1))
    return torch.cat(out, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plates", required=True, help="comma-separated barcodes")
    ap.add_argument("--sites", default="1,5", help="sites per well (1-9)")
    ap.add_argument("--models", nargs="+", required=True, help="name=weights ('' = released weights)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N fields per plate")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nets = {}
    for spec in a.models:
        name, path = spec.split("=", 1)
        net = celldino.build("celldino_ca", path=path or None).to(dev).eval()
        nets[name] = net  # fp32 weights with fp16 autocast, as in extract.py
    sites = [int(s) for s in a.sites.split(",")]
    pm = jump.platemap("compound")
    out = Path(a.out)
    for plate in a.plates.split(","):
        if all((out / n / f"{plate}.npz").exists() for n in nets):
            print(plate, "done already", flush=True)
            continue
        fl = jump.fields(plate)
        fl = fl[fl.site.isin(sites)].merge(pm[["well", "broad_sample", "is_dmso"]], on="well", how="left")
        fl = fl.sort_values(["well", "site"]).reset_index(drop=True)
        if a.limit:
            fl = fl.iloc[: a.limit]
        rows = list(fl.itertuples(index=False))
        embs = {n: [] for n in nets}
        n_tiles = []
        t0 = time.time()
        with ThreadPoolExecutor(a.threads) as ex:
            # read ahead in chunks so downloads overlap with the GPU
            chunk = 4 * a.threads
            futs = [ex.submit(jump.read_field, r._asdict()) for r in rows[:chunk]]
            for i in range(len(rows)):
                if i + chunk < len(rows):
                    futs.append(ex.submit(jump.read_field, rows[i + chunk]._asdict()))
                x = tiles_of(futs[i].result(), a.tile, a.size).to(dev)
                futs[i] = None
                n_tiles.append(len(x))
                for n, net in nets.items():
                    with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                        z = embed(net, x)
                    embs[n].append(z.float().mean(0).cpu().numpy())
                if i % 200 == 0:
                    print(f"  {plate} {i}/{len(rows)} fields {time.time() - t0:.0f}s", flush=True)
        meta = fl.drop(columns=jump.CHANNELS).assign(n_tiles=n_tiles)
        for n in nets:
            (out / n).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / n / f"{plate}.npz", emb=np.stack(embs[n]).astype(np.float32))
            meta.to_csv(out / n / f"{plate}_meta.csv", index=False)
        print(f"{plate}: {len(rows)} fields, mean {np.mean(n_tiles):.1f} tiles, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
