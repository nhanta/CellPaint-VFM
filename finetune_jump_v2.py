"""Data-size and diversity ablation of the physics-informed LoRA fine-tuning (new script).

finetune_jump.py, which produced the published runs, is left unchanged. This script keeps the same
objective, model, LoRA, re-imaging and optimiser, and changes only the data handling:

  * plates are chosen by name (--plate-list) or as all CPJUMP1 compound plates (--plates all),
    minus the held-out plate;
  * the validation split is by field (all tiles of a field go to the same side), not by tile;
  * a second validation set comes from a plate never used in training (--val-plate);
  * tiles are written to an .npy file and read through a memory map, so 10+ GB caches fit in RAM;
  * the random generator no longer mixes in wall-clock time, so a run can be repeated exactly
    (each data-loader worker has its own generator seeded from --seed and the worker id; the
    validation views are fixed per tile and channel, so the validation loss is comparable
    across checkpoints and runs).

  python finetune_jump_v2.py --variant phys --tag E3 --plates all --fields-per-plate 100 \
      --cache-dir /tmp/jump_E3 --out /tmp/ca_E3.pth --log /kaggle/working/ablation
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cpvfm import celldino, jump, lora
from cpvfm.physics import DEFAULT_TARGET, estimate_noise, physics_view
from finetune_jump import embed, std_aug, to_unit

ORIGINAL_8 = ["BR00116991", "BR00116992", "BR00116993", "BR00116994", "BR00116995",
              "BR00117008", "BR00117009", "BR00117010"]


# ----------------------------------------------------------------------------- data
def calibrate_plate(fl, dmso, calib_fields, threads, seed):
    """Gain (DNA channel, used for all channels) and offset of each channel from DMSO fields."""
    rows = fl[fl.well.isin(dmso) & (fl.site == 1)].sample(calib_fields, random_state=seed)
    with ThreadPoolExecutor(threads) as ex:
        cal = list(ex.map(lambda r: jump.read_field(r._asdict()), rows.itertuples(index=False)))
    g = np.array([[estimate_noise(im[c])[0] for c in range(5)] for im in cal])
    b = np.array([[np.percentile(im[c], 0.1) for c in range(5)] for im in cal])
    g_dna = float(np.median(g[:, 0]))
    return {"gain": [g_dna] * 5, "gain_per_channel": np.median(g, 0).tolist(),
            "offset": np.median(b, 0).tolist(),
            "gain_iqr": (np.percentile(g, 75, 0) - np.percentile(g, 25, 0)).tolist()}


def build_cache(cache_dir: Path, plates: list[str], fields_per_plate: int, tiles_per_field: int,
                tile: int, calib_fields: int, threads: int, seed: int, chunk: int = 48):
    """Write tiles.npy (memory-mapped, uint16), tile_field.npy, tile_plate.npy and meta.json."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    pm = jump.platemap("compound")
    dmso = set(pm.loc[pm.is_dmso, "well"])
    n_tiles = len(plates) * fields_per_plate * tiles_per_field
    tiles = np.lib.format.open_memmap(cache_dir / "tiles.tmp.npy", mode="w+", dtype=np.uint16,
                                      shape=(n_tiles, 5, tile, tile))
    tile_field = np.empty(n_tiles, np.int64)
    tile_plate = np.empty(n_tiles, np.int64)
    field_table, calib, k = [], {}, 0
    for pi, plate in enumerate(plates):
        t0 = time.time()
        fl = jump.fields(plate)
        calib[plate] = calibrate_plate(fl, dmso, calib_fields, threads, seed)
        pick = fl.sample(fields_per_plate, random_state=seed + pi)
        rows = list(pick.itertuples(index=False))
        for s in range(0, len(rows), chunk):
            with ThreadPoolExecutor(threads) as ex:
                imgs = list(ex.map(lambda r: jump.read_field(r._asdict()), rows[s:s + chunk]))
            for r, im in zip(rows[s:s + chunk], imgs):
                fid = len(field_table)
                field_table.append({"plate": plate, "well": r.well, "site": int(r.site),
                                    "dmso": r.well in dmso})
                S = im.shape[-1]
                # tiles with cells: keep the brightest of a few random DNA tiles (as finetune_jump.py)
                cands = [(rng.integers(0, S - tile), rng.integers(0, S - tile)) for _ in range(3 * tiles_per_field)]
                cands.sort(key=lambda yx: -im[0, yx[0]:yx[0] + tile, yx[1]:yx[1] + tile].mean())
                for y, x in cands[:tiles_per_field]:
                    tiles[k] = im[:, y:y + tile, x:x + tile]
                    tile_field[k], tile_plate[k] = fid, pi
                    k += 1
            del imgs
        print(f"plate {plate}: {fields_per_plate} fields, gain {calib[plate]['gain'][0]:.3f}, "
              f"offset {np.round(calib[plate]['offset'], 0)}, {time.time() - t0:.0f}s", flush=True)
    assert k == n_tiles, (k, n_tiles)
    tiles.flush()
    del tiles
    (cache_dir / "tiles.tmp.npy").rename(cache_dir / "tiles.npy")
    np.save(cache_dir / "tile_field.npy", tile_field)
    np.save(cache_dir / "tile_plate.npy", tile_plate)
    (cache_dir / "meta.json").write_text(json.dumps(
        {"plates": plates, "calib": calib, "fields": field_table, "fields_per_plate": fields_per_plate,
         "tiles_per_field": tiles_per_field, "tile": tile, "data_seed": seed}, indent=1))
    return cache_dir


def cache_ready(d: Path) -> bool:
    return all((d / f).exists() for f in ("tiles.npy", "tile_field.npy", "tile_plate.npy", "meta.json"))


class Tiles(torch.utils.data.Dataset):
    """One item = one channel of one tile: (recorded tile, modified tile), both scaled to [0, 1]."""

    def __init__(self, cache_dir: Path, variant: str, idx: np.ndarray, seed: int, fixed: bool):
        self.cache_dir, self.variant, self.idx, self.seed, self.fixed = cache_dir, variant, idx, seed, fixed
        meta = json.loads((cache_dir / "meta.json").read_text())
        self.gain = np.array([meta["calib"][p]["gain"] for p in meta["plates"]])
        self.offset = np.array([meta["calib"][p]["offset"] for p in meta["plates"]])
        self.plate = np.load(cache_dir / "tile_plate.npy")
        self.tiles = None  # opened lazily in each worker (memory map, no copy)
        self.rng = np.random.default_rng((seed, 0))

    def init_worker(self, worker_id: int):
        self.rng = np.random.default_rng((self.seed, 1 + worker_id))

    def __len__(self):
        return len(self.idx) * 5

    def __getitem__(self, i):
        if self.tiles is None:
            self.tiles = np.load(self.cache_dir / "tiles.npy", mmap_mode="r")
        t, c = int(self.idx[i // 5]), i % 5
        # validation views are fixed per item; training views come from the worker's generator
        rng = np.random.default_rng((self.seed, 10**7, t, c)) if self.fixed else self.rng
        tile = np.asarray(self.tiles[t])
        clean = to_unit(tile[c].astype(np.float64))
        if self.variant == "phys":
            p = self.plate[t]
            view = to_unit(physics_view(tile, self.gain[p], self.offset[p], rng, DEFAULT_TARGET)[c])
        else:
            view = std_aug(clean, rng)
        k, flip = rng.integers(4), rng.random() < 0.5
        clean, view = np.rot90(clean, k), np.rot90(view, k)
        if flip:
            clean, view = clean[:, ::-1], view[:, ::-1]
        return (torch.from_numpy(np.ascontiguousarray(clean, np.float32))[None],
                torch.from_numpy(np.ascontiguousarray(view, np.float32))[None])


def field_split(tile_field: np.ndarray, frac: float, seed: int):
    """Hold out a fraction of the fields; every tile of a field goes to the same side."""
    fields = np.unique(tile_field)
    perm = np.random.default_rng(seed).permutation(fields)
    val_fields = set(perm[: max(1, int(round(frac * len(fields))))].tolist())
    is_val = np.array([f in val_fields for f in tile_field])
    return np.flatnonzero(~is_val), np.flatnonzero(is_val), len(val_fields), len(fields)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["phys", "std"], required=True)
    ap.add_argument("--tag", required=True, help="name of the configuration, e.g. E0")
    ap.add_argument("--out", required=True, help="merged weights (.pth), keep outside /kaggle/working")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--plates", default="original8", help="'original8', 'all' or a number n (first n)")
    ap.add_argument("--plate-list", default=None, help="comma-separated barcodes (overrides --plates)")
    ap.add_argument("--fields-per-plate", type=int, default=96)
    ap.add_argument("--tiles-per-field", type=int, default=6)
    ap.add_argument("--calib-fields", type=int, default=8)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--val-frac", type=float, default=0.05, help="fraction of fields held out")
    ap.add_argument("--val-plate", default="BR00117011", help="plate never used in training ('' = none)")
    ap.add_argument("--val-plate-dir", default=None, help="cache of the held-out plate (shared by runs)")
    ap.add_argument("--val-plate-fields", type=int, default=48)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0, help="training randomness: LoRA init, sampling, views")
    ap.add_argument("--data-seed", type=int, default=0, help="JUMP field/tile selection and validation split")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--log", default="/kaggle/working/ablation")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    if a.plate_list:
        plates = [p.strip() for p in a.plate_list.split(",") if p.strip()]
    elif a.plates == "original8":
        plates = list(ORIGINAL_8)
    elif a.plates == "all":
        plates = jump.plates("compound")
    else:
        plates = jump.plates("compound")[: int(a.plates)]
    plates = [p for p in plates if p != a.val_plate]
    print(f"[{a.tag}] {len(plates)} training plates, {a.fields_per_plate} fields each; "
          f"held-out plate {a.val_plate or 'none'}", flush=True)

    cache_dir = Path(a.cache_dir)
    if not cache_ready(cache_dir):
        build_cache(cache_dir, plates, a.fields_per_plate, a.tiles_per_field, a.tile, a.calib_fields,
                    a.threads, a.data_seed)
    meta = json.loads((cache_dir / "meta.json").read_text())
    assert meta["plates"] == plates and meta["fields_per_plate"] == a.fields_per_plate, \
        "cache built with other settings: use another --cache-dir"
    tile_field = np.load(cache_dir / "tile_field.npy")
    tr_idx, val_idx, n_val_f, n_f = field_split(tile_field, a.val_frac, a.data_seed)
    print(f"[{a.tag}] {n_f} fields, {len(tile_field)} tiles; validation {n_val_f} fields, {len(val_idx)} tiles",
          flush=True)

    vp_dir = None
    if a.val_plate:
        vp_dir = Path(a.val_plate_dir or str(cache_dir) + "_valplate")
        if not cache_ready(vp_dir):
            build_cache(vp_dir, [a.val_plate], a.val_plate_fields, a.tiles_per_field, a.tile, a.calib_fields,
                        a.threads, a.data_seed + 1000)

    log_dir = Path(a.log)
    log_dir.mkdir(parents=True, exist_ok=True)
    dev = a.device
    amp = dict(device_type="cuda", dtype=torch.float16) if dev == "cuda" else dict(device_type="cpu", dtype=torch.bfloat16)
    teacher = celldino.build("celldino_ca").to(dev).eval()
    if dev == "cuda":
        teacher = teacher.half()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = lora.add_lora(celldino.build("celldino_ca"), r=a.rank).to(dev)
    student.set_grad_checkpointing(True)
    params = lora.trainable(student)
    print(f"trainable {sum(p.numel() for p in params) / 1e6:.2f}M parameters", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    warm = max(1, int(0.05 * a.steps))  # linear warm-up, then cosine decay to zero

    def lr_factor(s):
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + np.cos(np.pi * min(1.0, (s - warm) / max(1, a.steps - warm))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.cuda.amp.GradScaler(enabled=(dev == "cuda"))

    def loader(d, idx, shuffle):
        ds = Tiles(d, a.variant, idx, a.seed, fixed=not shuffle)
        g = torch.Generator()
        g.manual_seed(a.seed)
        return torch.utils.data.DataLoader(
            ds, batch_size=a.batch, shuffle=shuffle, generator=g, num_workers=a.workers,
            worker_init_fn=lambda w: torch.utils.data.get_worker_info().dataset.init_worker(w),
            drop_last=shuffle, persistent_workers=shuffle and a.workers > 0)

    tr = loader(cache_dir, tr_idx, True)
    vals = {"val_field": loader(cache_dir, val_idx, False)}
    if vp_dir is not None:
        vals["val_plate"] = loader(vp_dir, np.arange(len(np.load(vp_dir / "tile_field.npy"))), False)

    def to_teacher(x):
        return x.half() if dev == "cuda" else x

    @torch.no_grad()
    def validate(model):
        model.eval()
        res = {}
        for name, va in vals.items():
            s, m = 0.0, 0
            for clean, view in va:
                clean, view = clean.to(dev), view.to(dev)
                with torch.autocast(**amp):
                    ct = embed(teacher, to_teacher(clean))
                    cs = embed(model, view)
                s += (1 - F.cosine_similarity(cs.float(), ct.float())).sum().item()
                m += len(clean)
            res[name] = s / m
        model.train()
        return res

    hist = [{"step": 0, **validate(student)}]
    print("step 0 (student = teacher)", hist[0], flush=True)
    step, t0 = 0, time.time()
    student.train()
    while step < a.steps:
        for clean, view in tr:
            clean, view = clean.to(dev, non_blocking=True), view.to(dev, non_blocking=True)
            with torch.no_grad(), torch.autocast(**amp):
                target = embed(teacher, to_teacher(clean))
            with torch.autocast(**amp):
                out = embed(student, view)
                loss = (1 - F.cosine_similarity(out.float(), target.float())).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 50 == 0:
                print(f"step {step} loss {loss.item():.5f} {(time.time() - t0) / step:.2f}s/step", flush=True)
            if step % a.val_every == 0 or step == a.steps:
                hist.append({"step": step, "train_loss": loss.item(), **validate(student)})
                print("val", hist[-1], flush=True)
            if step >= a.steps:
                break
    summary = {"tag": a.tag, "variant": a.variant, "seed": a.seed, "data_seed": a.data_seed,
               "plates": plates, "val_plate": a.val_plate, "fields_per_plate": a.fields_per_plate,
               "n_fields": int(n_f), "n_tiles": int(len(tile_field)), "n_val_fields": int(n_val_f),
               "steps": a.steps, "batch": a.batch, "history": hist}
    (log_dir / f"history_{a.tag}_{a.variant}_s{a.seed}.json").write_text(json.dumps(summary, indent=1))
    merged = lora.merge_lora(student).cpu().float()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.half() for k, v in merged.state_dict().items()}, a.out)  # fp16 halves the file
    print("saved", a.out, f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
