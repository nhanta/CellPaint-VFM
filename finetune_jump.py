"""Physics-informed LoRA fine-tuning of Cell-DINO (channel-adaptive ViT-L/16) on CPJUMP1.

Objective (feature distillation from the frozen model):
  teacher = released Cell-DINO, frozen, sees the recorded tile of one channel;
  student = the same model with LoRA on attention qkv/proj, sees a modified version of that tile;
  loss    = 1 - cos(student embedding, teacher embedding), embedding = [CLS, mean patch token].
The student starts equal to the teacher (LoRA B = 0) and learns to give the recorded-tile
embedding when the tile is modified. Only the modification differs between the two variants:
  --variant phys  the field is re-imaged under the image formation model (cpvfm.physics):
                  Poisson thinning, blur, crosstalk, uneven illumination, gain, offset, read noise,
                  i.e. as if recorded on another plate. Brightness is not jittered (Proposition 1).
  --variant std   standard photometric augmentations of self-supervised training applied to each
                  channel: brightness, contrast, gamma, Gaussian blur, solarisation.
The geometric transform (flip, 90-degree rotation) is the same for teacher and student.

Data: CPJUMP1 compound plates (first --plates plates in barcode order); the per-plate gain and
offset of every channel are estimated on DMSO fields with cpvfm.physics.estimate_noise.
No image or label of BBBC021 is used. Writes the LoRA-merged weights (timm layout) to --out,
which extract.py loads with CELLDINO_CA_WEIGHTS=<out>. Weights stay out of /kaggle/working.

  python finetune_jump.py --variant phys --out /kaggle/tmp/ca_phys.pth --cache /kaggle/tmp/jump_tiles.npz
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from cpvfm import celldino, jump, lora
from cpvfm.physics import DEFAULT_TARGET, estimate_noise, physics_view


# ----------------------------------------------------------------------------- data
def build_cache(path: Path, n_plates: int, fields_per_plate: int, tiles_per_field: int, tile: int,
                calib_fields: int, threads: int, seed: int):
    rng = np.random.default_rng(seed)
    pm = jump.platemap("compound")
    dmso = set(pm.loc[pm.is_dmso, "well"])
    all_plates = jump.plates("compound")
    train_plates = all_plates[:n_plates]
    tiles, plate_idx, calib = [], [], {}
    for pi, plate in enumerate(train_plates):
        t0 = time.time()
        fl = jump.fields(plate)
        cal_rows = fl[fl.well.isin(dmso) & (fl.site == 1)].sample(calib_fields, random_state=seed)
        pick = fl.sample(fields_per_plate, random_state=seed + pi)
        rows = list(cal_rows.itertuples(index=False)) + list(pick.itertuples(index=False))
        with ThreadPoolExecutor(threads) as ex:
            imgs = list(ex.map(lambda r: jump.read_field(r._asdict()), rows))
        cal, imgs = imgs[:calib_fields], imgs[calib_fields:]
        g = np.array([[estimate_noise(im[c])[0] for c in range(5)] for im in cal])
        b = np.array([[np.percentile(im[c], 0.1) for c in range(5)] for im in cal])
        # The gain is a property of the camera, so it is the same for all channels. On plates with
        # much background all five channels give 0.26-0.32, but stains that cover most of the
        # field (ER, RNA, AGP) can give up to 0.9 because cell texture inflates the local variance.
        # The DNA channel has the most background and the most stable estimate, so it is used for
        # every channel; the per-channel estimates are kept for the record.
        g_dna = float(np.median(g[:, 0]))
        calib[plate] = {"gain": [g_dna] * 5, "gain_per_channel": np.median(g, 0).tolist(),
                        "offset": np.median(b, 0).tolist(),
                        "gain_iqr": (np.percentile(g, 75, 0) - np.percentile(g, 25, 0)).tolist()}
        S = imgs[0].shape[-1]
        for im in imgs:
            # tiles with cells: keep the brightest of a few random DNA tiles
            cands = [(rng.integers(0, S - tile), rng.integers(0, S - tile)) for _ in range(3 * tiles_per_field)]
            cands.sort(key=lambda yx: -im[0, yx[0]:yx[0] + tile, yx[1]:yx[1] + tile].mean())
            for y, x in cands[:tiles_per_field]:
                tiles.append(im[:, y:y + tile, x:x + tile].copy())
                plate_idx.append(pi)
        print(f"plate {plate}: {len(imgs)} fields, gain {np.round(calib[plate]['gain'], 3)}, "
              f"offset {np.round(calib[plate]['offset'], 0)}, {time.time() - t0:.0f}s", flush=True)
    np.savez(path, tiles=np.stack(tiles), plate=np.array(plate_idx),
             plates=np.array(train_plates), calib=json.dumps(calib))
    return path


def std_aug(x: np.ndarray, rng) -> np.ndarray:
    """Standard photometric augmentation of one channel scaled to [0, 1]."""
    x = np.clip(x * rng.uniform(0.6, 1.4) + rng.uniform(-0.3, 0.3), 0, 1)  # contrast, brightness
    x = x ** rng.uniform(0.7, 1.4)  # gamma
    if rng.random() < 0.5:
        x = gaussian_filter(x, rng.uniform(0.1, 2.0))
    if rng.random() < 0.2:
        x = np.where(x > 0.5, 1 - x, x)  # solarisation
    return x


def to_unit(x: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(x, [1, 99.9])
    return np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)


class Tiles(torch.utils.data.Dataset):
    def __init__(self, cache, variant, idx, seed):
        z = np.load(cache, allow_pickle=False)
        self.tiles, self.plate = z["tiles"], z["plate"]
        cal = json.loads(str(z["calib"]))
        plates = [str(p) for p in z["plates"]]
        self.gain = np.array([cal[p]["gain"] for p in plates])
        self.offset = np.array([cal[p]["offset"] for p in plates])
        self.variant, self.idx, self.seed = variant, idx, seed

    def __len__(self):
        return len(self.idx) * 5

    def __getitem__(self, i):
        t, c = self.idx[i // 5], i % 5
        rng = np.random.default_rng((self.seed, i, int(time.time() * 1e6) % 2**31))
        raw = self.tiles[t].astype(np.float64)
        clean = to_unit(raw[c])
        if self.variant == "phys":
            p = self.plate[t]
            view = to_unit(physics_view(self.tiles[t], self.gain[p], self.offset[p], rng, DEFAULT_TARGET)[c])
        else:
            view = std_aug(clean, rng)
        k, flip = rng.integers(4), rng.random() < 0.5
        clean, view = np.rot90(clean, k), np.rot90(view, k)
        if flip:
            clean, view = clean[:, ::-1], view[:, ::-1]
        return (torch.from_numpy(np.ascontiguousarray(clean, np.float32))[None],
                torch.from_numpy(np.ascontiguousarray(view, np.float32))[None])


def embed(net, x, size=224):
    x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    t = net.forward_features(celldino.self_normalise(x))
    return torch.cat([t[:, 0], t[:, net.num_prefix_tokens:].mean(1)], 1)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["phys", "std"], required=True)
    ap.add_argument("--out", required=True, help="merged weights (.pth), keep outside /kaggle/working")
    ap.add_argument("--cache", default="/kaggle/tmp/jump_tiles.npz")
    ap.add_argument("--plates", type=int, default=8)
    ap.add_argument("--fields-per-plate", type=int, default=96)
    ap.add_argument("--tiles-per-field", type=int, default=6)
    ap.add_argument("--calib-fields", type=int, default=8)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0, help="training randomness: LoRA init, sampling, views")
    ap.add_argument("--data-seed", type=int, default=0, help="JUMP field/tile selection and validation split")
    ap.add_argument("--log", default="/kaggle/working/finetune")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    cache = Path(a.cache)
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        build_cache(cache, a.plates, a.fields_per_plate, a.tiles_per_field, a.tile, a.calib_fields,
                    a.threads, a.data_seed)
    z = np.load(cache)
    n = len(z["plate"])
    perm = np.random.default_rng(a.data_seed).permutation(n)
    val_idx, tr_idx = perm[: n // 20], perm[n // 20:]
    log_dir = Path(a.log)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "calib_jump.json").write_text(str(z["calib"]))

    dev = "cuda"
    teacher = celldino.build("celldino_ca").to(dev).half().eval()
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
    scaler = torch.cuda.amp.GradScaler()

    mk = lambda idx, shuffle: torch.utils.data.DataLoader(
        Tiles(cache, a.variant, idx, a.seed), batch_size=a.batch, shuffle=shuffle,
        num_workers=a.workers, drop_last=shuffle, persistent_workers=shuffle)
    tr, va = mk(tr_idx, True), mk(val_idx, False)

    @torch.no_grad()
    def validate(model):
        model.eval()
        s, m = 0.0, 0
        for clean, view in va:
            clean, view = clean.to(dev), view.to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                ct = embed(teacher, clean.half())
                cs = embed(model, view)
            s += (1 - F.cosine_similarity(cs.float(), ct.float())).sum().item()
            m += len(clean)
        model.train()
        return s / m

    hist = [{"step": 0, "val_loss": validate(student)}]
    print("step 0 val loss (student = teacher)", round(hist[0]["val_loss"], 5), flush=True)
    step, t0 = 0, time.time()
    student.train()
    while step < a.steps:
        for clean, view in tr:
            clean, view = clean.to(dev, non_blocking=True), view.to(dev, non_blocking=True)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                target = embed(teacher, clean.half())
            with torch.autocast("cuda", dtype=torch.float16):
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
            if step % 500 == 0 or step == a.steps:
                hist.append({"step": step, "val_loss": validate(student)})
                print("val", hist[-1], flush=True)
            if step >= a.steps:
                break
    (log_dir / f"history_{a.variant}_s{a.seed}.json").write_text(json.dumps(hist, indent=1))
    merged = lora.merge_lora(student).cpu().float()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.half() for k, v in merged.state_dict().items()}, a.out)  # fp16 halves the file
    print("saved", a.out, f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
