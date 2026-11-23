"""CPU smoke test of finetune_jump.py pieces: a tiny JUMP cache, both view generators, LoRA
identity at initialisation and LoRA merge equivalence. Run from the project root:
  python tests/smoke_finetune.py <tmp dir>"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import finetune_jump as fj  # noqa: E402
from cpvfm import celldino, lora  # noqa: E402

tmp = Path(sys.argv[1])
tmp.mkdir(parents=True, exist_ok=True)
cache = tmp / "jump_tiles_smoke.npz"
if not cache.exists():
    fj.build_cache(cache, n_plates=1, fields_per_plate=2, tiles_per_field=2, tile=256,
                   calib_fields=3, threads=8, seed=0)
z = np.load(cache)
print("tiles", z["tiles"].shape, z["tiles"].dtype, "calib", str(z["calib"])[:200])
for variant in ("phys", "std"):
    ds = fj.Tiles(cache, variant, np.arange(len(z["plate"])), 0)
    c, v = ds[0]
    print(variant, tuple(c.shape), float(c.min()), float(c.max()), "| view", float(v.min()), float(v.max()),
          "| corr", round(float(np.corrcoef(c.ravel(), v.ravel())[0, 1]), 3))
    np.save(tmp / f"pair_{variant}.npy", np.stack([c[0].numpy(), v[0].numpy()]))

torch.manual_seed(0)
x = torch.rand(2, 1, 256, 256)
base = celldino.build("celldino_ca").eval()
stu = lora.add_lora(celldino.build("celldino_ca"), r=8).eval()
with torch.no_grad():
    e0, e1 = fj.embed(base, x), fj.embed(stu, x)
print("LoRA at init, max |diff|", float((e0 - e1).abs().max()))
for m in stu.modules():
    if isinstance(m, lora.LoRALinear):
        torch.nn.init.normal_(m.B, std=1e-3)
with torch.no_grad():
    e2 = fj.embed(stu, x)
    merged = lora.merge_lora(stu)
    e3 = fj.embed(merged, x)
print("after random B: change", float((e2 - e0).abs().max()), "| merged vs LoRA max |diff|", float((e3 - e2).abs().max()))
torch.save({k: v.half() for k, v in merged.state_dict().items()}, tmp / "merged.pth")
del base, stu, merged
import gc  # noqa: E402
gc.collect()
re = celldino.build("celldino_ca", path=tmp / "merged.pth").eval()
with torch.no_grad():
    print("reload via build(path), max |diff|", float((fj.embed(re, x) - e3).abs().max()))
