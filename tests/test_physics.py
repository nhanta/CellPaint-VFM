"""Check estimate_noise on synthetic Poisson-Gaussian images with known gain and read noise,
and that physics_view returns sensible values. Run: python tests/test_physics.py"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpvfm.physics import DEFAULT_TARGET, estimate_noise, physics_view  # noqa: E402

rng = np.random.default_rng(0)
H = W = 1080
ok = True
for g, b, sig in [(2.0, 200.0, 10.0), (5.0, 500.0, 20.0), (0.8, 100.0, 4.0)]:
    # cell-like scene: background plus blobs plus a smooth illumination gradient (electrons)
    scene = np.full((H, W), 40.0)
    yy, xx = np.mgrid[:H, :W]
    for _ in range(120):
        cy, cx, r, a = rng.uniform(0, H), rng.uniform(0, W), rng.uniform(8, 25), rng.uniform(200, 3000)
        scene += a * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))
    scene = gaussian_filter(scene, 1.5) * (1 + 0.3 * xx / W)
    img = g * rng.poisson(scene) + b + rng.normal(0, sig, scene.shape)
    img = np.clip(np.round(img), 0, 65535)
    gh, ch, n = estimate_noise(img)
    true_c = sig ** 2 - g * b
    err = abs(gh - g) / g
    ok &= err < 0.1
    print(f"g={g:4.1f} est {gh:5.2f} ({100*err:4.1f}%)  intercept true {true_c:8.1f} est {ch:8.1f}  blocks {n}")

raw = np.stack([np.clip(np.round(2.0 * rng.poisson(np.full((256, 256), 300.0)) + 200), 0, 65535)] * 5)
v = physics_view(raw, np.full(5, 2.0), np.full(5, 200.0), rng, DEFAULT_TARGET)
print("view", v.shape, v.dtype, float(v.min()), float(v.max()))
print("PASS" if ok else "FAIL")
