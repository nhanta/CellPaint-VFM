"""Checks of the views of finetune_controls.py on a synthetic field (no download, no model).
  python tests/test_controls.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import finetune_controls as fc  # noqa: E402
from cpvfm.physics import DEFAULT_TARGET, physics_view  # noqa: E402
from finetune_jump import to_unit  # noqa: E402

rng0 = np.random.default_rng(0)
C, S = 5, 256
gain, offset = np.full(C, 0.27), np.array([300.0, 310.0, 290.0, 305.0, 295.0])
yy, xx = np.mgrid[:S, :S]
rho = np.zeros((C, S, S))
for c in range(C):  # each channel has its own blobs, so crosstalk is visible
    for _ in range(12):
        y, x, r = rng0.integers(20, S - 20), rng0.integers(20, S - 20), rng0.uniform(4, 10)
        rho[c] += rng0.uniform(2000, 20000) * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * r * r))
tile = np.clip(gain[:, None, None] * rng0.poisson(rho + 50) + offset[:, None, None]
               + rng0.normal(0, 5, rho.shape), 0, 65535).astype(np.uint16)

# 1. neutral ranges give back the recorded tile up to rounding of the electrons
out = physics_view(tile, gain, offset, np.random.default_rng(1), fc.NEUTRAL)
back = out + offset[:, None, None]
err = np.abs(back - tile)[tile > offset[:, None, None] + 1].max()
assert err <= gain.max() / 2 + 1.0, err
print("neutral view: max |difference| in grey levels", round(float(err), 3))

# 2. every target has only its own step active
for v, keys in fc.STEP_KEYS.items():
    t = fc.target_for(v)
    for k in ("thin", "blur", "xtalk", "illum", "gain", "offset", "read"):
        assert t[k] == (DEFAULT_TARGET[k] if k in keys else fc.NEUTRAL[k]), (v, k)

# 3. each view is in [0, 1], finite, differs from the recorded tile, and changes what it should
clean = np.stack([to_unit(tile[c].astype(np.float64)) for c in range(C)])
for v in fc.VIEWS:
    cors = []
    for s in range(20):
        c = s % C
        x = fc.make_view(v, tile, c, gain, offset, np.random.default_rng((7, s)))
        assert x.shape == (S, S) and np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1, v
        assert x.max() - x.min() > 0.5, (v, "scaled view should span most of [0, 1]")
        cors.append(np.corrcoef(x.ravel(), clean[c].ravel())[0, 1])
    assert min(cors) < 0.9999, (v, "view equals the recorded tile")
    print(f"{v:12s} correlation with the recorded tile: median {np.median(cors):.3f}, min {min(cors):.3f}")

# 4. two calls with the same generator state give the same view
a = fc.make_view("thin", tile, 0, gain, offset, np.random.default_rng(3))
b = fc.make_view("thin", tile, 0, gain, offset, np.random.default_rng(3))
assert np.array_equal(a, b)
print("PASS")
