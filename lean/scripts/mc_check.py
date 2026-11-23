"""Monte Carlo check that the Lean statements model the intended physics.

1. Proposition 1: two plates with different gain, offset and read noise and the same photon law.
   After the radiometric degradation to a common target, both follow the target law. Each plate
   and the reference use independent photon samples; KS p-values over seeds should look uniform.
2. Proposition 2: binomial thinning of Poisson(r) gives Poisson(p r).
3. Theorem 5: per-image percentile normalisation maps a 2N field and its 4N copy (DNA x2) to the
   same input, while the calibrated total intensity separates them.
Run: python scripts/mc_check.py
"""
import numpy as np
from scipy import stats

M = 400_000
plates = [dict(g=2.0, b=100.0, s=3.0), dict(g=1.3, b=90.0, s=2.0)]
s_target = max(p["s"] / p["g"] for p in plates)  # target gain 1, offset 0; read noise in e- must not decrease

print("Proposition 1 (KS p-values, plate A vs B, A vs target, B vs target)")
for seed in range(6):
    rng = np.random.default_rng(seed)
    photons = lambda: rng.poisson(rng.gamma(4.0, 50.0, M))
    ys = []
    for p in plates:
        x = p["g"] * photons() + p["b"] + rng.normal(0, p["s"], M)
        a = 1.0 / p["g"]
        ys.append(a * (x - p["b"]) + rng.normal(0, np.sqrt(s_target ** 2 - (a * p["s"]) ** 2), M))
    ref = photons() + rng.normal(0, s_target, M)
    pv = [stats.ks_2samp(u, v).pvalue for u, v in ((ys[0], ys[1]), (ys[0], ref), (ys[1], ref))]
    print(f"  seed {seed}: " + "  ".join(f"{v:.3f}" for v in pv))
rng = np.random.default_rng(10)
xa = 2.0 * rng.poisson(rng.gamma(4.0, 50.0, M)) + 100 + rng.normal(0, 3, M)
xb = 1.3 * rng.poisson(rng.gamma(4.0, 50.0, M)) + 90 + rng.normal(0, 2, M)
print("  raw images, KS statistic A vs B (for contrast):", round(stats.ks_2samp(xa, xb).statistic, 3))

r, p = 37.0, 0.3
K = rng.binomial(rng.poisson(r, M), p)
ks = np.arange(40)
emp = np.bincount(K, minlength=40)[:40] / M
print("Proposition 2: max |empirical - Poisson(p r)| =", round(float(np.abs(emp - stats.poisson.pmf(ks, p * r)).max()), 4))

field = rng.gamma(2.0, 30.0, (64, 64))
pct = lambda im: np.clip((im - np.percentile(im, 1)) / (np.percentile(im, 99.9) - np.percentile(im, 1)), 0, 1)
print("Theorem 5: percentile-normalised 2N and 4N fields identical:", np.allclose(pct(field), pct(2 * field)))
gain = 1.7
print("           calibrated total intensity 2N, 4N:", round((gain * field).sum() / gain), round((gain * 2 * field).sum() / gain))
