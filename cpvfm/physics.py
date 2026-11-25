"""Image formation model I_c(u) = g_c N_c(u) + b_c + eps_c(u), N_c ~ Poisson(t_c (h_c * sum_k M_ck rho_k)(u)).

Two uses:
1. estimate_noise: single-image photon transfer. On smooth regions the noise variance is
   g * (E[I] - b) + sigma^2 = g * E[I] + (sigma^2 - g * b), so a line fitted to local variance
   against local mean gives the gain g (slope) and sigma^2 - g*b (intercept) [Foi et al. 2008].
2. physics_view: re-image a recorded field as if it had been recorded on another plate:
   estimated electrons N = (I - b) / g, then crosstalk, blur and uneven illumination on the
   expected signal, Poisson thinning (fewer photons), new gain, offset and read noise.
   Brightness and contrast are NOT changed on purpose beyond what g, b and t imply, because the
   cell-specific encoders standardise every tile anyway (Proposition 1 of the paper).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter


# ----------------------------------------------------------------------------- noise estimation
def _residual(x: np.ndarray) -> np.ndarray:
    """High-pass residual with unit noise gain: x - mean of its 3x3 neighbourhood, scaled.
    For white noise of variance v, Var(x - box3(x)) = v * (1 - 1/9), so divide by sqrt(8/9)."""
    return (x - uniform_filter(x, 3, mode="reflect")) / np.sqrt(8.0 / 9.0)


_SEL_FACTOR = {}


def _selection_factor(block: int, keep: float) -> float:
    """Median residual variance of the lowest-`keep` blocks of pure unit white noise.
    Selecting low-variance blocks biases the variance down; divide by this factor to undo it."""
    key = (block, keep)
    if key not in _SEL_FACTOR:
        z = np.random.default_rng(12345).normal(0, 1, (1024, 1024))
        r = _residual(z)
        n = 1024 // block
        v = (r.reshape(n, block, n, block) ** 2).mean((1, 3)).ravel()
        _SEL_FACTOR[key] = float(np.median(v[v <= np.quantile(v, keep)]))
    return _SEL_FACTOR[key]


def estimate_noise(img: np.ndarray, block: int = 8, keep: float = 0.2, nbins: int = 20,
                   max_frac: float = 0.95, sat: float = 65535.0, hi_pct: float = 50.0):
    """Return (gain, intercept, n_blocks) with Var(I) = gain * E[I] + intercept on smooth blocks.

    The image is split into blocks; each block gives (mean, residual variance). Blocks with
    saturated pixels are dropped. Within each intensity bin only the `keep` fraction of blocks
    with the lowest residual variance is used (texture inflates the variance), and a line is fitted
    to the bin medians weighted by block counts.
    """
    x = img.astype(np.float64)
    r = _residual(x)
    H, W = (x.shape[0] // block) * block, (x.shape[1] // block) * block
    xb = x[:H, :W].reshape(H // block, block, W // block, block)
    rb = r[:H, :W].reshape(H // block, block, W // block, block)
    m = xb.mean((1, 3)).ravel()
    v = (rb ** 2).mean((1, 3)).ravel()
    mx = xb.max((1, 3)).ravel()
    ok = mx < sat * max_frac
    m, v = m[ok], v[ok]
    # Only the darker half of the blocks: on real cell images the bright blocks are textured
    # (cell structure), which inflates the local variance and the fitted slope. The dark half is
    # mostly background, where the Poisson-Gaussian relation holds (checked on JUMP DMSO fields:
    # DNA gain 0.27-0.29 grey levels per electron in three wells of one plate).
    lo, hi = np.percentile(m, [1, hi_pct])
    edges = np.linspace(lo, hi, nbins + 1)
    X, Y, Wt = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        s = (m >= a) & (m < b)
        if s.sum() < 20:
            continue
        vv, mm = v[s], m[s]
        k = vv <= np.quantile(vv, keep)
        X.append(np.median(mm[k]))
        Y.append(np.median(vv[k]))
        Wt.append(k.sum())
    X, Y, Wt = map(np.asarray, (X, Y, Wt))
    Y = Y / _selection_factor(block, keep)
    A = np.stack([X, np.ones_like(X)], 1) * np.sqrt(Wt)[:, None]
    coef, *_ = np.linalg.lstsq(A, Y * np.sqrt(Wt), rcond=None)
    return float(coef[0]), float(coef[1]), int(len(m))


# ----------------------------------------------------------------------------- re-imaging
def smooth_field(shape, rng, amp: float, order_scale: float = 0.6):
    """Smooth multiplicative illumination field with mean 1 and peak deviation about `amp`."""
    h, w = shape
    yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    c = rng.normal(0, 1, 5)
    f = c[0] * xx + c[1] * yy + order_scale * (c[2] * xx * xx + c[3] * yy * yy + c[4] * xx * yy)
    f = f / (np.abs(f).max() + 1e-9)
    return 1.0 + amp * f


def physics_view(img: np.ndarray, gain: np.ndarray, offset: np.ndarray, rng: np.random.Generator,
                 target: dict):
    """Re-image a field.

    img: (C, H, W) raw uint16 counts of one field. gain, offset: (C,) for the plate it came from.
    target: ranges for the simulated plate, keys
        thin=(lo, hi)      fraction of photons kept (photon budget t'/t, <= 1),
        blur=(lo, hi)      extra Gaussian blur sigma in pixels (point spread function h),
        xtalk=(lo, hi)     crosstalk fraction between neighbouring channels (matrix M),
        illum=(lo, hi)     amplitude of uneven illumination,
        gain=(lo, hi)      multiplicative change of the gain g'/g,
        offset=(lo, hi)    new offset b' in grey levels,
        read=(lo, hi)      read noise sigma' in grey levels.
    Returns float32 (C, H, W) on the grey-level scale of the simulated plate.
    """
    C = img.shape[0]
    u = lambda k: rng.uniform(*target[k])
    N = np.clip(img.astype(np.float64) - offset[:, None, None], 0, None) / gain[:, None, None]
    # crosstalk between spectrally adjacent channels (channel order must be by emission wavelength)
    x = u("xtalk")
    if x > 0:
        M = np.eye(C)
        for c in range(C - 1):
            M[c, c + 1] = M[c + 1, c] = x * rng.uniform(0, 1)
        N = np.tensordot(M, N, axes=1)
    # blur of the expected signal, then uneven illumination
    s = u("blur")
    if s > 0:
        N = np.stack([gaussian_filter(n, s) for n in N])
    F = smooth_field(N.shape[1:], rng, u("illum"))
    lam = N * F[None]
    # fewer photons: Poisson thinning keeps each photon with probability p (exact for Poisson input)
    lo, hi = target["thin"]
    p = float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if target.get("thin_log") else u("thin")
    counts = rng.binomial(np.round(lam).astype(np.int64).clip(0), p).astype(np.float64)
    g2 = gain * u("gain")
    b2 = u("offset")
    out = g2[:, None, None] * counts + b2 + rng.normal(0, u("read"), counts.shape)
    return np.clip(out, 0, 65535).astype(np.float32)


# JUMP fields have a high photon count (DNA gain about 0.27 grey levels per electron, so bright
# nuclei hold tens of thousands of electrons) and keeping 25% of the photons hardly changes them.
# The kept fraction is therefore drawn log-uniformly down to 0.3%, so that every order of
# magnitude of the fraction gets the same share of samples. Correlation between a tile and its
# copy after thinning only (thinning_check.py; 8 CPJUMP1 plates, 2,880 single-channel tiles),
# median over all channels: 1.000 at 25%, 0.999 at 5%, 0.994 at 1%, 0.963 at 0.3%. The dim Mito
# channel changes most: at 0.3% its median is 0.80 and its 10th percentile 0.20.
DEFAULT_TARGET = dict(thin=(0.003, 1.0), thin_log=True, blur=(0.0, 2.0), xtalk=(0.0, 0.05),
                      illum=(0.0, 0.25), gain=(0.5, 2.0), offset=(100.0, 600.0), read=(2.0, 15.0))
