"""Correlation between a JUMP tile and its copy after Poisson thinning only (step 5), several plates.
Calibration and tile choice as in finetune_jump.py: gain from DNA on 8 DMSO site-1 fields,
offset = median 0.1th percentile, tiles = 6 brightest (DNA) of 18 random 256x256 positions per field."""
import sys, json
sys.path.insert(0, ".")
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from cpvfm import jump
from cpvfm.physics import estimate_noise, physics_view

PLATES = ["BR00116991", "BR00116992", "BR00117008", "BR00117009",
          "BR00117011", "BR00117012", "BR00117013", "BR00117015"]
PS = (0.25, 0.05, 0.01, 0.003)
pm = jump.platemap("compound")
dmso = set(pm.loc[pm.is_dmso, "well"])
rng = np.random.default_rng(0)
allr = {p: [] for p in PS}
out = {}
for plate in PLATES:
    fl = jump.fields(plate)
    cal = fl[fl.well.isin(dmso) & (fl.site == 1)].sample(8, random_state=0)
    pick = fl.sample(12, random_state=1)
    rows = list(cal.itertuples(index=False)) + list(pick.itertuples(index=False))
    with ThreadPoolExecutor(8) as ex:
        imgs = list(ex.map(lambda r: jump.read_field(r._asdict()), rows))
    ci, ti = imgs[:8], imgs[8:]
    g = float(np.median([estimate_noise(im[0])[0] for im in ci]))
    b = np.median([[np.percentile(im[c], 0.1) for c in range(5)] for im in ci], 0)
    S = ti[0].shape[-1]
    tiles = []
    for im in ti:
        c = [(rng.integers(0, S - 256), rng.integers(0, S - 256)) for _ in range(18)]
        c.sort(key=lambda yx: -im[0, yx[0]:yx[0] + 256, yx[1]:yx[1] + 256].mean())
        tiles += [im[:, y:y + 256, x:x + 256] for y, x in c[:6]]
    out[plate] = {"gain": round(g, 3)}
    for p in PS:
        T = dict(thin=(p, p), blur=(0, 0), xtalk=(0, 0), illum=(0, 0), gain=(1, 1), offset=(100, 100), read=(2, 2))
        R = []
        for t in tiles:
            v = physics_view(t, np.full(5, g), b, rng, T)
            R.append([np.corrcoef(t[c].astype(float).ravel(), v[c].ravel())[0, 1] for c in range(5)])
        R = np.array(R)
        allr[p].append(R)
        out[plate][str(p)] = np.round(np.median(R, 0), 3).tolist()
    print(plate, json.dumps(out[plate]), flush=True)
print("ALL plates (median over all single-channel tiles, then per channel median, p10)")
for p in PS:
    R = np.concatenate(allr[p])
    print(p, "median", round(float(np.median(R)), 3), "per channel", np.round(np.median(R, 0), 3).tolist(),
          "p10 per channel", np.round(np.percentile(R, 10, 0), 3).tolist(), "n", R.size)
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "results/thinning_correlation.json", "w"), indent=1)
