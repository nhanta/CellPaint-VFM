"""Which compounds do the 96 randomly chosen JUMP fields per plate cover?
Reproduces the field selection of finetune_jump.build_cache (data seed 0) and counts the wells,
compounds and DMSO fields that the 768 fields come from."""
import sys
from collections import Counter

import pandas as pd

from cpvfm import jump

SEED, N_PLATES, PER_PLATE = 0, 8, 96
META = sys.argv[1] if len(sys.argv) > 1 else None  # optional JUMP-Target-1_compound_metadata.tsv

pm = jump.platemap("compound")
names = {}
if META:
    m = pd.read_csv(META, sep="\t")
    names = dict(zip(m.broad_sample, m.pert_iname))
well2cpd = dict(zip(pm.well, pm.broad_sample if "broad_sample" in pm else pm.iloc[:, 1]))
dmso = set(pm.loc[pm.is_dmso, "well"])
plates = jump.plates("compound")[:N_PLATES]
total = Counter()
for pi, plate in enumerate(plates):
    fl = jump.fields(plate)
    pick = fl.sample(PER_PLATE, random_state=SEED + pi)
    wells = pick.well.tolist()
    cpds = [("DMSO" if w in dmso else names.get(well2cpd.get(w), well2cpd.get(w))) for w in wells]
    c = Counter(cpds)
    total.update(cpds)
    print(f"{plate}: {len(fl)} fields on plate, picked {len(pick)} from {len(set(wells))} wells, "
          f"{len([k for k in c if k != 'DMSO'])} distinct compounds, DMSO fields {c.get('DMSO', 0)}, "
          f"max fields of one compound {max(v for k, v in c.items() if k != 'DMSO')}")
n_cpd = len([k for k in total if k != "DMSO"])
print(f"\nall 8 plates: {sum(total.values())} fields, {n_cpd} distinct compounds of 303, "
      f"DMSO fields {total.get('DMSO', 0)}, most frequent compound: {max((v, k) for k, v in total.items() if k != 'DMSO')}")
