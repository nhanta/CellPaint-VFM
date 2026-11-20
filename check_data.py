"""Check that every MoA-subset field has its 3 channel TIFFs on disk."""
import sys
from pathlib import Path

from cpvfm.data import CHANNELS, load_metadata

root = Path(sys.argv[1])
meta = load_metadata(root)
missing = [p for c in CHANNELS for p in meta[f"path_{c}"] if not Path(p).exists()]
trt = meta[~meta.is_control]
print(f"fields: {len(meta)} ({meta.is_control.sum()} DMSO) | plates: {meta.plate.nunique()} "
      f"| batches: {meta.batch.nunique()}")
print(f"treatments: {trt.groupby(['compound', 'concentration']).ngroups} | "
      f"compounds: {trt.compound.nunique()} | MoAs: {trt.moa.nunique()}")
print(f"missing files: {len(missing)}")
for p in missing[:10]:
    print("  ", p)
sys.exit(1 if missing else 0)
