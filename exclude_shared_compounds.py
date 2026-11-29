"""Raw-profile accuracy with and without the 5 BBBC021 compounds that also occur in JUMP-Target-1."""
import pandas as pd
from scipy.stats import binomtest

R = "results/"  # run from the project root
SHARED = {"anisomycin", "colchicine", "epothilone B", "PP-2", "simvastatin"}
F = "celldino_ca_perchannel_pct_t256__none_{}_pred.csv"
runs = {"frozen": R + "kaggle_step1/celldino/eval/"}
for r in ("v2", "s1", "s2"):
    runs[f"phys_{r}"] = R + f"kaggle_step2/{r}/eval_phys/"
    runs[f"std_{r}"] = R + f"kaggle_step2/{r}/eval_std/"


def load(d, rule):
    t = pd.read_csv(d + F.format(rule))
    t["ok"] = t.moa == t.pred
    return t.set_index(["compound", "concentration"])


for rule in ("nsc", "nscb"):
    fr = load(runs["frozen"], rule)
    keep = ~fr.index.get_level_values(0).isin(SHARED)
    print(f"\n== {rule.upper()}: {len(fr)} treatments, {int((~keep).sum())} from shared compounds, {int(keep.sum())} remain")
    print(f"  frozen: all {fr.ok.mean()*100:.1f}% | without shared {fr.ok[keep].mean()*100:.1f}%")
    for r in ("v2", "s1", "s2"):
        ph, sd = load(runs[f"phys_{r}"], rule), load(runs[f"std_{r}"], rule)
        assert ph.index.equals(fr.index) and sd.index.equals(fr.index)

        def mc(a, b, m):
            x, y = int((a[m] & ~b[m]).sum()), int((~a[m] & b[m]).sum())
            p = binomtest(x, x + y, 0.5).pvalue if x + y else 1.0
            return f"{x}:{y} p={p:.3f}"
        print(f"  run {r}: phys all {ph.ok.mean()*100:.1f}% -> without shared {ph.ok[keep].mean()*100:.1f}% | "
              f"phys vs frozen (without shared) {mc(ph.ok, fr.ok, keep)} | phys vs std (without shared) {mc(ph.ok, sd.ok, keep)} | "
              f"std without shared {sd.ok[keep].mean()*100:.1f}%")
