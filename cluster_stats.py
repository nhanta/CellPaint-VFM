"""Compound-level check of the paired comparisons quoted in the paper.

The exact McNemar test treats the treatments as independent, although the 103 treatments belong to 38 compounds.
For each comparison this script reports, next to the McNemar result,
  - the number of compounds that carry the discordant treatments,
  - an exact sign-flip test on compounds: for each compound d = (treatments only A predicts correctly) minus
    (treatments only B predicts correctly); under the null hypothesis the sign of each d is random,
  - a 95% interval of the accuracy difference from a bootstrap that resamples compounds.
Run: python cluster_stats.py   ->  results/cluster_stats.csv
"""
import glob, os, re
import numpy as np, pandas as pd
from scipy.stats import binomtest

R = "results/"
FZ = {}
for f in glob.glob(R + "**/*_pred.csv", recursive=True):
    f = f.replace("\\", "/")
    if "kaggle_step2" in f or "kaggle_step3" in f:
        continue
    m = re.match(r"(.+)__(.+)_(nsc|nscb)_pred\.csv", os.path.basename(f))
    FZ[(m[1], m[2], m[3])] = f
CA = "celldino_ca_perchannel_pct_t256"


def frozen(emb, norm):
    return lambda rule: FZ[(emb, norm, rule)]


def tuned(run, variant, norm):
    return lambda rule: f"{R}kaggle_step2/{run}/eval_{variant}/{CA}__{norm}_{rule}_pred.csv"


def load(path):
    x = pd.read_csv(path)
    return pd.Series((x.moa == x.pred).to_numpy(), index=pd.MultiIndex.from_frame(x[["compound", "concentration"]]))


def signflip_p(d):
    """Exact two-sided p of sum(d) when each non-zero d keeps or flips its sign with probability 1/2."""
    d = [int(v) for v in d if v != 0]
    if not d:
        return 1.0
    dist = {0: 1.0}
    for v in d:
        new = {}
        for s, p in dist.items():
            for t in (s + v, s - v):
                new[t] = new.get(t, 0.0) + p / 2
        dist = new
    obs = abs(sum(d))
    return float(sum(p for s, p in dist.items() if abs(s) >= obs))


def compare(question, name_a, a, name_b, b, rule, rng):
    A = load(a(rule)); B = load(b(rule)).reindex(A.index)
    comp = A.index.get_level_values(0)
    a_only = (A & ~B).to_numpy(); b_only = (~A & B).to_numpy()
    x, y = int(a_only.sum()), int(b_only.sum())
    p_mc = binomtest(x, x + y, 0.5).pvalue if x + y else 1.0
    d = pd.Series(a_only.astype(int) - b_only.astype(int)).groupby(comp.to_numpy()).sum()
    n_comp = int(((pd.Series(a_only | b_only).groupby(comp.to_numpy()).sum()) > 0).sum())
    p_sf = signflip_p(d.to_numpy())
    # bootstrap over compounds
    groups = [np.flatnonzero(comp == c) for c in pd.unique(comp)]
    Av, Bv = A.to_numpy(), B.to_numpy()
    diffs = []
    for _ in range(10000):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        diffs.append(100 * (Av[idx].mean() - Bv[idx].mean()))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(question=question, A=name_a, B=name_b, rule=rule.upper(), n=len(A), n_compounds=len(groups),
                acc_A=round(100 * A.mean(), 1), acc_B=round(100 * B.mean(), 1), A_only=x, B_only=y,
                p_mcnemar=round(p_mc, 4), compounds_discordant=n_comp, compounds_for_A=int((d > 0).sum()),
                compounds_for_B=int((d < 0).sum()), p_signflip_compound=round(p_sf, 4),
                ci_low=round(lo, 1), ci_high=round(hi, 1))


def main():
    rng = np.random.default_rng(0)
    rows = []
    add = lambda *a: rows.append(compare(*a, rng))
    for run in ("v2", "s1", "s2"):
        for rule in ("nsc", "nscb"):
            add("re-imaging vs frozen, raw", f"re-imaging {run}", tuned(run, "phys", "none"), "frozen CA", frozen(CA, "none"), rule)
            add("re-imaging vs standard augmentations, raw", f"re-imaging {run}", tuned(run, "phys", "none"), f"standard {run}", tuned(run, "std", "none"), rule)
            add("standard augmentations vs frozen, raw", f"standard {run}", tuned(run, "std", "none"), "frozen CA", frozen(CA, "none"), rule)
            add("re-imaging vs frozen, pooled TVN", f"re-imaging {run}", tuned(run, "phys", "tvn_pooled"), "frozen CA", frozen(CA, "tvn_pooled"), rule)
            add("frozen DINOv3 L/16 per channel vs re-imaging, raw", "DINOv3 L/16 per channel", frozen("dinov3_l_perchannel_pct_t256", "none"), f"re-imaging {run}", tuned(run, "phys", "none"), rule)
    embs = sorted({k[0] for k in FZ if k[0].endswith("pct_t256") or k[0].endswith("pct_t128")})
    for e in embs:
        for rule in ("nsc", "nscb"):
            add("pooled TVN vs raw", f"{e} [tvn_pooled]", frozen(e, "tvn_pooled"), f"{e} [none]", frozen(e, "none"), rule)
    for b in ("resnet50_in1k", "dinov2_s", "dinov2_b", "dinov2_l", "dinov3_s", "dinov3_b", "dinov3_l"):
        for norm in ("none", "tvn_pooled"):
            for rule in ("nsc", "nscb"):
                add(f"per-channel vs colour [{norm}]", f"{b} per channel", frozen(f"{b}_perchannel_pct_t256", norm), f"{b} colour", frozen(f"{b}_rgb_pct_t256", norm), rule)
    for c in (CA, "celldino_hpa_native_pct_t256", "celldino_cp_native_pct_t128", "openphenom_native_pct_t256"):
        for nat in ("dinov2_b_perchannel_pct_t256", "dinov3_l_perchannel_pct_t256"):
            for norm in ("none", "tvn_pooled"):
                for rule in ("nsc", "nscb"):
                    add(f"natural-image vs cell-specific [{norm}]", nat, frozen(nat, norm), c, frozen(c, norm), rule)
    for e in ("dinov2_b_rgb", "dinov2_b_perchannel", "celldino_ca_perchannel", "celldino_hpa_native", "openphenom_native"):
        for v in ("plate", "plate_sqrt"):
            for norm in ("none", "tvn_pooled"):
                for rule in ("nsc", "nscb"):
                    add(f"{v} scaling vs percentile [{norm}]", f"{e} {v}", frozen(f"{e}_{v}_t256", norm), f"{e} percentile", frozen(f"{e}_pct_t256", norm), rule)
    out = pd.DataFrame(rows)
    out.to_csv(R + "cluster_stats.csv", index=False)
    sig = out[out.p_mcnemar < 0.05]
    print(f"{len(out)} comparisons; McNemar p<0.05 in {len(sig)}; of these, compound sign-flip p<0.05 in {(sig.p_signflip_compound < 0.05).sum()}")
    lost = sig[sig.p_signflip_compound >= 0.05]
    print("\nsignificant by McNemar but not by the compound-level test:")
    print(lost[["question", "A", "B", "rule", "A_only", "B_only", "p_mcnemar", "compounds_for_A", "compounds_for_B", "p_signflip_compound", "ci_low", "ci_high"]].to_string(index=False))
    new = out[(out.p_mcnemar >= 0.05) & (out.p_signflip_compound < 0.05)]
    print("\nnot significant by McNemar but significant by the compound-level test:", len(new))
    if len(new):
        print(new[["question", "A", "B", "rule", "A_only", "B_only", "p_mcnemar", "compounds_for_A", "compounds_for_B", "p_signflip_compound"]].to_string(index=False))


if __name__ == "__main__":
    main()
