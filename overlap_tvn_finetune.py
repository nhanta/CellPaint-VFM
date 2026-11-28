"""Do fine-tuning and pooled TVN correct the same treatments? Channel-adaptive Cell-DINO, percentile scaling."""
import pandas as pd
R = "results/"
F = "celldino_ca_perchannel_pct_t256__{}_{}_pred.csv"
def ok(path):
    x = pd.read_csv(path)
    return (x.moa == x.pred).set_axis(pd.MultiIndex.from_frame(x[["compound", "concentration"]]))
for rule in ("nsc", "nscb"):
    fr_raw = ok(R + "kaggle_step1/celldino/eval/" + F.format("none", rule))
    fr_tvn = ok(R + "kaggle_step1/celldino/eval/" + F.format("tvn_pooled", rule))
    n = len(fr_raw)
    print(f"\n=== {rule.upper()} ({n} treatments)  frozen raw {fr_raw.sum()} right, frozen TVN {fr_tvn.sum()} right")
    wrong = ~fr_raw
    fixed_tvn = set(fr_raw.index[wrong & fr_tvn])
    broken_tvn = set(fr_raw.index[fr_raw & ~fr_tvn])
    print(f"frozen raw wrong: {int(wrong.sum())}; TVN fixes {len(fixed_tvn)}, breaks {len(broken_tvn)}")
    for run in ("v2", "s1", "s2"):
        ft_raw = ok(R + f"kaggle_step2/{run}/eval_phys/" + F.format("none", rule)).reindex(fr_raw.index)
        ft_tvn = ok(R + f"kaggle_step2/{run}/eval_phys/" + F.format("tvn_pooled", rule)).reindex(fr_raw.index)
        fixed_ft = set(fr_raw.index[wrong & ft_raw])
        both = fixed_ft & fixed_tvn
        only_ft = fixed_ft - fixed_tvn
        # after TVN: what does fine-tuning add, and is it among treatments fine-tuning fixed on raw?
        add = set(fr_raw.index[~fr_tvn & ft_tvn]); lose = set(fr_raw.index[fr_tvn & ~ft_tvn])
        still_wrong_tvn = set(fr_raw.index[~fr_tvn])
        print(f"[{run}] fine-tuning (raw) fixes {len(fixed_ft)}: {len(both)} also fixed by TVN, {len(only_ft)} not fixed by TVN"
              f" | after TVN, frozen wrong {len(still_wrong_tvn)}; fine-tuned+TVN fixes {len(add)}, breaks {len(lose)}"
              f" | of the {len(only_ft)} only-FT fixes, right after FT+TVN: {sum(1 for k in only_ft if ft_tvn[k])}")
        if run == "v2":
            print("   only fixed by fine-tuning (not by TVN):", sorted(only_ft))
            print("   frozen still wrong after TVN:", sorted(still_wrong_tvn))
