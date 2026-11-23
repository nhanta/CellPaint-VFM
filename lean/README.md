# Lean 4 formalisation (PhysHarmonize)

Machine-checked proofs of the results stated in the supplementary note of the manuscript
"Batch-effect correction for foundation-model cell profiling with an image formation model".
The project uses Lean 4 (`v4.36.0`, see `lean-toolchain`) and Mathlib (`v4.36.0`, see `lakefile.toml`).

## Build and check

```
# install elan (the Lean version manager) from https://github.com/leanprover/elan
lake exe cache get          # download the prebuilt Mathlib files
lake build                  # build PhysHarmonize
lake env lean Check.lean    # print the axioms used by every result
```

`Check.lean` runs `#print axioms` on each result. Every result depends only on `propext`,
`Classical.choice` and `Quot.sound`; a proof that used `sorry` would list `sorryAx`.
Last checked on 2026-11-23: `lake build` completed and all 17 results printed only these three axioms.

Both files import all of Mathlib, so loading them needs several GB of memory. On a machine with
little free memory, build the two modules one after the other:
`lake build PhysHarmonize.Harmonize`, then `lake build PhysHarmonize.Physics`.

## Correspondence with the supplementary note

| Supplementary note | Lean name | File |
|---|---|---|
| Proposition 1 (Poisson thinning) | `poisson_thinning` | `PhysHarmonize/Physics.lean` |
| Theorem 1 (no information is added) | `blackwell` | `PhysHarmonize/Harmonize.lean` |
| Theorem 2 (invariance and confusion) | `invariant_confuses`, `scale_invariant_confuses`, `channel_gain_confuses`, `scale_invariant_error` | `PhysHarmonize/Harmonize.lean` |
| Example after Theorem 2 (calibrated intensity separates `x` and `2x`) | `calibrated_separates` | `PhysHarmonize/Harmonize.lean` |
| Lemma 1 and Corollary 1 (affine invariance) | not formalised | |

The comments inside the `.lean` files and `scripts/mc_check.py` follow the numbering of an earlier,
longer version of the note: their Theorem 3 is Theorem 1 above, their Theorem 5 is Theorem 2 above,
and their Proposition 2 is Proposition 1 above.

The project also contains results from that earlier version that the manuscript no longer uses:
harmonisation by degradation (`consistent_of_mixture`, `radiometric_exact`, `radiometric_to_target`,
`law_plate_free`, `meanProfile_plate_free`, `cond_indep`, `approx_stability`), averaging over an
augmentation (`jensen_aug`) and the first-order variance of the generalised Anscombe transform
(`gat_hasDerivAt`, `gat_first_order`). They are kept because they are proved, but they are not part
of the claims of the manuscript.

## Monte Carlo check

`scripts/mc_check.py` (needs `numpy` and `scipy`) simulates the image formation model to check
that the Lean statements model the intended physics: Poisson thinning, radiometric degradation, and
the doubling example after Theorem 2.
