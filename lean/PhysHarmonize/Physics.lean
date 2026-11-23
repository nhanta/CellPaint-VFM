import Mathlib

/-!
# Physical degradations that satisfy assumption A3 exactly

* Proposition 1: radiometric degradation (gain, offset, read noise) is exact for every photon count.
* Proposition 2: binomial thinning maps Poisson(r) photon counts to Poisson(p r) exactly.
* Proposition 3: first-order variance factor of the generalised Anscombe transform.
-/

open MeasureTheory ProbabilityTheory Real
open scoped NNReal Nat

namespace PhysHarmonize

/-! ## Proposition 1: exact radiometric degradation -/

/-- Conditional on `n` photoelectrons, a pixel value is Gaussian with mean `g n + b` and variance
`σ2` (read noise in the camera's units). The affine map `x ↦ (g'/g)(x - b) + b'`, followed by
independent Gaussian noise of variance `τ2`, gives the Gaussian law with mean `g' n + b'` and
variance `(g'/g)² σ2 + τ2`. The photon count `n` is untouched, so the result holds for any law of
`n` (Poisson or not) by mixing over `n`. -/
theorem radiometric_exact (g g' b b' n : ℝ) (σ2 τ2 : ℝ≥0) (hg : g ≠ 0) :
    ((gaussianReal (g * n + b) σ2).map (fun x => g' / g * (x - b) + b')) ∗ gaussianReal 0 τ2
      = gaussianReal (g' * n + b') (⟨(g' / g) ^ 2, sq_nonneg _⟩ * σ2 + τ2) := by
  have hcomp : (fun x : ℝ => g' / g * (x - b) + b')
      = (fun y => y + b') ∘ (fun y => g' / g * y) ∘ (fun y => y - b) := by
    ext x; simp
  rw [hcomp, ← Measure.map_map (by fun_prop) (by fun_prop),
    ← Measure.map_map (by fun_prop) (by fun_prop), gaussianReal_map_sub_const,
    gaussianReal_map_const_mul, gaussianReal_map_add_const, gaussianReal_conv_gaussianReal]
  congr 1
  field_simp
  ring

/-- Corollary of Proposition 1. A common target read noise `σs2` is reachable from a plate with
read noise `σ2` exactly when `(g'/g)² σ2 ≤ σs2`, i.e. when the target read noise expressed in
photoelectrons is at least the plate's. The added noise variance is `σs2 - (g'/g)² σ2`. -/
theorem radiometric_to_target (g g' b b' n : ℝ) (σ2 σs2 a2 : ℝ≥0) (hg : g ≠ 0)
    (ha : (a2 : ℝ) = (g' / g) ^ 2) (hle : a2 * σ2 ≤ σs2) :
    ((gaussianReal (g * n + b) σ2).map (fun x => g' / g * (x - b) + b'))
        ∗ gaussianReal 0 (σs2 - a2 * σ2)
      = gaussianReal (g' * n + b') σs2 := by
  have e : (⟨(g' / g) ^ 2, sq_nonneg _⟩ : ℝ≥0) = a2 := NNReal.eq ha.symm
  rw [radiometric_exact g g' b b' n σ2 _ hg, e, add_tsub_cancel_of_le hle]

/-! ## Proposition 2: Poisson thinning -/

/-- If `N` is Poisson with mean `r` and each photoelectron is kept independently with probability
`p`, the number kept is Poisson with mean `p r`: for every `k`,
`∑ₙ Po(r){n} · C(n,k) p^k (1-p)^(n-k) = Po(p r){k}`. This is an exact degradation of the photon
budget (exposure, lamp power) in the count domain. -/
theorem poisson_thinning (r p : ℝ) (k : ℕ) :
    HasSum (fun n : ℕ => exp (-r) * r ^ n / n ! * ((n.choose k : ℝ) * p ^ k * (1 - p) ^ (n - k)))
      (exp (-(p * r)) * (p * r) ^ k / k !) := by
  rw [← hasSum_nat_add_iff' k]
  have hz : ∑ i ∈ Finset.range k,
      exp (-r) * r ^ i / i ! * ((i.choose k : ℝ) * p ^ k * (1 - p) ^ (i - k)) = 0 := by
    apply Finset.sum_eq_zero
    intro i hi
    rw [Nat.choose_eq_zero_of_lt (Finset.mem_range.mp hi)]
    simp
  rw [hz, sub_zero]
  have hterm : ∀ m : ℕ,
      exp (-r) * r ^ (m + k) / (m + k)! * (((m + k).choose k : ℝ) * p ^ k * (1 - p) ^ (m + k - k))
        = exp (-r) * (p * r) ^ k / k ! * (((1 - p) * r) ^ m / m !) := by
    intro m
    have hf : ((m + k).choose k : ℝ) * (m ! : ℝ) * (k ! : ℝ) = ((m + k)! : ℝ) := by
      exact_mod_cast Nat.add_choose_mul_factorial_mul_factorial m k
    rw [Nat.add_sub_cancel, ← hf, mul_pow, mul_pow, pow_add]
    have hm : (m ! : ℝ) ≠ 0 := by positivity
    have hk : (k ! : ℝ) ≠ 0 := by positivity
    have hc : ((m + k).choose k : ℝ) ≠ 0 := by
      have : 0 < (m + k).choose k := Nat.choose_pos (Nat.le_add_left k m)
      positivity
    field_simp
  simp_rw [hterm]
  convert (NormedSpace.expSeries_div_hasSum_exp ((1 - p) * r)).mul_left
    (exp (-r) * (p * r) ^ k / k !) using 1
  rw [← exp_eq_exp_ℝ, show -(p * r) = -r + (1 - p) * r by ring, exp_add]
  ring

/-! ## Proposition 3: generalised Anscombe transform, first-order variance -/

/-- The generalised Anscombe transform `A(x) = (2/α) √(α x + 3/8 α² + σ² - α μ)` has derivative
`1 / √(α x + 3/8 α² + σ² - α μ)` wherever the argument is positive. -/
theorem gat_hasDerivAt (α μ σ x : ℝ) (hα : α ≠ 0) (hu : 0 < α * x + 3 / 8 * α ^ 2 + σ ^ 2 - α * μ) :
    HasDerivAt (fun y => 2 / α * √(α * y + 3 / 8 * α ^ 2 + σ ^ 2 - α * μ))
      (1 / √(α * x + 3 / 8 * α ^ 2 + σ ^ 2 - α * μ)) x := by
  have h1 : HasDerivAt (fun y => α * y + 3 / 8 * α ^ 2 + σ ^ 2 - α * μ) α x := by
    have := (hasDerivAt_id x).const_mul α
    simpa using ((this.add_const (3 / 8 * α ^ 2)).add_const (σ ^ 2)).sub_const (α * μ)
  have h2 := (h1.sqrt hu.ne').const_mul (2 / α)
  convert h2 using 1
  have hs : 0 < √(α * x + 3 / 8 * α ^ 2 + σ ^ 2 - α * μ) := Real.sqrt_pos.mpr hu
  field_simp

/-- With `v = α (x - μ) + σ²` the Poisson-Gaussian variance at mean `x` and `u = v + 3/8 α²` the
argument of the square root, the first-order variance after the transform is `A'(x)² v = v / u`.
It lies in `[1 - 3α²/(8v), 1)`, so it tends to one as the signal grows. -/
theorem gat_first_order (α v : ℝ) (hα : α ≠ 0) (hv : 0 < v) :
    (1 / √(v + 3 / 8 * α ^ 2)) ^ 2 * v = v / (v + 3 / 8 * α ^ 2) ∧
      v / (v + 3 / 8 * α ^ 2) < 1 ∧
      1 - 3 * α ^ 2 / (8 * v) ≤ v / (v + 3 / 8 * α ^ 2) := by
  have ha : 0 < α ^ 2 := by positivity
  have hu : 0 < v + 3 / 8 * α ^ 2 := by linarith
  refine ⟨?_, ?_, ?_⟩
  · rw [div_pow, Real.sq_sqrt hu.le]
    field_simp
  · rw [div_lt_one hu]
    linarith
  · rw [sub_le_iff_le_add, div_add_div _ _ hu.ne' (by positivity), le_div_iff₀ (by positivity)]
    nlinarith [mul_pos hv ha, mul_pos (mul_pos hv ha) ha]

end PhysHarmonize
