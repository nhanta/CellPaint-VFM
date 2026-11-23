import Mathlib

/-!
# Physics-consistent harmonisation of microscopy images (finite setting)

All spaces are finite types. A digital image with `n` pixels and 16-bit values is an element of a
finite set, so the finite setting covers every recorded image exactly.

* `S`  treatments (or MoA classes),
* `Θ`  plates, each with its own imaging parameters,
* `X`  recorded images,
* `R`  biological states (finite here; the same argument holds for general measures),
* `A`  actions of a decision rule.

`Q θ` is the law of the recorded image on plate `θ` given the treatment, `D θ` is the degradation
channel applied to images of plate `θ`, and `Qs` is the law at the common target parameters.
-/

open Finset

set_option linter.unusedSectionVars false

namespace PhysHarmonize

/-- Markov kernel between finite types: nonnegative entries and unit row sums. -/
structure MKernel (α β : Type*) [Fintype β] where
  k : α → β → ℝ
  nonneg : ∀ a b, 0 ≤ k a b
  sum_one : ∀ a, ∑ b, k a b = 1

variable {S X Θ R A Z : Type*} [Fintype S] [Fintype X] [Fintype Θ] [Fintype R] [Fintype A]

/-- Law of the degraded image `X* = D θ (X)` on plate `θ` given treatment `s`. -/
def pushLaw (Q : Θ → MKernel S X) (D : Θ → MKernel X X) (θ : Θ) (s : S) (x' : X) : ℝ :=
  ∑ x, (Q θ).k s x * (D θ).k x x'

/-- Assumption A3 (physics-consistent degradation): on every plate the degraded image has the
law of an image recorded at the common target parameters. -/
def Consistent (Q : Θ → MKernel S X) (D : Θ → MKernel X X) (Qs : MKernel S X) : Prop :=
  ∀ θ s x', pushLaw Q D θ s x' = Qs.k s x'

/-! ## Lemma 1: assumption A3 follows from the image formation model by linearity -/

/-- If the degradation maps the image law of every biological state `r` on plate `θ` to the
target law of `r` (`hF`), and the biological state given the treatment does not depend on the plate
(`p`), then A3 holds for the treatment-level laws. -/
theorem consistent_of_mixture (F : Θ → MKernel R X) (Fs : MKernel R X) (p : MKernel S R)
    (D : Θ → MKernel X X)
    (hF : ∀ θ r x', ∑ x, (F θ).k r x * (D θ).k x x' = Fs.k r x') (θ : Θ) (s : S) (x' : X) :
    ∑ x, (∑ r, p.k s r * (F θ).k r x) * (D θ).k x x' = ∑ r, p.k s r * Fs.k r x' := by
  simp_rw [Finset.sum_mul, mul_assoc]
  rw [Finset.sum_comm]
  simp_rw [← Finset.mul_sum, hF]

/-! ## Theorem 1: exact harmonisation -/

/-- Theorem 1(a). Under A3 the law of the degraded image given the treatment is the same on
every plate. -/
theorem law_plate_free {Q : Θ → MKernel S X} {D : Θ → MKernel X X} {Qs : MKernel S X}
    (h : Consistent Q D Qs) (θ₁ θ₂ : Θ) (s : S) (x' : X) :
    pushLaw Q D θ₁ s x' = pushLaw Q D θ₂ s x' := by
  rw [h, h]

/-- Expected profile of an encoder `f` on plate `θ` for treatment `s`. -/
def meanProfile {E : Type*} [AddCommGroup E] [Module ℝ E]
    (Q : Θ → MKernel S X) (D : Θ → MKernel X X) (f : X → E) (θ : Θ) (s : S) : E :=
  ∑ x', pushLaw Q D θ s x' • f x'

/-- Theorem 1(b). Under A3 the expected profile of any encoder does not depend on the plate, so
every distance between expected treatment profiles is free of imaging conditions. -/
theorem meanProfile_plate_free {E : Type*} [AddCommGroup E] [Module ℝ E]
    {Q : Θ → MKernel S X} {D : Θ → MKernel X X} {Qs : MKernel S X}
    (h : Consistent Q D Qs) (f : X → E) (θ₁ θ₂ : Θ) (s : S) :
    meanProfile Q D f θ₁ s = meanProfile Q D f θ₂ s := by
  unfold meanProfile
  simp_rw [h θ₁ s, h θ₂ s]

/-- Joint mass of (plate, treatment, profile value) when `(s, θ)` has weight `π s θ`. -/
def joint [DecidableEq Z] (Q : Θ → MKernel S X) (D : Θ → MKernel X X) (f : X → Z)
    (π : S → Θ → ℝ) (θ : Θ) (s : S) (z : Z) : ℝ :=
  π s θ * ∑ x' ∈ univ.filter (fun x' => f x' = z), pushLaw Q D θ s x'

/-- Theorem 1(c). Under A3 the profile `f(X*)` and the plate are conditionally independent
given the treatment, for any design weights `π`:
`P(θ, s, z) · P(s) = P(θ, s) · P(s, z)`. -/
theorem cond_indep [DecidableEq Z] {Q : Θ → MKernel S X} {D : Θ → MKernel X X}
    {Qs : MKernel S X} (h : Consistent Q D Qs) (f : X → Z) (π : S → Θ → ℝ)
    (θ : Θ) (s : S) (z : Z) :
    joint Q D f π θ s z * (∑ θ', π s θ') = π s θ * ∑ θ', joint Q D f π θ' s z := by
  unfold joint
  have hc : ∀ θ', ∑ x' ∈ univ.filter (fun x' => f x' = z), pushLaw Q D θ' s x'
      = ∑ x' ∈ univ.filter (fun x' => f x' = z), Qs.k s x' := fun θ' => by simp_rw [h θ' s]
  simp_rw [hc]
  rw [← Finset.sum_mul]
  ring

/-! ## Theorem 2: stability when A3 holds only approximately -/

/-- Theorem 2. If the degraded law on plate `θ` is within total variation (ℓ¹) distance `ε` of the
target law, then the expectation of any statistic bounded by `B` differs by at most `B ε`. -/
theorem approx_stability {Q : Θ → MKernel S X} {D : Θ → MKernel X X} (Qs : MKernel S X)
    (φ : X → ℝ) (B : ℝ) (hφ : ∀ x, |φ x| ≤ B) (θ : Θ) (s : S) (ε : ℝ)
    (hε : ∑ x', |pushLaw Q D θ s x' - Qs.k s x'| ≤ ε) (hB : 0 ≤ B) :
    |∑ x', pushLaw Q D θ s x' * φ x' - ∑ x', Qs.k s x' * φ x'| ≤ B * ε := by
  rw [← Finset.sum_sub_distrib]
  calc |∑ x', (pushLaw Q D θ s x' * φ x' - Qs.k s x' * φ x')|
      ≤ ∑ x', |pushLaw Q D θ s x' * φ x' - Qs.k s x' * φ x'| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ x', |pushLaw Q D θ s x' - Qs.k s x'| * |φ x'| := by
        congr 1; ext x'; rw [← sub_mul, abs_mul]
    _ ≤ ∑ x', |pushLaw Q D θ s x' - Qs.k s x'| * B := by
        apply Finset.sum_le_sum; intro x' _
        exact mul_le_mul_of_nonneg_left (hφ x') (abs_nonneg _)
    _ = B * ∑ x', |pushLaw Q D θ s x' - Qs.k s x'| := by rw [← Finset.sum_mul, mul_comm]
    _ ≤ B * ε := mul_le_mul_of_nonneg_left hε hB

/-! ## Theorem 3: the price of harmonisation (Blackwell garbling) -/

/-- Compose the degradation with a decision rule that reads degraded images. -/
def compose (D : MKernel X X) (δ : MKernel X A) : MKernel X A where
  k x a := ∑ x', D.k x x' * δ.k x' a
  nonneg x a := Finset.sum_nonneg (fun x' _ => mul_nonneg (D.nonneg x x') (δ.nonneg x' a))
  sum_one x := by
    rw [Finset.sum_comm]
    simp_rw [← Finset.mul_sum, δ.sum_one, mul_one, D.sum_one]

/-- Bayes risk of a rule `δ` that reads the raw image on plate `θ`. -/
def riskRaw (Q : Θ → MKernel S X) (π : S → ℝ) (ℓ : S → A → ℝ) (δ : MKernel X A) (θ : Θ) : ℝ :=
  ∑ s, π s * ∑ x, (Q θ).k s x * ∑ a, δ.k x a * ℓ s a

/-- Risk of a rule `δ` that reads the degraded image on plate `θ`. -/
def riskDeg (Q : Θ → MKernel S X) (D : Θ → MKernel X X) (π : S → ℝ) (ℓ : S → A → ℝ)
    (δ : MKernel X A) (θ : Θ) : ℝ :=
  ∑ s, π s * ∑ x', pushLaw Q D θ s x' * ∑ a, δ.k x' a * ℓ s a

/-- Theorem 3. Every rule on the degraded image is matched, with the same risk, by a rule on the
raw image. Hence the minimum risk from raw images is at most the minimum risk from degraded
images: harmonisation never adds information, it only removes plate dependence. -/
theorem blackwell (Q : Θ → MKernel S X) (D : Θ → MKernel X X) (π : S → ℝ) (ℓ : S → A → ℝ)
    (δ : MKernel X A) (θ : Θ) :
    riskRaw Q π ℓ (compose (D θ) δ) θ = riskDeg Q D π ℓ δ θ := by
  unfold riskRaw riskDeg pushLaw compose
  congr 1; ext s; congr 1
  simp only [Finset.sum_mul, Finset.mul_sum, mul_assoc]
  rw [Finset.sum_comm]
  conv_lhs => enter [2, a]; rw [Finset.sum_comm]
  exact Finset.sum_comm

/-! ## Theorem 4: averaging over the physics augmentation does not increase a convex risk -/

/-- Prediction averaged over the degradation channel (test-time augmentation). -/
def avgPred {E : Type*} [AddCommGroup E] [Module ℝ E] (K : MKernel X X) (h : X → E) (x : X) : E :=
  ∑ x', K.k x x' • h x'

/-- Theorem 4. For a loss convex in the prediction, the averaged predictor on raw images has risk
at most the risk of the single predictor on degraded images. Under A3 the right-hand side equals
the risk at the common target parameters and is the same on every plate. -/
theorem jensen_aug {E : Type*} [AddCommGroup E] [Module ℝ E]
    (Q : Θ → MKernel S X) (D : Θ → MKernel X X) (π : S → ℝ) (hπ : ∀ s, 0 ≤ π s)
    (ℓ : S → E → ℝ) (hconv : ∀ s, ConvexOn ℝ Set.univ (ℓ s)) (h : X → E) (θ : Θ) :
    ∑ s, π s * ∑ x, (Q θ).k s x * ℓ s (avgPred (D θ) h x)
      ≤ ∑ s, π s * ∑ x', pushLaw Q D θ s x' * ℓ s (h x') := by
  apply Finset.sum_le_sum; intro s _
  apply mul_le_mul_of_nonneg_left _ (hπ s)
  have key : ∀ x, ℓ s (avgPred (D θ) h x) ≤ ∑ x', (D θ).k x x' * ℓ s (h x') := by
    intro x
    have := (hconv s).map_sum_le (t := univ) (w := fun x' => (D θ).k x x') (p := h)
      (fun x' _ => (D θ).nonneg x x') ((D θ).sum_one x) (fun x' _ => Set.mem_univ _)
    simpa [avgPred, smul_eq_mul] using this
  calc ∑ x, (Q θ).k s x * ℓ s (avgPred (D θ) h x)
      ≤ ∑ x, (Q θ).k s x * ∑ x', (D θ).k x x' * ℓ s (h x') := by
        apply Finset.sum_le_sum; intro x _
        exact mul_le_mul_of_nonneg_left (key x) ((Q θ).nonneg s x)
    _ = ∑ x', pushLaw Q D θ s x' * ℓ s (h x') := by
        unfold pushLaw
        simp only [Finset.sum_mul, Finset.mul_sum, mul_assoc]
        rw [Finset.sum_comm]

/-! ## Theorem 5: scale invariance destroys absolute intensity -/

/-- Theorem 5, general form. If a representation `f` is invariant to a transformation `T`
(`f (T x) = f x`), then no classifier reading `f` assigns different classes to `x` and `T x`.
Instances: `T` = multiplication of the whole image by a positive constant (per-image percentile
normalisation, brightness augmentation), or multiplication of each channel by its own constant
(colour jitter, which changes the ratios between stains). -/
theorem invariant_confuses {V Z' S' : Type*} (f : V → Z') (T : V → V) (hT : ∀ x, f (T x) = f x)
    (g : Z' → S') (x : V) (s₁ s₂ : S') (hs : s₁ ≠ s₂) :
    g (f x) ≠ s₁ ∨ g (f (T x)) ≠ s₂ := by
  by_cases h1 : g (f x) = s₁
  · right
    rw [hT x, h1]
    exact hs
  · left
    exact h1

/-- Theorem 5(a). If a representation is invariant to positive rescaling of the image (per-image
percentile normalisation, brightness augmentation), then no classifier reading it can assign
different classes to an image `x` and to `2 • x`. -/
theorem scale_invariant_confuses {V Z' S' : Type*} [AddCommGroup V] [Module ℝ V]
    (f : V → Z') (hf : ∀ c : ℝ, 0 < c → ∀ x, f (c • x) = f x) (g : Z' → S')
    (x : V) (s₁ s₂ : S') (hs : s₁ ≠ s₂) :
    g (f x) ≠ s₁ ∨ g (f ((2 : ℝ) • x)) ≠ s₂ :=
  invariant_confuses f (fun y => (2 : ℝ) • y) (fun y => hf 2 (by norm_num) y) g x s₁ s₂ hs

/-- Channel-gain version: images with two channels `(DNA, other)`; multiplying the DNA channel by
two maps a 2N field to the intensities of a 4N field. A representation invariant to per-channel
gains cannot separate them. -/
theorem channel_gain_confuses {Z' S' : Type*} (f : ℝ × ℝ → Z')
    (hf : ∀ a b : ℝ, 0 < a → 0 < b → ∀ u v, f (a * u, b * v) = f (u, v)) (g : Z' → S')
    (u v : ℝ) (s₁ s₂ : S') (hs : s₁ ≠ s₂) :
    g (f (u, v)) ≠ s₁ ∨ g (f (2 * u, v)) ≠ s₂ := by
  have := invariant_confuses f (fun p => (2 * p.1, p.2))
    (fun p => by simpa using hf 2 1 (by norm_num) one_pos p.1 p.2) g (u, v) s₁ s₂ hs
  simpa using this

/-- Theorem 5(b). Weighted form. If `(x, s₁)` and `(2 • x, s₂)` carry probabilities `w₁, w₂`,
the error of any classifier reading a scale-invariant representation is at least `min w₁ w₂`. -/
theorem scale_invariant_error {V Z' S' : Type*} [AddCommGroup V] [Module ℝ V]
    (f : V → Z') (hf : ∀ c : ℝ, 0 < c → ∀ x, f (c • x) = f x) (g : Z' → S')
    (x : V) (s₁ s₂ : S') (hs : s₁ ≠ s₂) (w₁ w₂ : ℝ) (hw₁ : 0 ≤ w₁) (hw₂ : 0 ≤ w₂)
    [Decidable (g (f x) ≠ s₁)] [Decidable (g (f ((2 : ℝ) • x)) ≠ s₂)] :
    min w₁ w₂ ≤ (if g (f x) ≠ s₁ then w₁ else 0) + (if g (f ((2 : ℝ) • x)) ≠ s₂ then w₂ else 0) := by
  rcases scale_invariant_confuses f hf g x s₁ s₂ hs with h | h
  · have e : (if g (f x) ≠ s₁ then w₁ else 0) = w₁ := by simp [h]
    have : 0 ≤ (if g (f ((2 : ℝ) • x)) ≠ s₂ then w₂ else 0) := by split_ifs <;> linarith
    linarith [min_le_left w₁ w₂]
  · have e : (if g (f ((2 : ℝ) • x)) ≠ s₂ then w₂ else 0) = w₂ := by simp [h]
    have : 0 ≤ (if g (f x) ≠ s₁ then w₁ else 0) := by split_ifs <;> linarith
    linarith [min_le_right w₁ w₂]

/-- Theorem 5(c). The calibrated total intensity `L x / gain` (with `L` linear, e.g. the sum of
nuclear pixel values minus background) separates `x` from `2 • x` whenever `L x ≠ 0`. -/
theorem calibrated_separates {V : Type*} [AddCommGroup V] [Module ℝ V]
    (L : V →ₗ[ℝ] ℝ) (gain : ℝ) (hg : gain ≠ 0) (x : V) (hx : L x ≠ 0) :
    L ((2 : ℝ) • x) / gain ≠ L x / gain := by
  rw [L.map_smul, smul_eq_mul]
  intro h
  rw [div_left_inj₀ hg] at h
  apply hx; linarith

end PhysHarmonize
