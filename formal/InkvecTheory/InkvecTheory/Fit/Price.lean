/-
Copyright (c) 2026 LogoLabs. Released under the Apache 2.0 licence (see LICENSE).
-/
import InkvecTheory.Naturality
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.MeasureTheory.Constructions.Polish.Basic
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Integral.Lebesgue.Countable

/-!
# When noise can buy detail

The fit keeps a piece when the misfit it removes, in nats, is worth more than its price. Two
facts say when that rule draws the picture and when it draws the noise.

* `noise_rarely_buys`: if the prices of everything the search may offer satisfy Kraft's
  inequality (`Σ exp(-price) ≤ 1`), then noise makes *any* of them beat the drawing that made
  the picture by `t` nats with probability at most `exp(-t)`, however many are offered, whatever
  they look like and whatever the noise is. No tuning is involved.
* `surplus_gain`, `surplus_pays_iff`: the guarantee is only as good as the claimed precision. If
  the points are really off by `r` times what they claim, `k` surplus numbers are expected to
  earn `k·r²/2` nats from noise alone, so at a price of `lam` per number surplus detail pays for
  itself exactly when `r² > 2·lam`.

At the shipped price (6.9 nats per number at 128 px) the second is `r > 3.7`. Points of an exact
picture are good to 0.012 px and those of a roughly rendered one to 0.07 px, a factor of 5.8, so
no single claim serves both: believing 0.012 everywhere makes a rough picture's outline
jagged, believing 0.07 everywhere makes a good one's coarse. That is why
`boundary_opt/doubt.rs` measures the doubt of every point on the picture at hand.

A curve has four numbers more than a line and costs only one more (`multimodel::PARAMS_CUBIC`),
so where a curve takes a line's place `4·r²/2` stands against a single `lam` and the threshold
falls to `r > 1.9`: the cheaper the curves, the more honest the doubts have to be.
-/

namespace Inkvec.Fit

open MeasureTheory ENNReal
open scoped RealInnerProductSpace

/-- **Noise rarely buys detail.** `truth` is the density of the picture given the drawing that
made it, `other i` given the `i`-th drawing the search may offer, `price i` what that one costs.
The chance that some offered drawing explains the picture so well that it wins by `t` nats after
paying its price is at most `exp (-t)`. -/
theorem noise_rarely_buys {Ω ι : Type*} [MeasurableSpace Ω] [Countable ι] (μ : Measure Ω)
    (truth : Ω → ℝ≥0∞) (other : ι → Ω → ℝ≥0∞) (hm : ∀ i, Measurable (other i))
    (hmass : ∀ i, ∫⁻ y, other i y ∂μ ≤ 1) (price : ι → ℝ)
    (hkraft : ∑' i, ENNReal.ofReal (Real.exp (-price i)) ≤ 1) (t : ℝ) :
    ∫⁻ y in {y | ∃ i, truth y * ENNReal.ofReal (Real.exp t) ≤
        ENNReal.ofReal (Real.exp (-price i)) * other i y}, truth y ∂μ ≤
      ENNReal.ofReal (Real.exp (-t)) := by
  set w : ι → ℝ≥0∞ := fun i => ENNReal.ofReal (Real.exp (-price i)) with hw
  have hmeas : Measurable fun y => ∑' i, w i * other i y :=
    Measurable.tsum fun i => (hm i).const_mul _
  have hinv : ENNReal.ofReal (Real.exp t) * ENNReal.ofReal (Real.exp (-t)) = 1 := by
    rw [← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add]; simp
  calc ∫⁻ y in {y | ∃ i, truth y * ENNReal.ofReal (Real.exp t) ≤ w i * other i y}, truth y ∂μ
      ≤ ∫⁻ y in {y | ∃ i, truth y * ENNReal.ofReal (Real.exp t) ≤ w i * other i y},
          ENNReal.ofReal (Real.exp (-t)) * ∑' i, w i * other i y ∂μ := by
        refine setLIntegral_mono (hmeas.const_mul _) fun y hy => ?_
        obtain ⟨i, hi⟩ := hy
        calc truth y = truth y * ENNReal.ofReal (Real.exp t) * ENNReal.ofReal (Real.exp (-t)) := by
              rw [mul_assoc, hinv, mul_one]
          _ ≤ (∑' i, w i * other i y) * ENNReal.ofReal (Real.exp (-t)) :=
              mul_le_mul_left (hi.trans (ENNReal.le_tsum (f := fun i => w i * other i y) i)) _
          _ = _ := mul_comm _ _
    _ ≤ ∫⁻ y, ENNReal.ofReal (Real.exp (-t)) * ∑' i, w i * other i y ∂μ :=
        setLIntegral_le_lintegral _ _
    _ = ENNReal.ofReal (Real.exp (-t)) * ∑' i, w i * ∫⁻ y, other i y ∂μ := by
        rw [lintegral_const_mul _ hmeas, lintegral_tsum fun i => ((hm i).const_mul _).aemeasurable]
        congr 2
        funext i
        exact lintegral_const_mul _ (hm i)
    _ ≤ ENNReal.ofReal (Real.exp (-t)) * 1 := by
        refine mul_le_mul_right ?_ _
        refine le_trans (ENNReal.tsum_le_tsum fun i => ?_) hkraft
        calc w i * ∫⁻ y, other i y ∂μ ≤ w i * 1 := mul_le_mul_right (hmass i) _
          _ = w i := mul_one _
    _ = _ := mul_one _

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  {ι : Type*} [Fintype ι] {Ω : Type*} [MeasurableSpace Ω]

/-- **What noise earns for surplus numbers.** The errors `ξ i` of the measurements are
uncorrelated with variance `r²`, in units of the claimed one. A family of drawings with `dim K`
surplus numbers is expected to absorb `r² · dim K` of the misfit. -/
theorem surplus_gain (P : Measure Ω) (K : Submodule ℝ E) (b : OrthonormalBasis ι ℝ E) (r : ℝ)
    (ξ : ι → Ω → ℝ) (hint : ∀ i j, Integrable (fun ω => ξ i ω * ξ j ω) P)
    (hvar : ∀ i, ∫ ω, ξ i ω * ξ i ω ∂P = r ^ 2)
    (hcov : ∀ i j, i ≠ j → ∫ ω, ξ i ω * ξ j ω ∂P = 0) :
    ∫ ω, ‖K.starProjection (∑ i, ξ i ω • b i)‖ ^ 2 ∂P = r ^ 2 * Module.finrank ℝ K := by
  have expand : ∀ ω, ‖K.starProjection (∑ i, ξ i ω • b i)‖ ^ 2 =
      ∑ i, ∑ j, ξ i ω * ξ j ω * ⟪K.starProjection (b i), K.starProjection (b j)⟫ := by
    intro ω
    rw [map_sum, ← real_inner_self_eq_norm_sq, sum_inner]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [inner_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [map_smul, map_smul, real_inner_smul_left, real_inner_smul_right]
    ring
  simp_rw [expand]
  rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ =>
    (hint i j).mul_const _]
  have inner_sum' : ∀ i, ∫ ω, ∑ j, ξ i ω * ξ j ω *
      ⟪K.starProjection (b i), K.starProjection (b j)⟫ ∂P =
      r ^ 2 * ‖K.starProjection (b i)‖ ^ 2 := by
    intro i
    rw [integral_finsetSum _ fun j _ => (hint i j).mul_const _, Finset.sum_eq_single i]
    · rw [integral_mul_const, hvar, real_inner_self_eq_norm_sq]
    · intro j _ hj
      rw [integral_mul_const, hcov i j (Ne.symm hj), zero_mul]
    · simp
  simp_rw [inner_sum']
  rw [← Finset.mul_sum, noise_absorbed]

/-- **How wrong a claimed precision may be.** At a price of `lam` nats per number, surplus
numbers are expected to earn more than they cost exactly when the errors are more than
`√(2·lam)` times what was claimed; how many numbers there are does not matter. -/
theorem surplus_pays_iff (P : Measure Ω) (K : Submodule ℝ E) (hK : 0 < Module.finrank ℝ K)
    (b : OrthonormalBasis ι ℝ E) (r lam : ℝ) (ξ : ι → Ω → ℝ)
    (hint : ∀ i j, Integrable (fun ω => ξ i ω * ξ j ω) P)
    (hvar : ∀ i, ∫ ω, ξ i ω * ξ i ω ∂P = r ^ 2)
    (hcov : ∀ i j, i ≠ j → ∫ ω, ξ i ω * ξ j ω ∂P = 0) :
    lam * Module.finrank ℝ K < 1 / 2 * ∫ ω, ‖K.starProjection (∑ i, ξ i ω • b i)‖ ^ 2 ∂P ↔
      2 * lam < r ^ 2 := by
  rw [surplus_gain P K b r ξ hint hvar hcov]
  have hK' : (0 : ℝ) < Module.finrank ℝ K := by exact_mod_cast hK
  constructor
  · intro h
    by_contra hc
    push Not at hc
    nlinarith
  · intro h
    nlinarith

end Inkvec.Fit
