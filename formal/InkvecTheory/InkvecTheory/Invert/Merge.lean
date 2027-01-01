/-
Copyright (c) 2026 LogoLabs. Released under the Apache 2.0 licence (see LICENSE).
-/
import InkvecTheory.Invert.Zone
import Mathlib.Algebra.Order.BigOperators.Ring.Finset

/-!
# A least and a most cost: fewer cells first, all of them after

A long calm stretch of outline crosses hundreds of pixels that all say the same. Areas add up
exactly, so neighbouring cells can be made one, with the sum of their areas and the sum of their
squared doubts, and the program runs over a few dozen cells instead. What does that leave of its
answer?

* `merged_le`: **any** drawing costs at most as much on merged cells as on all of them. So the
  cheapest drawing on merged cells is a *least* cost that no drawing gets under
  (`merged_never_dearer`), and what that same drawing pays on all cells is a *most*.
* `certified`: where the two are `ε` apart, the drawing found is within `ε` of the cheapest there
  is, by any other method. Nothing about the way the cells were merged has to be trusted.
* `merging_loses`: what lies between the two is, group by group, how *unevenly* the drawing's
  error is spread over the cells of the group. An error that is the same everywhere is never lost.
  So where the gap is, is where the cells have to be told apart again.

The fit runs on this: it merges cells where the outline is calm, searches on what is left, and
weighs the drawing it found on all cells, so every outline comes with both numbers. Its merged
cells also keep what their pixels say together of one smooth piece through them, which is the
second term of `merging_loses` for such pieces and brings the least cost closer to the most. That
part is tested, not proved: of a corner inside a merged cell the term says too much, and the fit
merges no cells that could hide a corner worth having.
-/

namespace Inkvec.Invert

open MeasureTheory Set
open scoped ENNReal

/-- What an area pays for being off, in nats: half its square over the squared doubt. -/
noncomputable def squares (a d : ℕ → ℝ) : Toll := fun i s =>
  ENNReal.ofReal ((s - a i) ^ 2 / d i / 2)

/-- The sum over group `k`, the cells from `e k` up to `e (k + 1)`. -/
noncomputable def group (e : ℕ → ℕ) (a : ℕ → ℝ) (k : ℕ) : ℝ :=
  ∑ i ∈ Finset.Ico (e k) (e (k + 1)), a i

lemma area_group {c : ℕ → ℝ} {e : ℕ → ℕ} (he : Monotone e) {g : ℝ → ℝ} (hg : Continuous g)
    (k : ℕ) : area (c ∘ e) g k = group e (area c g) k := by
  unfold area group
  rw [Function.comp, Function.comp, ← intervalIntegral.sum_integral_adjacent_intervals_Ico
    (he k.le_succ) fun i _ => hg.intervalIntegrable _ _]

/-- **A least cost.** Merging cells never makes a drawing dearer. -/
theorem merged_le {c : ℕ → ℝ} {e : ℕ → ℕ} (he : Monotone e) {g : ℝ → ℝ} (hg : Continuous g)
    (a : ℕ → ℝ) {d : ℕ → ℝ} (hd : ∀ i, 0 < d i) (m : ℕ) :
    misfit (squares (group e a) (group e d)) (c ∘ e) g 0 m ≤
      misfit (squares a d) c g (e 0) (e m) := by
  induction m with
  | zero => simp [misfit]
  | succ m ih =>
    have hs : misfit (squares a d) c g (e 0) (e (m + 1)) =
        misfit (squares a d) c g (e 0) (e m) + misfit (squares a d) c g (e m) (e (m + 1)) :=
      (Finset.sum_Ico_consecutive _ (he m.zero_le) (he m.le_succ)).symm
    have hm : misfit (squares (group e a) (group e d)) (c ∘ e) g 0 (m + 1) =
        misfit (squares (group e a) (group e d)) (c ∘ e) g 0 m +
          squares (group e a) (group e d) m (area (c ∘ e) g m) :=
      Finset.sum_Ico_succ_top m.zero_le _
    rw [hs, hm]
    refine add_le_add ih ?_
    unfold misfit squares
    rw [← ENNReal.ofReal_sum_of_nonneg fun i _ => by have := hd i; positivity, area_group he hg]
    refine ENNReal.ofReal_le_ofReal ?_
    rw [← Finset.sum_div]
    gcongr
    unfold group
    rw [← Finset.sum_sub_distrib]
    exact Finset.sq_sum_div_le_sum_sq_div _ _ fun i _ => hd i

variable {K : Type*}

/-- **The program on merged cells is never dearer than any drawing on all of them.** -/
theorem merged_never_dearer {𝓕 : K → Set (ℝ → ℝ)} {price : K → ℝ≥0∞} {c : ℕ → ℝ}
    (hc : Monotone c) (h0 : c 0 = 0) {e : ℕ → ℕ} (he : Monotone e) (he0 : e 0 = 0) (a : ℕ → ℝ)
    {d : ℕ → ℝ} (hd : ∀ i, 0 < d i) {g : ℝ → ℝ} (hg : Continuous g) {v : ℝ} {p : ℝ≥0∞}
    (h : Drawn 𝓕 price g v p) {m : ℕ} (hm : c (e m) ≤ v) (hv : v < c (e (m + 1))) :
    best (piece 𝓕 price (squares (group e a) (group e d)) (c ∘ e)) (m + 1) ≤
      p + misfit (squares a d) c g 0 (e m) := by
  refine (never_dearer _ (hc.comp he) (by simp [he0, h0]) h hm hv).trans ?_
  gcongr
  simpa [he0] using merged_le he hg a hd m

/-- **Certified.** A drawing `g₁` of price `p₁` whose cost on all cells is at most `ε` over what
the program finds on merged ones: no drawing at all is cheaper by more than `ε`. -/
theorem certified {𝓕 : K → Set (ℝ → ℝ)} {price : K → ℝ≥0∞} {c : ℕ → ℝ}
    (hc : Monotone c) (h0 : c 0 = 0) {e : ℕ → ℕ} (he : Monotone e) (he0 : e 0 = 0) (a : ℕ → ℝ)
    {d : ℕ → ℝ} (hd : ∀ i, 0 < d i) {m : ℕ} {g₁ : ℝ → ℝ} {p₁ ε : ℝ≥0∞}
    (hε : p₁ + misfit (squares a d) c g₁ 0 (e m) ≤
      best (piece 𝓕 price (squares (group e a) (group e d)) (c ∘ e)) (m + 1) + ε)
    {g : ℝ → ℝ} (hg : Continuous g) {v : ℝ} {p : ℝ≥0∞} (h : Drawn 𝓕 price g v p)
    (hm : c (e m) ≤ v) (hv : v < c (e (m + 1))) :
    p₁ + misfit (squares a d) c g₁ 0 (e m) ≤ p + misfit (squares a d) c g 0 (e m) + ε :=
  hε.trans (by gcongr; exact merged_never_dearer hc h0 he he0 a hd hg h hm hv)

/-- **What merging loses.** The error `r i` that a drawing leaves in cell `i`, squared over the
squared doubt and summed over a group, is what the group pays as one cell and, on top, how far the
cells' errors are from their shares of the whole error. -/
theorem merging_loses {ι : Type*} (s : Finset ι) (r : ι → ℝ) {d : ι → ℝ} (hd : ∀ i ∈ s, 0 < d i) :
    ∑ i ∈ s, r i ^ 2 / d i = (∑ i ∈ s, r i) ^ 2 / ∑ i ∈ s, d i +
      ∑ i ∈ s, (r i - d i * ((∑ j ∈ s, r j) / ∑ j ∈ s, d j)) ^ 2 / d i := by
  rcases s.eq_empty_or_nonempty with rfl | hs
  · simp
  have hD : 0 < ∑ i ∈ s, d i := Finset.sum_pos hd hs
  set μ := (∑ j ∈ s, r j) / ∑ j ∈ s, d j with hμ
  have h : ∀ i ∈ s, (r i - d i * μ) ^ 2 / d i = r i ^ 2 / d i - 2 * μ * r i + μ ^ 2 * d i :=
    fun i hi => by have := (hd i hi).ne'; field_simp; ring
  rw [Finset.sum_congr rfl h, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
    ← Finset.mul_sum, hμ]
  field_simp
  ring

end Inkvec.Invert
