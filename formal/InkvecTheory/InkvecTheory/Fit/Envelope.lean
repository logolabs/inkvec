/-
Copyright (c) 2026 LogoLabs. Released under the Apache 2.0 licence (see LICENSE).
-/
import InkvecTheory.Coverage

/-!
# The highest and the lowest outline the pixels allow

A pixel is an average, so it bounds what was drawn from both sides. Take all outlines that bend
no more than `κ` and whose column means lie within `ε` of the picture's: how far apart can the
highest and the lowest of them be?

* `envelope`: nowhere more than `κ/4 + 4ε`. The line halfway is therefore within `κ/8 + 2ε` of
  the outline that was drawn, whichever it was.
* `no_method_below`: no method that sees only the means, however clever, gets below `κ/π²` for
  every outline, even from a picture without any error.

At a bend of 10 px radius (`κ = 1/10`) an exact picture places the outline to between 0.0101 and
0.0125 px, and no better. The engine's floor for a point's doubt (`doubt::FLOOR`, 0.012 px) was
found by measurement and lies there; `ε` is the colour a pixel leaves unexplained, as a share of
the colour step across the outline, which is the other term of the doubt.

The proof is a comparison argument: where the gap `h` between two outlines is widest it is flat,
it cannot close faster than its bend allows, and it cannot overshoot its own widest value on the
other side. If it were wider than `M/8` it would keep one sign for more than half a pixel to
both sides, and a pixel's mean could not vanish.
-/

namespace Inkvec.Fit

open Set MeasureTheory Filter Topology

variable {h h' : ℝ → ℝ} {M : ℝ}

/-- A function whose slope changes by at most `M` per unit stays above its tangent parabola. -/
lemma above_parabola (hd : ∀ x, HasDerivAt h (h' x) x)
    (hL : ∀ x y, |h' x - h' y| ≤ M * |x - y|) (x t : ℝ) :
    h x + h' x * t - M * t ^ 2 / 2 ≤ h (x + t) := by
  set g : ℝ → ℝ := fun s => h (x + s) - h x - h' x * s + M * s ^ 2 / 2 with hg
  have hgd : ∀ s, HasDerivAt g (h' (x + s) - h' x + M * s) s := by
    intro s
    have h1 : HasDerivAt (fun s => h (x + s)) (h' (x + s)) s := by
      simpa using (hd (x + s)).comp_const_add x s
    have h2 := (h1.sub_const (h x)).sub ((hasDerivAt_id s).const_mul (h' x))
    have h3 := h2.add (((hasDerivAt_pow 2 s).const_mul M).div_const 2)
    refine h3.congr_deriv ?_
    simp; ring
  have hg0 : g 0 = 0 := by simp [hg]
  have hcont : Continuous g := continuous_iff_continuousAt.2 fun s => (hgd s).continuousAt
  have key : 0 ≤ g t := by
    rcases le_total 0 t with ht | ht
    · have hm : MonotoneOn g (Ici 0) := by
        refine monotoneOn_of_deriv_nonneg (convex_Ici 0) hcont.continuousOn
          (fun s _ => (hgd s).differentiableAt.differentiableWithinAt) (fun s hs => ?_)
        rw [interior_Ici] at hs
        rw [(hgd s).deriv]
        have := neg_abs_le (h' (x + s) - h' x)
        have h4 := hL (x + s) x
        rw [show x + s - x = s by ring, abs_of_pos (show (0 : ℝ) < s from hs)] at h4
        linarith
      simpa [hg0] using hm (mem_Ici.2 le_rfl) (mem_Ici.2 ht) ht
    · have hm : AntitoneOn g (Iic 0) := by
        refine antitoneOn_of_deriv_nonpos (convex_Iic 0) hcont.continuousOn
          (fun s _ => (hgd s).differentiableAt.differentiableWithinAt) (fun s hs => ?_)
        rw [interior_Iic] at hs
        rw [(hgd s).deriv]
        have := le_abs_self (h' (x + s) - h' x)
        have h4 := hL (x + s) x
        rw [show x + s - x = s by ring, abs_of_neg (show s < (0 : ℝ) from hs)] at h4
        linarith
      simpa [hg0] using hm (mem_Iic.2 ht) (mem_Iic.2 le_rfl) ht
  simp only [hg] at key
  linarith

/-- … and below it. -/
lemma below_parabola (hd : ∀ x, HasDerivAt h (h' x) x)
    (hL : ∀ x y, |h' x - h' y| ≤ M * |x - y|) (x t : ℝ) :
    h (x + t) ≤ h x + h' x * t + M * t ^ 2 / 2 := by
  have := above_parabola (h := fun x => -h x) (h' := fun x => -h' x) (M := M)
    (fun x => (hd x).neg) (fun x y => by
      rw [show -h' x - -h' y = -(h' x - h' y) by ring, abs_neg]; exact hL x y) x t
  linarith

/-- Past the first half pixel the gap can close no faster than this, because it has to stay
above `-S` a pixel away. -/
lemma far_side (hd : ∀ x, HasDerivAt h (h' x) x)
    (hL : ∀ x y, |h' x - h' y| ≤ M * |x - y|) {x₀ : ℝ} (hlow : ∀ x, -h x₀ ≤ h x)
    (h0 : h' x₀ = 0) {q : ℝ} (hq0 : 0 ≤ q) (hq : q ≤ 1 / 2) :
    (h x₀ - M / 8) * (1 - 4 * q) - M * q / 2 + M * q ^ 2 / 2 ≤ h (x₀ + 1 / 2 + q) := by
  have hA : -h x₀ ≤ h (x₀ + 1 / 2 + q) + h' (x₀ + 1 / 2 + q) * (1 / 2 - q)
      + M * (1 / 2 - q) ^ 2 / 2 :=
    (hlow _).trans (below_parabola hd hL (x₀ + 1 / 2 + q) (1 / 2 - q))
  have hB := above_parabola hd hL x₀ (1 / 2)
  have hC := below_parabola hd hL (x₀ + 1 / 2 + q) (-q)
  rw [show x₀ + 1 / 2 + q + -q = x₀ + 1 / 2 by ring] at hC
  rw [h0] at hB
  have hBC := hB.trans hC
  have h1 := mul_le_mul_of_nonneg_left hA hq0
  have h2 := mul_le_mul_of_nonneg_left hBC (show (0 : ℝ) ≤ 1 / 2 - q by linarith)
  nlinarith

/-- The integral of a parabola about `x₀`, spelled out. -/
private lemma integral_poly (A B C p a b : ℝ) :
    ∫ x in a..b, (A + B * (x - p) + C * (x - p) ^ 2) =
      (A * (b - p) + B * (b - p) ^ 2 / 2 + C * (b - p) ^ 3 / 3) -
        (A * (a - p) + B * (a - p) ^ 2 / 2 + C * (a - p) ^ 3 / 3) := by
  have hder : ∀ x, HasDerivAt
      (fun x => A * (x - p) + B * (x - p) ^ 2 / 2 + C * (x - p) ^ 3 / 3)
      (A + B * (x - p) + C * (x - p) ^ 2) x := by
    intro x
    have h1 := (hasDerivAt_id x).sub_const p
    have := ((h1.const_mul A).add (((h1.pow 2).const_mul B).div_const 2)).add
      (((h1.pow 3).const_mul C).div_const 3)
    refine this.congr_deriv ?_
    simp; ring
  exact intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => hder x)
    (Continuous.intervalIntegrable (by fun_prop) _ _)

/-- The gap where it is widest, when the pixel reaches at least as far to the right of that
place as to the left. -/
lemma widest_right (hM : 0 ≤ M) (hd : ∀ x, HasDerivAt h (h' x) x)
    (hL : ∀ x y, |h' x - h' y| ≤ M * |x - y|) {x₀ a δ : ℝ} (hmax : ∀ x, |h x| ≤ h x₀)
    (ha0 : 0 ≤ a) (ha : a ≤ 1 / 2)
    (hmean : ∫ x in (x₀ - a)..(x₀ - a + 1), h x ≤ δ) (hδ : 0 ≤ δ) :
    h x₀ ≤ M / 8 + 2 * δ := by
  by_contra hcon
  push Not at hcon
  have hη : 0 ≤ h x₀ - M / 8 := by linarith
  have hcont : Continuous h := continuous_iff_continuousAt.2 fun s => (hd s).continuousAt
  have hlow : ∀ x, -h x₀ ≤ h x := fun x => (abs_le.1 (hmax x)).1
  have h0 : h' x₀ = 0 := by
    refine IsLocalMax.hasDerivAt_eq_zero (Eventually.of_forall fun x => ?_) (hd x₀)
    exact (abs_le.1 (hmax x)).2
  have hsplit : ∫ x in (x₀ - a)..(x₀ - a + 1), h x =
      (∫ x in (x₀ - a)..(x₀ + 1 / 2), h x) + ∫ x in (x₀ + 1 / 2)..(x₀ - a + 1), h x :=
    (intervalIntegral.integral_add_adjacent_intervals
      (hcont.intervalIntegrable _ _) (hcont.intervalIntegrable _ _)).symm
  have hnear : ∫ x in (x₀ - a)..(x₀ + 1 / 2), (h x₀ + 0 * (x - x₀) + -(M / 2) * (x - x₀) ^ 2) ≤
      ∫ x in (x₀ - a)..(x₀ + 1 / 2), h x := by
    refine intervalIntegral.integral_mono_on (by linarith)
      (Continuous.intervalIntegrable (by fun_prop) _ _) (hcont.intervalIntegrable _ _)
      (fun x _ => ?_)
    have := above_parabola hd hL x₀ (x - x₀)
    rw [h0, show x₀ + (x - x₀) = x by ring] at this
    linarith
  have hfar : ∫ x in (x₀ + 1 / 2)..(x₀ - a + 1),
      ((h x₀ - M / 8) + -(4 * (h x₀ - M / 8) + M / 2) * (x - (x₀ + 1 / 2)) +
        M / 2 * (x - (x₀ + 1 / 2)) ^ 2) ≤ ∫ x in (x₀ + 1 / 2)..(x₀ - a + 1), h x := by
    refine intervalIntegral.integral_mono_on (by linarith)
      (Continuous.intervalIntegrable (by fun_prop) _ _) (hcont.intervalIntegrable _ _)
      (fun x hx => ?_)
    have := far_side hd hL hlow h0 (q := x - (x₀ + 1 / 2)) (by linarith [hx.1])
      (by linarith [hx.2])
    rw [show x₀ + 1 / 2 + (x - (x₀ + 1 / 2)) = x by ring] at this
    linarith
  rw [integral_poly] at hnear hfar
  -- With `Q = 1/2 - a`, the two bounds add up to `η (1 - 2Q²) + M (1/2 - Q)(1 + 2Q - 2Q²)/6`.
  obtain ⟨Q, rfl⟩ : ∃ Q, a = 1 / 2 - Q := ⟨1 / 2 - a, by ring⟩
  have hQ0 : 0 ≤ Q := by linarith
  have hQ : Q ≤ 1 / 2 := by linarith
  have h1 : 0 ≤ (h x₀ - M / 8) * (1 / 2 - 2 * Q ^ 2) := mul_nonneg hη (by nlinarith)
  have h2 : 0 ≤ M * ((1 / 2 - Q) * (1 + 2 * Q - 2 * Q ^ 2)) :=
    mul_nonneg hM (mul_nonneg (by linarith) (by nlinarith))
  nlinarith

/-- **Where the gap between two outlines is widest.** If the slope of `h` changes by at most `M`
per pixel, `|h|` is nowhere larger than at `x₀`, and the mean of `h` over a pixel holding `x₀` is
at most `δ`, then `|h x₀| ≤ M/8 + 2δ`. -/
theorem widest_gap (hM : 0 ≤ M) (hd : ∀ x, HasDerivAt h (h' x) x)
    (hL : ∀ x y, |h' x - h' y| ≤ M * |x - y|) {x₀ c δ : ℝ} (hmax : ∀ x, |h x| ≤ |h x₀|)
    (hc : x₀ ∈ Icc c (c + 1)) (hmean : |∫ x in c..(c + 1), h x| ≤ δ) :
    |h x₀| ≤ M / 8 + 2 * δ := by
  have hδ : 0 ≤ δ := (abs_nonneg _).trans hmean
  -- It is enough to treat a positive widest value; the other sign is `-h`.
  have pos : ∀ (g g' : ℝ → ℝ), (∀ x, HasDerivAt g (g' x) x) →
      (∀ x y, |g' x - g' y| ≤ M * |x - y|) → (∀ x, |g x| ≤ g x₀) →
      |∫ x in c..(c + 1), g x| ≤ δ → g x₀ ≤ M / 8 + 2 * δ := by
    intro g g' hd hL hmax hmean
    rcases le_total (x₀ - c) (1 / 2) with hle | hle
    · refine widest_right hM hd hL hmax (a := x₀ - c) (by linarith [hc.1]) hle ?_ hδ
      rw [show x₀ - (x₀ - c) = c by ring]
      exact (le_abs_self _).trans hmean
    · -- the mirror image about `x₀`
      have hr := widest_right (h := fun x => g (2 * x₀ - x)) (h' := fun x => -g' (2 * x₀ - x))
        (x₀ := x₀) (a := c + 1 - x₀) (δ := δ) hM
        (fun x => by
          have h1 : HasDerivAt (fun x => 2 * x₀ - x) (-1) x := by
            simpa using (hasDerivAt_id x).const_sub (2 * x₀)
          simpa [Function.comp_def] using (hd (2 * x₀ - x)).comp x h1)
        (fun x y => by
          have := hL (2 * x₀ - y) (2 * x₀ - x)
          rw [show -g' (2 * x₀ - x) - -g' (2 * x₀ - y) = g' (2 * x₀ - y) - g' (2 * x₀ - x) by ring]
          rwa [show 2 * x₀ - y - (2 * x₀ - x) = x - y by ring] at this)
        (fun x => by simpa [show 2 * x₀ - x₀ = x₀ by ring] using hmax (2 * x₀ - x))
        (by linarith [hc.2]) (by linarith) ?_ hδ
      · simpa [show 2 * x₀ - x₀ = x₀ by ring] using hr
      · rw [intervalIntegral.integral_comp_sub_left (fun x => g x) (2 * x₀)]
        rw [show 2 * x₀ - (x₀ - (c + 1 - x₀) + 1) = c by ring,
          show 2 * x₀ - (x₀ - (c + 1 - x₀)) = c + 1 by ring]
        exact (le_abs_self _).trans hmean
  rcases le_total 0 (h x₀) with hs | hs
  · rw [abs_of_nonneg hs] at hmax ⊢
    exact pos h h' hd hL hmax hmean
  · rw [abs_of_nonpos hs] at hmax ⊢
    refine pos (fun x => -h x) (fun x => -h' x) (fun x => (hd x).neg) (fun x y => ?_)
      (fun x => by simpa using hmax x) ?_
    · rw [show -h' x - -h' y = -(h' x - h' y) by ring, abs_neg]; exact hL x y
    · rw [intervalIntegral.integral_neg, abs_neg]; exact hmean

/-- **The envelope.** Two outlines that bend no more than `κ`, whose pixel means are both within
`ε` of the picture's, are nowhere further apart than `κ/4 + 4ε`. (Closed outlines are periodic;
`N` is the number of columns after which they repeat.) -/
theorem envelope {f f' g g' : ℝ → ℝ} {κ ε : ℝ}
    (hf : ∀ x, HasDerivAt f (f' x) x) (hg : ∀ x, HasDerivAt g (g' x) x)
    (hfκ : ∀ x y, |f' x - f' y| ≤ κ * |x - y|) (hgκ : ∀ x y, |g' x - g' y| ≤ κ * |x - y|)
    (m : ℤ → ℝ) (hfm : ∀ i : ℤ, |(∫ x in (i : ℝ)..(i + 1), f x) - m i| ≤ ε)
    (hgm : ∀ i : ℤ, |(∫ x in (i : ℝ)..(i + 1), g x) - m i| ≤ ε)
    {N : ℕ} (hN : 0 < N) (hfN : Function.Periodic f N) (hgN : Function.Periodic g N) (x : ℝ) :
    |f x - g x| ≤ κ / 4 + 4 * ε := by
  have hfc : Continuous f := continuous_iff_continuousAt.2 fun s => (hf s).continuousAt
  have hgc : Continuous g := continuous_iff_continuousAt.2 fun s => (hg s).continuousAt
  have hκ : 0 ≤ κ := by
    have := (abs_nonneg _).trans (hfκ 1 0)
    simpa using this
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hper : Function.Periodic (fun x => |f x - g x|) N := fun x => by
    simp only [hfN x, hgN x]
  obtain ⟨x₀, -, hx₀⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.2 hN'.le)
    ((hfc.sub hgc).abs.continuousOn (s := Icc (0 : ℝ) N))
  have hmax : ∀ y, |f y - g y| ≤ |f x₀ - g x₀| := by
    intro y
    obtain ⟨z, hz, hzy⟩ := hper.exists_mem_Ico₀ hN' y
    rw [hzy]
    exact hx₀ (Ico_subset_Icc_self hz)
  refine (hmax x).trans ?_
  have hcell : x₀ ∈ Icc ((⌊x₀⌋ : ℤ) : ℝ) ((⌊x₀⌋ : ℤ) + 1) :=
    ⟨Int.floor_le x₀, (Int.lt_floor_add_one x₀).le⟩
  have key := widest_gap (h := fun x => f x - g x) (h' := fun x => f' x - g' x) (M := 2 * κ)
    (δ := 2 * ε) (by linarith) (fun x => (hf x).sub (hg x)) (fun x y => by
      rw [show f' x - g' x - (f' y - g' y) = (f' x - f' y) - (g' x - g' y) by ring]
      calc |f' x - f' y - (g' x - g' y)| ≤ |f' x - f' y| + |g' x - g' y| := abs_sub _ _
        _ ≤ 2 * κ * |x - y| := by linarith [hfκ x y, hgκ x y]) hmax hcell (by
      rw [intervalIntegral.integral_sub (hfc.intervalIntegrable _ _) (hgc.intervalIntegrable _ _)]
      have h1 := abs_le.1 (hfm ⌊x₀⌋)
      have h2 := abs_le.1 (hgm ⌊x₀⌋)
      exact abs_le.2 ⟨by linarith [h1.1, h2.2], by linarith [h1.2, h2.1]⟩)
  linarith

/-- **No method can do better than `κ/π²`.** Whatever a method reads off the means of an exact
picture, for some outline that bends no more than `κ` its answer is off by at least that. -/
theorem no_method_below {κ : ℝ} (hκ : 0 ≤ κ) (read : (ℤ → ℝ) → ℝ) :
    ∃ f f' : ℝ → ℝ, (∀ x, HasDerivAt f (f' x) x) ∧ (∀ x y, |f' x - f' y| ≤ κ * |x - y|) ∧
      Function.Periodic f (2 : ℕ) ∧
      κ / Real.pi ^ 2 ≤ |read (fun i => ∫ x in (i : ℝ)..(i + 1), f x) - f 0| := by
  have hπ := Real.pi_pos
  -- the ripple `± κ/π² · cos (π x)`: a pixel's mean of it vanishes
  have ripple : ∀ s : ℝ, |s| = 1 → ∀ (f f' : ℝ → ℝ),
      f = (fun x => s * (κ / Real.pi ^ 2 * Real.cos (Real.pi * x))) →
      f' = (fun x => s * (-(κ / Real.pi) * Real.sin (Real.pi * x))) →
      (∀ x, HasDerivAt f (f' x) x) ∧ (∀ x y, |f' x - f' y| ≤ κ * |x - y|) ∧
      Function.Periodic f (2 : ℕ) ∧ (∀ i : ℤ, ∫ x in (i : ℝ)..(i + 1), f x = 0) ∧
      f 0 = s * (κ / Real.pi ^ 2) := by
    rintro s hs f f' rfl rfl
    refine ⟨fun x => ?_, fun x y => ?_, fun x => ?_, fun i => ?_, by simp⟩
    · have h1 : HasDerivAt (fun x => Real.pi * x) Real.pi x := by
        simpa using (hasDerivAt_id x).const_mul Real.pi
      have := ((h1.cos).const_mul (κ / Real.pi ^ 2)).const_mul s
      refine this.congr_deriv ?_
      field_simp
    · rw [← mul_sub, ← mul_sub, abs_mul, hs, one_mul, abs_mul, abs_neg,
        abs_of_nonneg (by positivity : 0 ≤ κ / Real.pi)]
      calc κ / Real.pi * |Real.sin (Real.pi * x) - Real.sin (Real.pi * y)|
          ≤ κ / Real.pi * |Real.pi * x - Real.pi * y| := by
            refine mul_le_mul_of_nonneg_left ?_ (by positivity)
            have := Real.lipschitzWith_sin.dist_le_mul (Real.pi * x) (Real.pi * y)
            simpa [Real.dist_eq] using this
        _ = κ * |x - y| := by
            rw [← mul_sub, abs_mul, abs_of_pos hπ]; field_simp
    · simp only [Nat.cast_ofNat]
      rw [show Real.pi * (x + 2) = Real.pi * x + 2 * Real.pi by ring, Real.cos_add_two_pi]
    · rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul,
        intervalIntegral.integral_comp_mul_left (fun x => Real.cos x) hπ.ne', integral_cos,
        show Real.pi * ((i : ℝ) + 1) = ((i + 1 : ℤ) : ℝ) * Real.pi by push_cast; ring,
        show Real.pi * (i : ℝ) = (i : ℝ) * Real.pi by ring, Real.sin_int_mul_pi,
        Real.sin_int_mul_pi]
      simp
  obtain ⟨u1, u2, u3, u4, u5⟩ := ripple 1 (by simp) _ _ rfl rfl
  obtain ⟨v1, v2, v3, v4, v5⟩ := ripple (-1) (by simp) _ _ rfl rfl
  set r := read (fun _ => 0) with hr
  rcases le_total 0 r with h | h
  · refine ⟨_, _, v1, v2, v3, ?_⟩
    simp only [v4, v5, ← hr]
    have : 0 ≤ κ / Real.pi ^ 2 := by positivity
    rw [abs_of_nonneg (by linarith)]; linarith
  · refine ⟨_, _, u1, u2, u3, ?_⟩
    simp only [u4, u5, ← hr]
    have : 0 ≤ κ / Real.pi ^ 2 := by positivity
    rw [abs_of_nonpos (by linarith)]; linarith

end Inkvec.Fit
