/-
Copyright (c) 2026 LogoLabs. Released under the Apache 2.0 licence (see LICENSE).
-/
import InkvecTheory.Deconvolution
import Mathlib.Tactic

/-!
# How much of the artist's drawing the zone gives back

The cheapest drawing in the zone is not the artist's drawing; it only costs no more. How far apart
can they be? Two drawings in one zone of half-width `e` leave areas at most `2 e` apart in every
cell. This file turns that into distances and says when a corner can be told at all.

* `lines_within`: two lines whose areas are `2 e` apart at most over `n` cells are no more than
  `2 e (1 + 2 t / (n - 1))` apart `t` cells further on.
* `corner_seen`: a line that fits the `n` cells before a corner cannot fit even the first cell
  after the corner's own if the outline turns by more than `8 e (1 + 2 / (n - 1))`. So such a
  corner is found in the very pixel that holds it.
* `corner_hidden`: a corner that turns by less than `4 e / (n + 1)` is not there to be found: one
  line passes through the zone from `n` cells before it to `n` cells after.
* `corner_placed`: the point where two fitting lines cross is as near the artist's corner as the
  areas are to the truth, a few times over: with exact 8-bit levels, a hundredth of a pixel.
* `cubics_within`: the same for smooth pieces. Where two cubics have two cells on either side they
  are at most `4/3` of the areas' difference apart, and at the end of a piece, where one side is
  missing, at most `16/3`.

In a picture of exact areas `e` is about `0.002` and a turn of one degree shows. In a plain render,
whose levels are off by about `0.05`, a turn below some thirty degrees cannot be pinned to its
pixel from single cells at all: there only the price can decide.
-/

namespace Inkvec.Invert

/-- **Beyond the cells that hold it, a line drifts slowly.** `d i = α + β i` is the difference of
two lines at the middle of cell `i`. If it is at most `B` at the first and the last of `n` cells,
it is at most `B (1 + 2 t / (n - 1))` a distance `t` past the last. -/
theorem lines_within {α β B t : ℝ} {n : ℕ} (hn : 2 ≤ n) (ht : 0 ≤ t) (h0 : |α| ≤ B)
    (h1 : |α + β * (n - 1)| ≤ B) :
    |α + β * (n - 1 + t)| ≤ B * (1 + 2 * t / (n - 1)) := by
  have hN : (0 : ℝ) < n - 1 := by
    have : (2 : ℝ) ≤ n := by exact_mod_cast hn
    linarith
  obtain ⟨a1, a2⟩ := abs_le.mp h0
  obtain ⟨b1, b2⟩ := abs_le.mp h1
  -- the drift is the line through its two ends
  have key : α + β * (n - 1 + t) =
      (α + β * (n - 1)) * (1 + t / (n - 1)) - α * (t / (n - 1)) := by
    field_simp
    ring
  have hr : 0 ≤ t / ((n : ℝ) - 1) := div_nonneg ht hN.le
  have e1 : B * (1 + 2 * t / (n - 1)) = B * (1 + t / (n - 1)) + B * (t / (n - 1)) := by ring
  rw [key, e1, abs_le]
  constructor <;> nlinarith

/-- **A corner that turns enough is found in its own pixel.** Before `p` the outline is one line
and after it another, turning by the slope `δ`; `p` lies in the cell that follows `n` cells of the
first. `d i` is how far some fitted line is from the first one at the middle of cell `i`, counted
from the first of the `n`. It leaves at most `2 e` in each of the `n` cells (`h0`, `h1`), and also
in the cell after the corner's own (`h2`), where the outline has moved off by `δ` times the way
from `p`. Then `δ` is at most `8 e (1 + 2 / (n - 1))`. -/
theorem corner_seen {α β δ e p : ℝ} {n : ℕ} (hn : 2 ≤ n) (hp : p ≤ n + 1)
    (h0 : |α| ≤ 2 * e) (h1 : |α + β * (n - 1)| ≤ 2 * e)
    (h2 : |α + β * (n - 1 + 2) - δ * (n + 3 / 2 - p)| ≤ 2 * e) :
    |δ| ≤ 8 * e * (1 + 2 / (n - 1)) := by
  have hN : (0 : ℝ) < n - 1 := by
    have : (2 : ℝ) ≤ n := by exact_mod_cast hn
    linarith
  have h3 := lines_within hn (by norm_num : (0 : ℝ) ≤ 2) h0 h1
  have hw : (1 : ℝ) / 2 ≤ n + 3 / 2 - p := by linarith
  have h4 : |δ| * (1 / 2) ≤ |δ * (n + 3 / 2 - p)| := by
    rw [abs_mul, abs_of_nonneg (by linarith : (0 : ℝ) ≤ n + 3 / 2 - p)]
    exact mul_le_mul_of_nonneg_left hw (abs_nonneg _)
  have h5 : |δ * (n + 3 / 2 - p)| ≤ 2 * e * (1 + 2 * 2 / (n - 1)) + 2 * e := by
    have : δ * (n + 3 / 2 - p) = (α + β * (n - 1 + 2)) -
      (α + β * (n - 1 + 2) - δ * (n + 3 / 2 - p)) := by ring
    rw [this]
    exact (abs_sub _ _).trans (add_le_add h3 h2)
  have e1 : 8 * e * (1 + 2 / (n - 1)) = 2 * (2 * e * (1 + 2 * 2 / (n - 1)) + 2 * e) := by ring
  rw [e1]
  linarith

/-- **A corner that turns too little is not in the picture.** Seen from the line halfway between
its two sides, an outline with a corner at `p` stands `δ/2 |x - p|` off. Over the cells whose
middles are at most `n + 1` from `p`, a single line stays within `e` of it if `δ (n + 1) ≤ 4 e`. -/
theorem corner_hidden {δ e p : ℝ} {n : ℕ} (hδ : 0 ≤ δ) (h : δ * (n + 1) ≤ 4 * e) :
    ∃ c, ∀ x, |x - p| ≤ n + 1 → |δ / 2 * |x - p| - c| ≤ e := by
  refine ⟨δ * (n + 1) / 4, fun x hx => abs_le.mpr ⟨?_, ?_⟩⟩
  · have : 0 ≤ δ / 2 * |x - p| := by positivity
    linarith
  · have : δ / 2 * |x - p| ≤ δ / 2 * (n + 1) := by gcongr
    linarith

/-- **The corner found is the artist's corner, nearly.** Two fitted lines are `l` and `r` away
from the artist's two at the artist's corner (`lines_within` bounds both) and their slopes off by
`l'` and `r'`. They cross at the distance `z` from it. -/
theorem corner_placed {δ l r l' r' z B : ℝ} (hl : |l| ≤ B) (hr : |r| ≤ B)
    (cross : l + l' * z = r + (δ + r') * z) (big : |l'| + |r'| < |δ|) :
    |z| ≤ 2 * B / (|δ| - |l'| - |r'|) := by
  have hpos : 0 < |δ| - |l'| - |r'| := by linarith
  rw [le_div_iff₀ hpos]
  have h1 : (δ + r' - l') * z = l - r := by linarith
  have h2 : |δ + r' - l'| * |z| ≤ 2 * B := by
    rw [← abs_mul, h1]
    exact (abs_sub _ _).trans (by linarith)
  have h3 : |δ| - |l'| - |r'| ≤ |δ + r' - l'| := by
    have a1 : |δ| ≤ |δ + r' - l'| + |l' - r'| := by
      have : δ = (δ + r' - l') + (l' - r') := by ring
      calc |δ| = |(δ + r' - l') + (l' - r')| := by rw [← this]
        _ ≤ _ := abs_add_le _ _
    have a2 : |l' - r'| ≤ |l'| + |r'| := abs_sub _ _
    linarith
  calc |z| * (|δ| - |l'| - |r'|) ≤ |z| * |δ + r' - l'| := by gcongr
    _ = |δ + r' - l'| * |z| := by ring
    _ ≤ 2 * B := h2

/-- **Two smooth pieces in one zone are close.** `cubic` is their difference, seen from a cut with
two cells on either side. If its area is at most `B` in each, it is at most `4/3 B` at the cut, and
at most `16/3 B` at the far end of the four cells. -/
theorem cubics_within {c₀ c₁ c₂ c₃ B : ℝ}
    (h : ∀ k ∈ ({-2, -1, 0, 1} : Set ℝ), |cellMean' (cubic c₀ c₁ c₂ c₃) k| ≤ B) :
    |cubic c₀ c₁ c₂ c₃ 0| ≤ 4 / 3 * B ∧ |cubic c₀ c₁ c₂ c₃ 2| ≤ 16 / 3 * B := by
  have h1 := abs_le.mp (h (-2) (by simp))
  have h2 := abs_le.mp (h (-1) (by simp))
  have h3 := abs_le.mp (h 0 (by simp))
  have h4 := abs_le.mp (h 1 (by simp))
  have mid := face_value_cubic c₀ c₁ c₂ c₃
  have far : cubic c₀ c₁ c₂ c₃ 2 = (25 * cellMean' (cubic c₀ c₁ c₂ c₃) 1 -
      23 * cellMean' (cubic c₀ c₁ c₂ c₃) 0 + 13 * cellMean' (cubic c₀ c₁ c₂ c₃) (-1) -
      3 * cellMean' (cubic c₀ c₁ c₂ c₃) (-2)) / 12 := by
    unfold cellMean'
    simp only [integral_cubic]
    unfold cubicPrim cubic
    ring
  constructor
  · rw [← mid, abs_le]
    constructor <;> linarith [h1.1, h1.2, h2.1, h2.2, h3.1, h3.2, h4.1, h4.2]
  · rw [far, abs_le]
    constructor <;> linarith [h1.1, h1.2, h2.1, h2.2, h3.1, h3.2, h4.1, h4.2]

end Inkvec.Invert
