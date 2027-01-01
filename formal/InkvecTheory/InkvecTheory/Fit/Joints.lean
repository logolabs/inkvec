/-
Copyright (c) 2026 LogoLabs. Released under the Apache 2.0 licence (see LICENSE).
-/
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Order.Floor.Ring
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Rat.Floor
import Mathlib.Tactic

/-!
# How much dearer than the artist's drawing ours can be

The dynamic program finds the cheapest drawing whose joints lie on measured points (whole
numbers here). The artist's joints lie anywhere, so the artist's drawing is not among those it
looks at. What does that cost?

* `joints_on_points`: at most one short piece per joint. Whatever the prices, as long as part of
  a piece costs no more than the piece, any drawing with `m` joints can be turned into one with
  its joints on the points, at most `2m + 1` pieces and at most `m` short pieces dearer. So the
  program's answer is never dearer than the artist's drawing plus one short piece per joint.
* `short_piece_needed`: that is the exact loss, not a loose bound. With a single corner midway
  between two points the cheapest drawing with joints on the points really has the extra piece.

The surplus this allows is the kind the engine shows: short pieces at corners. It is what the
pixel refit and the piece-changing stage, which move joints anywhere, are there to take back.
-/

namespace Inkvec.Fit

/-- `Cover cost a b n s`: `n` pieces with their joints on whole numbers lead from `a` to `b` and
cost `s` together. -/
inductive Cover (cost : ℝ → ℝ → ℝ) (a : ℤ) : ℤ → ℕ → ℝ → Prop
  | start : Cover cost a a 0 0
  | step {b c : ℤ} {n : ℕ} {s : ℝ} :
      Cover cost a b n s → b ≤ c → Cover cost a c (n + 1) (s + cost b c)

/-- **One short piece per joint.** `t 0 ≤ t 1 ≤ … ≤ t (m + 1)` are the ends and joints of any
drawing at all. Part of a piece costs no more than the piece (`sub`), a piece of no length costs
nothing, and between two neighbouring points some piece of price at most `q` always fits. -/
theorem joints_on_points (cost : ℝ → ℝ → ℝ) (q : ℝ) (none : ∀ a, cost a a = 0)
    (sub : ∀ a a' b' b, a ≤ a' → a' ≤ b' → b' ≤ b → cost a' b' ≤ cost a b)
    (short : ∀ a b, a ≤ b → b ≤ a + 1 → cost a b ≤ q)
    (t : ℕ → ℝ) (ht : Monotone t) (m : ℕ) (a b : ℤ) (ha : t 0 = a) (hb : t (m + 1) = b) :
    ∃ n s, Cover cost a b n s ∧ n ≤ 2 * m + 1 ∧
      s ≤ ∑ j ∈ Finset.range (m + 1), cost (t j) (t (j + 1)) + m * q := by
  have hpos : ∀ x y : ℝ, x ≤ y → 0 ≤ cost x y := fun x y hxy =>
    (none x).symm.le.trans (sub x x x y le_rfl le_rfl hxy)
  -- up to the point after the `k`-th joint
  have upto : ∀ k, ∃ n s, Cover cost a ⌈t k⌉ n s ∧ n ≤ 2 * k ∧
      s ≤ ∑ j ∈ Finset.range k, cost (t j) (t (j + 1)) + k * q := by
    intro k
    induction k with
    | zero =>
      refine ⟨0, 0, ?_, le_rfl, by simp⟩
      rw [ha, Int.ceil_intCast]
      exact Cover.start
    | succ k ih =>
      obtain ⟨n, s, hc, hn, hs⟩ := ih
      set c : ℤ := max ⌈t k⌉ ⌊t (k + 1)⌋ with hcdef
      have hkk : t k ≤ t (k + 1) := ht (Nat.le_succ k)
      have h1 : ⌈t k⌉ ≤ c := le_max_left _ _
      have h2 : c ≤ ⌈t (k + 1)⌉ :=
        max_le (Int.ceil_le_ceil hkk) (Int.floor_le_ceil _)
      refine ⟨n + 1 + 1, s + cost ⌈t k⌉ c + cost c ⌈t (k + 1)⌉, (hc.step h1).step h2,
        by omega, ?_⟩
      have long : cost ⌈t k⌉ c ≤ cost (t k) (t (k + 1)) := by
        rcases le_total ⌈t k⌉ ⌊t (k + 1)⌋ with h | h
        · rw [hcdef, max_eq_right h]
          exact sub _ _ _ _ (Int.le_ceil _) (by exact_mod_cast h) (Int.floor_le _)
        · rw [hcdef, max_eq_left h, none]
          exact hpos _ _ hkk
      have shortp : cost c ⌈t (k + 1)⌉ ≤ q := by
        refine short _ _ (by exact_mod_cast h2) ?_
        have h3 : ⌈t (k + 1)⌉ ≤ ⌊t (k + 1)⌋ + 1 := Int.ceil_le_floor_add_one _
        have h4 : ⌊t (k + 1)⌋ ≤ c := le_max_right _ _
        exact_mod_cast h3.trans (by omega)
      rw [Finset.sum_range_succ]
      push_cast
      linarith
  obtain ⟨n, s, hc, hn, hs⟩ := upto m
  have hend : ⌈t m⌉ ≤ b := by
    rw [Int.ceil_le, ← hb]
    exact ht (Nat.le_succ m)
  refine ⟨n + 1, s + cost ⌈t m⌉ b, hc.step hend, by omega, ?_⟩
  have last : cost ⌈t m⌉ b ≤ cost (t m) (t (m + 1)) :=
    sub _ _ _ _ (Int.le_ceil _) (by exact_mod_cast hend) hb.symm.le
  rw [Finset.sum_range_succ]
  linarith

/-- The price of straight pieces along an outline with one corner, at `3/2`: one for a piece
that fits, a hundred for one that runs over the corner. -/
noncomputable def oneCorner (a b : ℝ) : ℝ :=
  if a = b then 0 else if a < 3 / 2 ∧ 3 / 2 < b ∧ a + 1 < b then 100 else 1

/-- **The extra piece is needed.** Two pieces draw that outline from 0 to 3; with the joints on
whole numbers no drawing costs less than three. -/
theorem short_piece_needed :
    oneCorner 0 (3 / 2) + oneCorner (3 / 2) 3 = 2 ∧
      ∀ n s, Cover oneCorner 0 3 n s → 3 ≤ s := by
  refine ⟨by unfold oneCorner; norm_num, ?_⟩
  -- `min b 3` is a lower bound on the cost of getting to `b`
  have low : ∀ b n s, Cover oneCorner 0 b n s → 0 ≤ b ∧ ((min b 3 : ℤ) : ℝ) ≤ s := by
    intro b n s h
    induction h with
    | start => simp
    | @step b c n s _ hbc ih =>
      obtain ⟨hb0, hs⟩ := ih
      refine ⟨hb0.trans hbc, ?_⟩
      have step : ((min c 3 : ℤ) : ℝ) - (min b 3 : ℤ) ≤ oneCorner b c := by
        unfold oneCorner
        have hbc' : (b : ℝ) ≤ c := by exact_mod_cast hbc
        split_ifs with h1 h2
        · rw [show b = c by exact_mod_cast h1]; simp
        · have : min c 3 - min b 3 ≤ 100 := by omega
          exact_mod_cast this
        · have : min c 3 - min b 3 ≤ 1 := by
            by_contra hcon
            apply h2
            have hb1 : b ≤ 1 := by omega
            have hc2 : b + 2 ≤ c := by omega
            have hb1' : (b : ℝ) ≤ 1 := by exact_mod_cast hb1
            have hc2' : (b : ℝ) + 2 ≤ c := by exact_mod_cast hc2
            have hb0' : (0 : ℝ) ≤ b := by exact_mod_cast hb0
            exact ⟨by linarith, by linarith, by linarith⟩
          exact_mod_cast this
      linarith
  intro n s h
  simpa using (low 3 n s h).2

end Inkvec.Fit
