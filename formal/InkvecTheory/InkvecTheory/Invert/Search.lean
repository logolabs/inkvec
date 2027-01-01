/-
Copyright (c) 2026 LogoLabs. Released under the Apache 2.0 licence (see LICENSE).
-/
import Mathlib.Basic.ENNReal.BigOperators
import Mathlib.Tactic

/-!
# The search: what may be skipped without losing the cheapest drawing

The drawing is looked for from one cut between pixels to the next. At a cut an outline is in some
*state* (where it crosses and in which direction), and a piece takes it from a state at one cut to
a state at a later one, for its price and its misfit. A smooth joint is two pieces that share a
state. A corner is a piece like any other, one cell long, that leads from any state to any state.
So the cheapest drawing is a cheapest path, and `cheap` is its value.

Trying every piece from every cut is far too much work, and nearly all of it is wasted: a piece
that has run past the end of the artist's line only gets worse. Two facts say exactly when to stop.

* `Splits`: a curve over two runs of cells pays what it pays over each, so a long piece costs at
  least as much as the best two shorter ones that share a state between them, *price aside*.
  `curves_split`: this holds for every alphabet of curves whose ends are free. No property of
  lines or cubics is used.
* `drop`: a piece from `a` that, by the cut `b`, has cost as much as starting the same kind of
  piece afresh at `b`, whatever the state there, is not needed at `b` nor at any later cut. It
  can be forgotten for good.
* `drop_by_corner`: the test the engine makes, which needs one number per cut: a piece is
  forgotten once it has cost as much as the cheapest way to the cut before `b` and a corner.
-/

namespace Inkvec.Invert

open scoped ENNReal

variable {K S : Type*}

/-- `m k a b s e` is what a piece of kind `k` pays over the cells from `a` to `b` if it starts in
state `s` and ends in state `e`. Cutting it at any cut between leaves two pieces that pay no more
together. -/
def Splits (m : K → ℕ → ℕ → S → S → ℝ≥0∞) : Prop :=
  ∀ k a b c s e, a ≤ b → b ≤ c → ⨅ x, (m k a b s x + m k b c x e) ≤ m k a c s e

/-- **Curves with free ends split.** `𝓕 k` are the curves of kind `k`, `at_ f a` the state of
curve `f` at the cut `a`, and `toll f i` what it pays in cell `i`: anything at all. -/
theorem curves_split {C : Type*} (𝓕 : K → Set C) (at_ : C → ℕ → S) (toll : C → ℕ → ℝ≥0∞) :
    Splits fun k a b s e =>
      ⨅ f ∈ {f ∈ 𝓕 k | at_ f a = s ∧ at_ f b = e}, ∑ i ∈ Finset.Ico a b, toll f i := by
  intro k a b c s e hab hbc
  refine le_iInf₂ fun f hf => ?_
  obtain ⟨hk, hs, he⟩ := hf
  refine iInf_le_of_le (at_ f b) ?_
  rw [← Finset.sum_Ico_consecutive _ hab hbc]
  exact add_le_add (iInf₂_le_of_le f ⟨hk, hs, rfl⟩ le_rfl) (iInf₂_le_of_le f ⟨hk, rfl, he⟩ le_rfl)

/-- The least it can cost to be at cut `b` in state `e`: any state is free at the start, and each
piece pays its price and its misfit. -/
noncomputable def cheap (price : K → ℝ≥0∞) (m : K → ℕ → ℕ → S → S → ℝ≥0∞) : ℕ → S → ℝ≥0∞
  | 0, _ => 0
  | b + 1, e => ⨅ a : Fin (b + 1), ⨅ k, ⨅ s,
      cheap price m a s + price k + m k a (b + 1) s e

lemma cheap_le (price : K → ℝ≥0∞) (m : K → ℕ → ℕ → S → S → ℝ≥0∞) {a b : ℕ} (h : a < b) (k : K)
    (s e : S) : cheap price m b e ≤ cheap price m a s + price k + m k a b s e := by
  obtain ⟨b, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt (Nat.zero_lt_of_lt h))
  rw [Nat.succ_eq_add_one, cheap]
  exact iInf_le_of_le ⟨a, h⟩ (iInf_le_of_le k (iInf_le _ s))

/-- **What can be forgotten.** The piece of kind `k` that starts at `a` in state `s` costs, by the
cut `b`, at least as much as being there anyhow and starting such a piece afresh. Then it is no
use at any later cut either: some piece that starts at `b` is at least as good. -/
theorem drop {price : K → ℝ≥0∞} {m : K → ℕ → ℕ → S → S → ℝ≥0∞} (hm : Splits m) {k : K} {a b : ℕ}
    {s : S} (hab : a ≤ b)
    (worse : ∀ x, cheap price m b x ≤ cheap price m a s + m k a b s x) (c : ℕ) (hbc : b ≤ c)
    (e : S) :
    ⨅ x, (cheap price m b x + price k + m k b c x e) ≤
      cheap price m a s + price k + m k a c s e := by
  calc ⨅ x, (cheap price m b x + price k + m k b c x e)
      ≤ ⨅ x, (cheap price m a s + price k + (m k a b s x + m k b c x e)) := by
        refine iInf_mono fun x => ?_
        calc cheap price m b x + price k + m k b c x e
            ≤ (cheap price m a s + m k a b s x) + price k + m k b c x e := by
              gcongr; exact worse x
          _ = _ := by ring
    _ = cheap price m a s + price k + ⨅ x, (m k a b s x + m k b c x e) := by
        rw [ENNReal.add_iInf]
    _ ≤ _ := by gcongr; exact hm k a b c s e hab hbc

/-- **The same with one number per cut.** A corner is a kind of piece one cell long that leads
from any state to any state and pays nothing for misfit. If a piece has cost, by the cut `b + 1`,
as much as the cheapest way to the cut `b` and a corner, it can be forgotten. -/
theorem drop_by_corner {price : K → ℝ≥0∞} {m : K → ℕ → ℕ → S → S → ℝ≥0∞} (hm : Splits m)
    (corner : K) (free : ∀ b s e, m corner b (b + 1) s e = 0) {k : K} {a b : ℕ} {s : S}
    (hab : a ≤ b + 1)
    (worse : ∀ x, (⨅ y, cheap price m b y) + price corner ≤
      cheap price m a s + m k a (b + 1) s x) (c : ℕ) (hbc : b + 1 ≤ c) (e : S) :
    ⨅ x, (cheap price m (b + 1) x + price k + m k (b + 1) c x e) ≤
      cheap price m a s + price k + m k a c s e := by
  refine drop hm hab (fun x => ?_) c hbc e
  refine le_trans ?_ (worse x)
  rw [ENNReal.iInf_add]
  refine le_iInf fun y => ?_
  have := cheap_le price m (Nat.lt_succ_self b) corner y x
  rwa [Nat.succ_eq_add_one, free, add_zero] at this

/-- **Where to open a closed outline.** A closed outline has no first cut. Its joints are the
numbers `t j`, one lap being `n` cells, and piece `j` runs from `t j` to `t (j + 1)`. If a piece
that runs over all of the window from `p` to `q` costs too much to be worth having, every drawing
worth having has a joint inside the window. So it is enough to open the outline at each cell of
one such window, and the shortest will do: at a sharp corner that is one or two cells. -/
theorem joint_in_window {t : ℕ → ℝ} (_ht : Monotone t) {n : ℕ} (_hn : 0 < n) {r : ℕ}
    (lap : t r = t 0 + n) {p q : ℝ} (hp : t 0 ≤ p) (hq : q ≤ t 0 + n)
    (affordable : ∀ j < r, ¬(t j ≤ p ∧ q ≤ t (j + 1))) : ∃ j ≤ r, p < t j ∧ t j < q := by
  classical
  have hex : ∃ j, q ≤ t j := ⟨r, by rw [lap]; exact hq⟩
  set j := Nat.find hex with hj
  have hjq : q ≤ t j := Nat.find_spec hex
  have hjr : j ≤ r := Nat.find_min' hex (by rw [lap]; exact hq)
  rcases Nat.eq_zero_or_pos j with h0 | h0
  · -- the window is a single point at the start
    exfalso
    have hr : 0 < r := by
      rcases Nat.eq_zero_or_pos r with h | h
      · rw [h] at lap
        have : (0 : ℝ) < n := by exact_mod_cast _hn
        linarith
      · exact h
    rw [h0] at hjq
    refine affordable 0 hr ⟨hp, hjq.trans (_ht (Nat.zero_le _))⟩
  · obtain ⟨i, hi⟩ := Nat.exists_eq_succ_of_ne_zero h0.ne'
    have hiq : t i < q := not_le.mp (Nat.find_min hex (by omega))
    refine ⟨i, by omega, ?_, hiq⟩
    by_contra hcon
    exact affordable i (by omega) ⟨not_lt.mp hcon, by rw [← Nat.succ_eq_add_one, ← hi]; exact hjq⟩

end Inkvec.Invert
