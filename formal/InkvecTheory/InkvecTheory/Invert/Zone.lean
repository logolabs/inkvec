/-
Copyright (c) 2026 LogoLabs. Released under the Apache 2.0 licence (see LICENSE).
-/
import InkvecTheory.Coverage
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Basic.ENNReal.BigOperators

/-!
# What rasterising does to an outline, and what undoing it means

Rasterising keeps one number for every pixel an outline crosses: the area on its inner side,
rounded to a level. Everything else is gone, so undoing it cannot mean "find the drawing the
picture was made from": endlessly many drawings have the very same pixels (`NullSpace.lean`).
This file fixes what it can mean.

**The zone.** Each pixel along the outline sets a least and a most area, and nothing more. The
drawings that respect all of them are the ones the picture allows. `zone_of_picture` derives the
two bounds from the pixel levels and shows that the artist's own outline respects them.

**The inverse.** Of the drawings the picture allows, the cheapest: a price for each piece, and
nothing for being anywhere inside the zone. For a picture whose levels are only roughly the areas
the walls of the zone become slopes (`Toll`: what a drawing pays for the area it leaves in a
cell); nothing below depends on which.

**The program.** The outline is cut into cells, at any places `c`: the pixels' own borders, or
only some of them (`Merge.lean`). `best` goes along it cell by cell. A joint sits somewhere inside
one cell, and a curve cannot be held to a cell only part of which it draws, so that cell is left out
of the count and pieces are priced on whole cells alone, each with its ends free. That is what
makes it a lower bound for drawings with joints **anywhere**:

* `never_dearer`: what the program finds costs no more than any drawing at all, price and misfit
  together. The joints of that drawing need not be at the cuts, two may share a cell, and
  the pieces may be any curves the alphabet has.
* `never_dearer_than_the_artist`: on a picture made by averaging areas, that is the bare price of
  the artist's own drawing.

`Fit/Joints.lean` shows why this matters: a program that puts its joints on measured points owes
one extra short piece for every corner between two of them.
-/

namespace Inkvec.Invert

open MeasureTheory Set
open scoped ENNReal

/-- The area under an outline in cell `i`, between the cuts `c i` and `c (i + 1)`: what the
picture measures. -/
noncomputable def area (c : ℕ → ℝ) (f : ℝ → ℝ) (i : ℕ) : ℝ := ∫ x in c i..c (i + 1), f x

/-- What a drawing pays for leaving the area `s` in cell `i`. -/
abbrev Toll := ℕ → ℝ → ℝ≥0∞

/-- The zone: nothing to pay from the least area to the most, and no price allows the rest. -/
noncomputable def zone (lo hi : ℕ → ℝ) : Toll :=
  open Classical in fun i s => if lo i ≤ s ∧ s ≤ hi i then 0 else ⊤

/-- **The least and the most area, read off the levels.** `v` holds the levels of a column of
`n` pixels, each off its true area by at most `q` (half a level, if the renderer is exact). The
outline's area in that column lies within `n q` of their sum. -/
theorem zone_of_picture (f : ℝ → ℝ) (hf : Continuous f) (i j₀ : ℤ) (n : ℕ)
    (hlo : ∀ x ∈ Icc (i : ℝ) (i + 1), (j₀ : ℝ) ≤ f x)
    (hhi : ∀ x ∈ Icc (i : ℝ) (i + 1), f x ≤ j₀ + n)
    (v : ℤ → ℝ) (q : ℝ) (hv : ∀ j, |v j - coverage (subgraph f) i j| ≤ q) :
    |(∫ x in (i : ℝ)..(i + 1), f x) - (j₀ + ∑ k ∈ Finset.range n, v (j₀ + k))| ≤ n * q := by
  have h := column_sum_eq_average f hf i j₀ n hlo hhi
  have : (∫ x in (i : ℝ)..(i + 1), f x) - (j₀ + ∑ k ∈ Finset.range n, v (j₀ + k)) =
      ∑ k ∈ Finset.range n, (coverage (subgraph f) i (j₀ + k) - v (j₀ + k)) := by
    rw [Finset.sum_sub_distrib, h]; ring
  rw [this]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc ∑ k ∈ Finset.range n, |coverage (subgraph f) i (j₀ + k) - v (j₀ + k)|
      ≤ ∑ _k ∈ Finset.range n, q :=
        Finset.sum_le_sum fun k _ => by rw [abs_sub_comm]; exact hv _
    _ = n * q := by simp

variable {K : Type*}

/-- `Drawn 𝓕 price g v c`: from `0` to `v` the outline `g` is a drawing of price `c`. It is made
of pieces, each a stretch of a curve of some kind `k`, one after another; the joints are any
numbers. -/
inductive Drawn (𝓕 : K → Set (ℝ → ℝ)) (price : K → ℝ≥0∞) (g : ℝ → ℝ) : ℝ → ℝ≥0∞ → Prop
  | first {v : ℝ} {k : K} {f : ℝ → ℝ} :
      0 ≤ v → f ∈ 𝓕 k → EqOn g f (Icc 0 v) → Drawn 𝓕 price g v (price k)
  | next {u v : ℝ} {c : ℝ≥0∞} {k : K} {f : ℝ → ℝ} :
      Drawn 𝓕 price g u c → 0 ≤ u → u ≤ v → f ∈ 𝓕 k → EqOn g f (Icc u v) →
        Drawn 𝓕 price g v (c + price k)

/-- What a curve pays over the cells from `a` up to `b`. -/
noncomputable def misfit (φ : Toll) (c : ℕ → ℝ) (f : ℝ → ℝ) (a b : ℕ) : ℝ≥0∞ :=
  ∑ i ∈ Finset.Ico a b, φ i (area c f i)

/-- The cheapest single piece over the cells from `a` up to `b`, its ends free. -/
noncomputable def piece (𝓕 : K → Set (ℝ → ℝ)) (price : K → ℝ≥0∞) (φ : Toll) (c : ℕ → ℝ)
    (a b : ℕ) : ℝ≥0∞ :=
  ⨅ k, ⨅ f ∈ 𝓕 k, price k + misfit φ c f a b

/-- The program: the least it can cost to deal with the cells before `m`, by pieces that each
leave out the cell after them, where the joint is. -/
noncomputable def best (w : ℕ → ℕ → ℝ≥0∞) : ℕ → ℝ≥0∞
  | 0 => 0
  | m + 1 => ⨅ a : Fin (m + 1), best w a + w a m

lemma best_succ_le (w : ℕ → ℕ → ℝ≥0∞) {a m : ℕ} (h : a ≤ m) :
    best w (m + 1) ≤ best w a + w a m := by
  rw [best]
  exact iInf_le_of_le ⟨a, Nat.lt_succ_of_le h⟩ le_rfl

/-- An outline pays, over cells it draws as `f`, what `f` pays. -/
lemma misfit_congr (φ : Toll) {c : ℕ → ℝ} (hc : Monotone c) {f g : ℝ → ℝ} {u v : ℝ}
    (h : EqOn g f (Icc u v)) {a b : ℕ} (ha : u ≤ c a) (hb : c b ≤ v) :
    misfit φ c f a b = misfit φ c g a b := by
  refine Finset.sum_congr rfl fun i hi => ?_
  obtain ⟨h1, h2⟩ := Finset.mem_Ico.mp hi
  congr 1
  refine intervalIntegral.integral_congr fun x hx => ?_
  rw [uIcc_of_le (hc i.le_succ)] at hx
  exact (h ⟨ha.trans ((hc h1).trans hx.1), (hx.2.trans (hc h2)).trans hb⟩).symm

lemma piece_le {𝓕 : K → Set (ℝ → ℝ)} {price : K → ℝ≥0∞} (φ : Toll) {c : ℕ → ℝ}
    (hc : Monotone c) {f g : ℝ → ℝ} {k : K} {u v : ℝ} (hf : f ∈ 𝓕 k) (h : EqOn g f (Icc u v))
    {a b : ℕ} (ha : u ≤ c a) (hb : c b ≤ v) :
    piece 𝓕 price φ c a b ≤ price k + misfit φ c g a b := by
  rw [← misfit_congr φ hc h ha hb]
  exact iInf_le_of_le k (iInf₂_le_of_le f hf le_rfl)

/-- **Never dearer than any drawing.** Whatever the alphabet, the prices, the tolls and the cuts,
and wherever the drawing has its joints: the program's answer for the cells the drawing covers is
at most the drawing's price and what it pays for its misfit. -/
theorem never_dearer {𝓕 : K → Set (ℝ → ℝ)} {price : K → ℝ≥0∞} (φ : Toll) {c : ℕ → ℝ}
    (hc : Monotone c) (h0 : c 0 = 0) {g : ℝ → ℝ} {v : ℝ} {p : ℝ≥0∞} (h : Drawn 𝓕 price g v p)
    {m : ℕ} (hm : c m ≤ v) (hv : v < c (m + 1)) :
    best (piece 𝓕 price φ c) (m + 1) ≤ p + misfit φ c g 0 m := by
  induction h generalizing m with
  | first _ hf hg =>
    refine (best_succ_le _ (Nat.zero_le _)).trans ?_
    rw [best, zero_add]
    exact piece_le φ hc hf hg h0.ge hm
  | @next u v p k f _ hu huv hf hg ih =>
    -- the cell the last joint is in
    classical
    let j := Nat.findGreatest (fun i => c i ≤ u) m
    have hj : c j ≤ u := Nat.findGreatest_spec (P := fun i => c i ≤ u) (Nat.zero_le m) (h0.trans_le hu)
    have hjm : j ≤ m := Nat.findGreatest_le m
    have hj' : u < c (j + 1) := by
      rcases hjm.eq_or_lt with e | e
      · rw [e]; exact huv.trans_lt hv
      · exact not_le.mp (Nat.findGreatest_is_greatest (P := fun i => c i ≤ u) j.lt_succ_self e)
    have ih := ih hj hj'
    rcases hjm.eq_or_lt with e | e
    · -- both joints in one cell: the piece between them covers none
      rw [e] at ih
      exact ih.trans (by gcongr; exact le_self_add)
    · refine (best_succ_le _ e).trans ?_
      have hp : piece 𝓕 price φ c (j + 1) m ≤ price k + misfit φ c g (j + 1) m :=
        piece_le φ hc hf hg hj'.le hm
      have hs : misfit φ c g 0 j + misfit φ c g (j + 1) m ≤ misfit φ c g 0 m := by
        unfold misfit
        rw [← Finset.sum_union (Finset.disjoint_left.mpr fun i h1 h2 => by
          have := Finset.mem_Ico.mp h1; have := Finset.mem_Ico.mp h2; omega)]
        refine Finset.sum_le_sum_of_subset fun i hi => ?_
        rcases Finset.mem_union.mp hi with h | h <;>
          · have := Finset.mem_Ico.mp h
            exact Finset.mem_Ico.mpr ⟨by omega, by omega⟩
      calc best (piece 𝓕 price φ c) (j + 1) + piece 𝓕 price φ c (j + 1) m
          ≤ (p + misfit φ c g 0 j) + (price k + misfit φ c g (j + 1) m) := add_le_add ih hp
        _ = p + price k + (misfit φ c g 0 j + misfit φ c g (j + 1) m) := by ring
        _ ≤ _ := by gcongr

/-- **Never dearer than the artist.** The artist's outline `g`, drawn from `0` to `n` at the
price `p`, was averaged over the pixels, each level off by at most `q`. The zone read off the
levels holds an answer that costs no more than `p`. -/
theorem never_dearer_than_the_artist {𝓕 : K → Set (ℝ → ℝ)} {price : K → ℝ≥0∞} {g : ℝ → ℝ}
    (hg : Continuous g) {n : ℕ} {p : ℝ≥0∞} (h : Drawn 𝓕 price g n p) (j₀ : ℕ → ℤ) (rows : ℕ → ℕ)
    (hlo : ∀ i : ℕ, ∀ x ∈ Icc (i : ℝ) (i + 1), (j₀ i : ℝ) ≤ g x)
    (hhi : ∀ i : ℕ, ∀ x ∈ Icc (i : ℝ) (i + 1), g x ≤ j₀ i + rows i)
    (v : ℕ → ℤ → ℝ) (q : ℝ) (hv : ∀ i j, |v i j - coverage (subgraph g) i j| ≤ q) :
    let level := fun i => (j₀ i : ℝ) + ∑ k ∈ Finset.range (rows i), v i (j₀ i + k)
    best (piece 𝓕 price (zone (fun i => level i - rows i * q) fun i => level i + rows i * q)
      Nat.cast) (n + 1) ≤ p := by
  intro level
  refine (never_dearer (zone (fun i => level i - rows i * q) fun i => level i + rows i * q)
    Nat.mono_cast Nat.cast_zero h le_rfl (by push_cast; linarith)).trans (le_of_eq ?_)
  suffices misfit (zone (fun i => level i - rows i * q) fun i => level i + rows i * q)
      Nat.cast g 0 n = 0 by rw [this, add_zero]
  refine Finset.sum_eq_zero fun i _ => ?_
  have hz := zone_of_picture g hg i (j₀ i) (rows i) (by simpa using hlo i) (by simpa using hhi i)
    (v i) q (by simpa using hv i)
  obtain ⟨h1, h2⟩ := abs_le.mp hz
  have ha : area Nat.cast g i = ∫ x in ((i : ℤ) : ℝ)..((i : ℤ) + 1), g x := by simp [area]
  unfold zone
  rw [ite_eq_left]
  rw [ha]
  exact ⟨by simp only [level]; linarith, by simp only [level]; linarith⟩

end Inkvec.Invert
