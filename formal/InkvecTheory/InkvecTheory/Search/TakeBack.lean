/-
Copyright (c) 2026 LogoLabs. Released under the Apache 2.0 licence (see LICENSE).
-/
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic

/-!
# Taking a move back: the refit cannot end worse, whatever it is given

The pixel refit (`crates/inkvec-trace/src/boundary_opt/refit.rs`, `refit` and
`Trial::objections`) proposes a move for every boundary and then takes back what does harm.
Each boundary keeps a share of its move, on a ladder of `L` rungs (`1, ½, ¼, ⅛`, then `0`).
In each round the drawing is written out and judged, some boundaries are objected to, and each
of those goes one rung down; the loop ends when no objection can be acted on.

Nothing is assumed about curves, images or the renderer: `cross` and `err` are any functions
of the shares at all, since moving one boundary may repair or spoil what another does. The one
thing asked of the program is `Verbatim`: a part (boundaries that share pixels or junctions,
with its mirror images) in which nothing is kept is drawn exactly as it was.

* `ends`: the loop ends, after at most `L` rounds for each boundary;
* `no_new_crossing`: wherever it ends, nothing crosses that did not cross before;
* `no_part_worse`: and every part is either exactly as it was or closer to its pixels;
  `total_le`: so the picture is at least as close as it was.

**What the proof found.** `no_new_crossing` needs the second rule of `Objection.crossing`: two
boundaries that cross although neither has anything left to give back send their whole part
back. The program had only the first rule, on the belief that a boundary that keeps nothing is
where it was. It is not when its part moves: it is redrawn from the unknowns, which hold a
nearly level line exactly level. And `cross` has to be judged on the same drawing as `err`, the
one that is written: the program judged it before rounding, and 20 of 468 icons were saved with
a crossing nobody had objected to. Both cases are tests now (`refit/tests.rs`).
-/

namespace Inkvec.TakeBack

variable {E P : Type*} (part : E → P)

/-- A part some boundary of which still keeps some of its move. -/
def Moves (k : E → ℕ) (p : P) : Prop := ∃ e, part e = p ∧ 0 < k e

/-- What the program has to guarantee: parts that keep nothing are drawn as they were, so two
boundaries of such parts do not newly cross. -/
def Verbatim (cross : (E → ℕ) → E → E → Prop) : Prop :=
  ∀ k a b, cross k a b → Moves part k (part a) ∨ Moves part k (part b)

/-- The boundaries that must go a rung down, given what each keeps: `Trial::objections`. -/
inductive Objection (cross : (E → ℕ) → E → E → Prop) (err : (E → ℕ) → P → ℝ) (old : P → ℝ)
    (k : E → ℕ) : E → Prop
  /-- One of two that newly cross, when either can still give something back. -/
  | crossing {a b e} : cross k a b → 0 < k a ∨ 0 < k b → e = a ∨ e = b →
      Objection cross err old k e
  /-- All of their parts, when neither can. -/
  | stuck {a b e} : cross k a b → k a = 0 → k b = 0 → part e = part a ∨ part e = part b →
      Objection cross err old k e
  /-- All of a part that moves and is not closer to its pixels than it was. -/
  | worse {e} : Moves part k (part e) → old (part e) ≤ err k (part e) →
      Objection cross err old k e

/-- One round. `O` is what is objected to. -/
def step (O : (E → ℕ) → Set E) [∀ k, DecidablePred (· ∈ O k)] (k : E → ℕ) (e : E) : ℕ :=
  if e ∈ O k then k e - 1 else k e

/-- The loop ends here: nothing objected to has anything left to give back. -/
def Done (O : (E → ℕ) → Set E) (k : E → ℕ) : Prop := ∀ e ∈ O k, k e = 0

/-- **It ends.** However the objections fall, after at most `L` rounds for each boundary. -/
theorem ends [Fintype E] (O : (E → ℕ) → Set E) [∀ k, DecidablePred (· ∈ O k)] {L : ℕ}
    (k : E → ℕ) (hk : ∀ e, k e ≤ L) :
    ∃ n ≤ Fintype.card E * L, Done O ((step O)^[n] k) := by
  suffices H : ∀ s (k : E → ℕ), ∑ e, k e = s → ∃ n ≤ s, Done O ((step O)^[n] k) by
    obtain ⟨n, hn, h⟩ := H _ k rfl
    refine ⟨n, hn.trans ?_, h⟩
    simpa using Finset.sum_le_card_nsmul Finset.univ k L fun e _ => hk e
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
    intro k hs
    by_cases hd : Done O k
    · exact ⟨0, Nat.zero_le _, hd⟩
    · obtain ⟨e, he, h0⟩ : ∃ e ∈ O k, k e ≠ 0 := by simpa [Done] using hd
      have hlt : ∑ e, step O k e < s := by
        rw [← hs]
        refine Finset.sum_lt_sum (fun i _ => ?_) ⟨e, Finset.mem_univ e, ?_⟩
        · unfold step; split <;> omega
        · simp only [step, he, ite_true]; omega
      obtain ⟨n, hn, h⟩ := ih _ hlt _ rfl
      exact ⟨n + 1, by omega, by rwa [Function.iterate_succ_apply]⟩

variable {part} {cross : (E → ℕ) → E → E → Prop} {err : (E → ℕ) → P → ℝ} {old : P → ℝ}
  {O : (E → ℕ) → Set E} {k : E → ℕ}

/-- **No new crossing**, wherever the loop ends. `O` may object to more than the rules ask
(the program adds each boundary's mirror image), never to less. -/
theorem no_new_crossing (hv : Verbatim part cross)
    (hO : ∀ k e, Objection part cross err old k e → e ∈ O k) (hd : Done O k) (a b : E) :
    ¬ cross k a b := by
  intro hc
  by_cases h : 0 < k a ∨ 0 < k b
  · have ha := hd a (hO k a (.crossing hc h (.inl rfl)))
    have hb := hd b (hO k b (.crossing hc h (.inr rfl)))
    omega
  · have ha : k a = 0 := by omega
    have hb : k b = 0 := by omega
    rcases hv k a b hc with ⟨e, he, hpos⟩ | ⟨e, he, hpos⟩
    · exact hpos.ne' (hd e (hO k e (.stuck hc ha hb (.inl he))))
    · exact hpos.ne' (hd e (hO k e (.stuck hc ha hb (.inr he))))

/-- **No part is worse**: it is exactly as it was, or closer to its pixels. -/
theorem no_part_worse (hO : ∀ k e, Objection part cross err old k e → e ∈ O k)
    (hd : Done O k) (p : P) : ¬ Moves part k p ∨ err k p < old p := by
  refine or_iff_not_imp_left.mpr fun hm => ?_
  obtain ⟨e, rfl, hpos⟩ := not_not.mp hm
  by_contra h
  exact hpos.ne' (hd e (hO k e (.worse ⟨e, rfl, hpos⟩ (not_lt.mp h))))

/-- So the whole picture is at least as close to its pixels as it was, the parts having no
pixel in common. -/
theorem total_le [Fintype P] (hO : ∀ k e, Objection part cross err old k e → e ∈ O k)
    (hsame : ∀ k p, ¬ Moves part k p → err k p = old p) (hd : Done O k) :
    ∑ p, err k p ≤ ∑ p, old p :=
  Finset.sum_le_sum fun p _ => (no_part_worse hO hd p).elim (fun h => (hsame k p h).le) le_of_lt

end Inkvec.TakeBack
