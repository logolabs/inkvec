/-
Copyright (c) 2026 LogoLabs. Released under the Apache 2.0 licence (see LICENSE).

# The cyclic certificate: when one opened program has already solved the closed loop

A closed boundary is fitted by a cheapest *cycle* of spans. The engine opens the loop at a cut
(point `0`, seen again as point `n`) and fills the open program's table `F`; the answer is
optimal among the cycles through the cut, and says nothing by itself about the others.

But `F` is a *potential*: along every span the scan offers, it rises by at most the span's price.
So a chain that avoids the cut costs at least the rise of `F` along it (weak duality), a cycle
that avoids the cut has exactly one span jumping over it, and looking at those spans alone
bounds every cycle there is:

* `certificate`: if no jumping span has a reduced cost below the first answer, that answer is
  optimal over every cut. `F` may be any feasible table, however it was computed, and each span
  may miss feasibility by a slack `e` (rounding), which costs at most `n` of them;
* `better_cycle_jumps`: if a cheaper cycle exists, one of the failing jumping spans is on it, so
  their starts are the only cuts worth trying next.

The certificate is sufficient, not necessary: it can fail on a loop whose first answer is
optimal. The spans here are those the scan offers, so an optimum is one among those.

**The engine does not use this yet.** `inkvec-fit/src/multimodel/closed.rs` solves each loop from
two cuts and keeps the cheaper answer. Checked against the certificate on the 224 closed loops
of 30 corpus icons at 512 px, a cheaper cycle was found for at least 36 of them.

The price of the cut's own vertex, which the engine adds after the open program, is counted here
in the first step of the chain; that shifts `F` by a constant after `0` and changes nothing.
-/
namespace Inkvec.Cyclic

open Lean.Grind Std

variable {R : Type} [IntModule R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedAdd R]

/-- A chain of spans from `a` to `b` inside the opened loop, with its price: each span pays
`cost`, each vertex it leaves pays `v`. `ok` says which spans the scan offers. -/
inductive Chain (ok : Nat → Nat → Prop) (cost : Nat → Nat → R) (v : Nat → R) :
    Nat → Nat → R → Prop
  | nil (a : Nat) : Chain ok cost v a a 0
  | cons {a m b : Nat} {w : R} : ok a m → a < m → Chain ok cost v m b w →
      Chain ok cost v a b (v a + cost a m + w)

/-- `F` is feasible with slack `e`: no offered span is cheaper than the rise of `F` along it,
less `e`. The table a correct dynamic program returns has `e = 0`; `e > 0` is what rounding, or
a table filled by anything else, may leave. Nothing asks how `F` was computed. -/
def Feasible (ok : Nat → Nat → Prop) (cost : Nat → Nat → R) (v F : Nat → R) (e : R) : Prop :=
  ∀ a b, a < b → ok a b → F b ≤ F a + v a + cost a b + e

/-- `k` copies of the slack. -/
def times (e : R) : Nat → R
  | 0 => 0
  | k + 1 => times e k + e

theorem times_nonneg {e : R} (he : 0 ≤ e) : ∀ k, 0 ≤ times e k
  | 0 => by simp [times]
  | k + 1 => by have := times_nonneg he k; simp only [times]; grind

theorem times_mono {e : R} (he : 0 ≤ e) {k l : Nat} (h : k ≤ l) : times e k ≤ times e l := by
  induction l with
  | zero => have : k = 0 := by omega
            subst this; grind
  | succ l ih =>
    rcases Nat.lt_or_ge k (l + 1) with h' | h'
    · have := ih (by omega); simp only [times]; grind
    · have : k = l + 1 := by omega
      subst this; grind

/-- Weak duality on a chain: it costs at least the rise of the potential, less one slack for
each point it may stop at. -/
theorem Chain.rise {ok cost} {v F : Nat → R} {e : R} (he : 0 ≤ e)
    (hF : Feasible ok cost v F e) {a b w} (h : Chain ok cost v a b w) :
    a ≤ b ∧ F b ≤ F a + w + times e (b - a) := by
  induction h with
  | nil a => simp [times]; grind
  | @cons a m b w hok ham _ ih =>
    obtain ⟨hmb, ih⟩ := ih
    refine ⟨by omega, ?_⟩
    have h1 := hF a m ham hok
    have h2 : times e (b - m) + e ≤ times e (b - a) := by
      have := times_mono he (show b - m + 1 ≤ b - a by omega)
      simpa [times] using this
    grind

/-- A cycle of the loop, seen from the cut. Either it has the cut as a vertex, and is a chain
`0 → n`; or exactly one of its spans, `a → b`, jumps the cut, and the rest is a chain `b → a`
that never meets it. `jump a b` is the price of that span. -/
inductive Cycle (ok : Nat → Nat → Prop) (cost : Nat → Nat → R) (v : Nat → R)
    (offers : Nat → Nat → Prop) (jump : Nat → Nat → R) (n : Nat) : R → Prop
  | through {w} : Chain ok cost v 0 n w → Cycle ok cost v offers jump n w
  | over {a b w} : 0 < b → b ≤ a → a < n → offers a b → Chain ok cost v b a w →
      Cycle ok cost v offers jump n (w + v a + jump a b)

/-- **The cyclic certificate.** Let `F` be any feasible potential with `F 0 = 0`, and suppose
every span jumping the cut has `F a + v a + jump a b - F b ≥ C`, where `C ≤ F n`. Then *every*
cycle of the loop, through whatever vertices, costs at least `C`, less at most `n` slacks.

With `C = F n`, the opened program's own answer, the first solve is the optimum over every cut
and a second solve cannot improve it. Only the jumping spans are looked at, never a second
table. -/
theorem certificate {ok cost offers jump} {v F : Nat → R} {e C : R} {n : Nat}
    (he : 0 ≤ e) (hF : Feasible ok cost v F e) (h0 : F 0 = 0) (hC : C ≤ F n)
    (hjump : ∀ a b, 0 < b → b ≤ a → a < n → offers a b → C + F b ≤ F a + v a + jump a b)
    {w : R} (hw : Cycle ok cost v offers jump n w) : C ≤ w + times e n := by
  cases hw with
  | through h =>
    have := (h.rise he hF).2
    simp only [Nat.sub_zero] at this
    grind
  | @over a b w hb hba han hoff h =>
    have h1 := (h.rise he hF).2
    have h2 := hjump a b hb hba han hoff
    have h3 := times_mono he (show a - b ≤ n by omega)
    grind

/-- **Where to cut next.** When the certificate fails, every cycle cheaper than `C` has a
jumping span whose reduced cost is below `C` (up to the slack): its start is a vertex of that
cycle, so the starts of the failing spans are the only cuts worth trying. -/
theorem better_cycle_jumps {ok cost offers jump} {v F : Nat → R} {e C : R} {n : Nat}
    (he : 0 ≤ e) (hF : Feasible ok cost v F e) (h0 : F 0 = 0) (hC : C ≤ F n)
    {w : R} (hw : Cycle ok cost v offers jump n w) (hlt : w + times e n < C) :
    ∃ a b, 0 < b ∧ b ≤ a ∧ a < n ∧ offers a b ∧ F a + v a + jump a b < C + F b ∧
      ∃ w', Chain ok cost v b a w' ∧ w = w' + v a + jump a b := by
  cases hw with
  | through h =>
    have := (h.rise he hF).2
    simp only [Nat.sub_zero] at this
    exfalso; grind
  | @over a b w' hb hba han hoff h =>
    refine ⟨a, b, hb, hba, han, hoff, ?_, w', h, rfl⟩
    have h1 := (h.rise he hF).2
    have h3 := times_mono he (show a - b ≤ n by omega)
    grind

end Inkvec.Cyclic
