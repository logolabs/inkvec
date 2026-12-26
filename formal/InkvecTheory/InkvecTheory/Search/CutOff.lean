/-
Copyright (c) 2026 LogoLabs. Released under the Apache 2.0 licence (see LICENSE).

# The search cut-off: a deferred answer never moves the stop, and what it can cost

The curve fitter's scan offers spans `1, 2, 3, …` from one start. Each is "over" (its residuals
alone cost more than any use of it could save) or not, and the scan stops at the first span that
ends `P` consecutive "over"s (`inkvec-fit/src/multimodel/scan.rs`, `PRUNE_PATIENCE`). Whether a
span is over can take a whole residual that nothing else needs, so the engine defers the
question and asks only when a window of `P` spans holds no known "not over", latest span first.

That is a search for the pattern `over^P`, read from the end of the window as Boyer and Moore
read theirs.

* `run_exact`: the scan stops at the same span, or not at all, as one that computed every answer;
* `run_asks`: it asks only about spans it deferred, each at most once, so it never asks more
  than computing every answer does;
* `asks_forced`: *any* method that is always right can be made to ask about `P` of every `P + 1`
  spans (8 of 9 at the engine's `P = 8`), however cleverly it picks its questions. So what
  deferring saves, it saves because real scans seldom need the deferred answers, not because of
  the order it reads in: on a long scan no order can promise to spare more than one question in
  `P + 1`. A search that is cheaper on every input needs another stopping rule;
* `pending_fits`: the engine's fixed buffer of `P` deferred spans cannot overflow.

`push` is a transcription of the Rust `CutOff::push`, with spans counted from the start.
-/
namespace Inkvec.CutOff

/-- The last `P` spans up to `j` are all over: the scan must stop at `j`. -/
def Stops (o : Nat → Bool) (P j : Nat) : Prop := P ≤ j ∧ ∀ k, j < k + P → k ≤ j → 0 < k → o k = true

/-- What is known of a span when it is pushed. -/
inductive Ans | no | yes | unknown

/-- An answer that does not contradict the truth `o`. -/
def Ans.Honest (o : Nat → Bool) (k : Nat) : Ans → Prop
  | .no => o k = false
  | .yes => o k = true
  | .unknown => True

/-- The cut-off's state: the latest span known not to be over (`0` before any), the deferred
spans after it, latest first, and a record no decision reads: the deferred spans asked about. -/
structure St where
  lastNo : Nat := 0
  pending : List Nat := []
  asked : List Nat := []

/-- The latest deferred span that is not over, if any. -/
def firstNo (o : Nat → Bool) : List Nat → Option Nat
  | [] => none
  | k :: ks => if o k then firstNo o ks else some k

/-- The spans `firstNo` has to ask about to find it. -/
def looks (o : Nat → Bool) : List Nat → List Nat
  | [] => []
  | k :: ks => k :: if o k then looks o ks else []

/-- One span: `multimodel/scan.rs`, `CutOff::push`. True means stop. -/
def push (o : Nat → Bool) (P : Nat) (s : St) (j : Nat) (a : Ans) : St × Bool :=
  let s := match a with
    | .no => { s with lastNo := j, pending := [] }
    | .yes => s
    | .unknown => { s with pending := j :: s.pending }
  if j - s.lastNo < P then (s, false)
  else
    let asked := looks o s.pending ++ s.asked
    match firstNo o s.pending with
    | some k => ({ lastNo := k, pending := [], asked }, false)
    | none => ({ s with pending := [], asked }, true)

/-- The scan over spans `1..=n`: the state it ends in, and the span it stopped at, if it did. -/
def run (o : Nat → Bool) (P : Nat) (a : Nat → Ans) : Nat → St × Option Nat
  | 0 => ({}, none)
  | n + 1 => match run o P a n with
    | (s, some j) => (s, some j)
    | (s, none) => match push o P s (n + 1) (a (n + 1)) with
      | (s', true) => (s', some (n + 1))
      | (s', false) => (s', none)

/-- The span found is deferred and not over, and every later deferred span is over: they were
looked at first, because the list is latest first. -/
theorem firstNo_some {o l k} (h : firstNo o l = some k) (hs : l.Pairwise (· > ·)) :
    k ∈ l ∧ o k = false ∧ ∀ m ∈ l, k < m → o m = true := by
  induction l with
  | nil => simp [firstNo] at h
  | cons x xs ih =>
    simp only [firstNo] at h
    rw [List.pairwise_cons] at hs
    split at h
    · obtain ⟨h1, h2, h3⟩ := ih h hs.2
      refine ⟨List.mem_cons_of_mem _ h1, h2, ?_⟩
      intro m hm hkm
      rcases List.mem_cons.1 hm with rfl | hm
      · assumption
      · exact h3 m hm hkm
    · cases h
      refine ⟨List.mem_cons_self, by grind, ?_⟩
      intro m hm hkm
      rcases List.mem_cons.1 hm with rfl | hm
      · omega
      · have := hs.1 m hm; omega

theorem firstNo_none {o l} (h : firstNo o l = none) : ∀ k ∈ l, o k = true := by
  induction l with
  | nil => simp
  | cons x xs ih =>
    simp only [firstNo] at h
    split at h <;> grind

/-- What holds once span `j` is recorded, before the window is examined. -/
structure Pre (o : Nat → Bool) (P j : Nat) (s : St) : Prop where
  le : s.lastNo ≤ j
  no : s.lastNo = 0 ∨ o s.lastNo = false
  wide : j ≤ s.lastNo + P
  pend : ∀ k ∈ s.pending, s.lastNo < k ∧ k ≤ j
  sorted : s.pending.Pairwise (· > ·)
  over : ∀ k, s.lastNo < k → k ≤ j → k ∉ s.pending → o k = true

/-- What holds between spans: as `Pre`, and the window is not full. -/
structure Inv (o : Nat → Bool) (P j : Nat) (s : St) : Prop extends Pre o P j s where
  short : j < s.lastNo + P

/-- Recording an honest answer. -/
def record (s : St) (j : Nat) : Ans → St
  | .no => { s with lastNo := j, pending := [] }
  | .yes => s
  | .unknown => { s with pending := j :: s.pending }

theorem pre_record {o P j s a} (hi : Inv o P j s) (ha : a.Honest o (j + 1)) :
    Pre o P (j + 1) (record s (j + 1) a) := by
  obtain ⟨⟨h1, h2, _, h4, hs, h5⟩, h3⟩ := hi
  cases a with
  | no => exact ⟨by simp [record], .inr ha, by simp [record], by simp [record], by simp [record],
      by simp [record]; omega⟩
  | yes =>
    refine ⟨by simp [record]; omega, h2, by simp [record]; omega,
      fun k hk => by have := h4 k hk; simp only [record]; omega, hs, ?_⟩
    intro k hk hk' hn
    by_cases hkj : k = j + 1
    · exact hkj ▸ ha
    · exact h5 k hk (by omega) hn
  | unknown =>
    refine ⟨by simp [record]; omega, h2, by simp [record]; omega, ?_, ?_, ?_⟩
    · intro k hk
      rcases List.mem_cons.1 hk with rfl | hk
      · simp only [record]; omega
      · have := h4 k hk; simp only [record]; omega
    · refine List.pairwise_cons.2 ⟨fun k hk => ?_, hs⟩
      have := h4 k hk; omega
    · intro k hk hk' hn
      simp only [record, List.mem_cons, not_or] at hn hk
      exact h5 k hk (by omega) hn.2

theorem push_eq (o P s j a) : push o P s j a =
    (if j - (record s j a).lastNo < P then (record s j a, false)
     else match firstNo o (record s j a).pending with
      | some k => ({ lastNo := k, pending := [],
                     asked := looks o (record s j a).pending ++ (record s j a).asked }, false)
      | none => ({ record s j a with
                     pending := []
                     asked := looks o (record s j a).pending ++ (record s j a).asked }, true)) := by
  cases a <;> rfl

theorem push_spec {o P j s a} (hP : 0 < P) (hi : Inv o P j s) (ha : a.Honest o (j + 1)) :
    match push o P s (j + 1) a with
    | (s', false) => Inv o P (j + 1) s' ∧ ¬ Stops o P (j + 1)
    | (_, true) => Stops o P (j + 1) := by
  have hr := pre_record hi ha
  rw [push_eq]
  generalize record s (j + 1) a = r at hr
  obtain ⟨h1, h2, h3, h4, hs, h5⟩ := hr
  by_cases hw : j + 1 - r.lastNo < P
  · simp only [hw, ite_true]
    refine ⟨⟨⟨h1, h2, h3, h4, hs, h5⟩, by omega⟩, fun hst => ?_⟩
    by_cases hz : r.lastNo = 0
    · have := hst.1; omega
    · have := hst.2 r.lastNo (by omega) h1 (by omega)
      rcases h2 with h2 | h2 <;> simp_all
  · simp only [hw, ite_false]
    split
    · next heq =>
      split at heq
      · next k hk =>
        obtain ⟨hm, hf, hlater⟩ := firstNo_some hk hs
        have hb := h4 k hm
        cases heq
        refine ⟨⟨⟨by simp; omega, .inr hf, by simp; omega, by simp, by simp, ?_⟩,
          by simp; omega⟩, fun hst => ?_⟩
        · intro m hm1 hm2 _
          by_cases hp : m ∈ r.pending
          · exact hlater m hp hm1
          · exact h5 m (by simp at hm1; omega) hm2 hp
        · have := hst.2 k (by omega) (by omega) (by omega); simp [hf] at this
      · cases heq
    · next heq =>
      split at heq
      · cases heq
      · next hk =>
        have hall := firstNo_none hk
        refine ⟨by omega, fun m hm1 hm2 _ => ?_⟩
        by_cases hp : m ∈ r.pending
        · exact hall m hp
        · exact h5 m (by omega) hm2 hp

/-- **Deferring is exact.** Whatever honest mixture of answers and deferrals it is fed, the
scan stops at the first span ending `P` consecutive "over"s, or not at all if there is none:
exactly where a scan that computed every answer stops. -/
theorem run_exact {o P a} (hP : 0 < P) (ha : ∀ k, (a k).Honest o k) (n : Nat) :
    match run o P a n with
    | (s, none) => Inv o P n s ∧ ∀ j ≤ n, ¬ Stops o P j
    | (_, some j) => j ≤ n ∧ Stops o P j ∧ ∀ i < j, ¬ Stops o P i := by
  induction n with
  | zero =>
    refine ⟨⟨⟨by simp, .inl rfl, by simp, by simp, by simp, by simp; omega⟩,
      by simpa using hP⟩, fun j hj hs => ?_⟩
    have := hs.1; omega
  | succ n ih =>
    simp only [run]
    rcases hr : run o P a n with ⟨s, _ | j⟩
    · rw [hr] at ih
      have hp := push_spec hP ih.1 (ha (n + 1))
      rcases hq : push o P s (n + 1) (a (n + 1)) with ⟨s', _ | _⟩ <;> rw [hq] at hp <;>
        simp only [hq] at hp ⊢
      · refine ⟨hp.1, fun j hj => ?_⟩
        by_cases hj' : j = n + 1
        · exact hj' ▸ hp.2
        · exact ih.2 j (by omega)
      · exact ⟨Nat.le_refl _, hp, fun i hi => ih.2 i (by omega)⟩
    · rw [hr] at ih
      exact ⟨by have := ih.1; omega, ih.2⟩

theorem looks_sublist (o l) : (looks o l).Sublist l := by
  induction l with
  | nil => simp [looks]
  | cons k ks ih =>
    simp only [looks]
    split
    · exact ih.cons_cons k
    · exact (List.nil_sublist ks).cons_cons k

/-- The spans deferred, still pending or asked about, are all different. -/
theorem run_deferred (o P a) (n : Nat) :
    let s := (run o P a n).1
    (s.pending ++ s.asked).Nodup ∧ ∀ k ∈ s.pending ++ s.asked, 0 < k ∧ k ≤ n ∧ a k = .unknown := by
  induction n with
  | zero => simp [run]
  | succ n ih =>
    simp only [run]
    rcases hr : run o P a n with ⟨s, _ | j⟩ <;> rw [hr] at ih <;> simp only at ih ⊢
    · obtain ⟨hd, hk⟩ := ih
      have hrec : let r := record s (n + 1) (a (n + 1))
          (r.pending ++ r.asked).Nodup ∧
            ∀ k ∈ r.pending ++ r.asked, 0 < k ∧ k ≤ n + 1 ∧ a k = .unknown := by
        cases ha : a (n + 1) with
        | no =>
          refine ⟨(List.nodup_append.1 hd).2.1, fun k h => ?_⟩
          have := hk k (List.mem_append_right _ h); exact ⟨this.1, by omega, this.2.2⟩
        | yes =>
          exact ⟨hd, fun k h => by have := hk k h; exact ⟨this.1, by omega, this.2.2⟩⟩
        | unknown =>
          refine ⟨List.nodup_cons.2 ⟨fun h => ?_, hd⟩, fun k h => ?_⟩
          · have := hk _ h; omega
          · rcases List.mem_cons.1 h with rfl | h
            · exact ⟨by omega, by omega, ha⟩
            · have := hk k h; exact ⟨this.1, by omega, this.2.2⟩
      have hsub := (looks_sublist o (record s (n + 1) (a (n + 1))).pending).append_right
        (record s (n + 1) (a (n + 1))).asked
      rcases hq : push o P s (n + 1) (a (n + 1)) with ⟨s', b⟩
      rw [push_eq] at hq
      have : s' = record s (n + 1) (a (n + 1)) ∨
          s'.pending ++ s'.asked = looks o (record s (n + 1) (a (n + 1))).pending ++
            (record s (n + 1) (a (n + 1))).asked := by
        split at hq
        · cases hq; exact .inl rfl
        · split at hq <;> cases hq <;> exact .inr rfl
      have hs' : (s'.pending ++ s'.asked).Nodup ∧
          ∀ k ∈ s'.pending ++ s'.asked, 0 < k ∧ k ≤ n + 1 ∧ a k = .unknown := by
        rcases this with h | h <;> rw [h]
        · exact hrec
        · exact ⟨hsub.nodup hrec.1, fun k hm => hrec.2 k (hsub.subset hm)⟩
      cases b <;> exact hs'
    · exact ⟨ih.1, fun k h => by have := ih.2 k h; exact ⟨this.1, by omega, this.2.2⟩⟩

theorem length_le_of_nodup : ∀ (n : Nat) (l : List Nat), l.Nodup → (∀ k ∈ l, 0 < k ∧ k ≤ n) →
    l.length ≤ n
  | 0, l, _, h => by
    cases l with
    | nil => simp
    | cons x _ => have := h x List.mem_cons_self; omega
  | n + 1, l, hd, h => by
    have := length_le_of_nodup n (l.erase (n + 1)) (hd.erase _) fun k hk => by
      have := h k (List.mem_of_mem_erase hk)
      have : k ≠ n + 1 := fun e => (hd.mem_erase_iff.1 hk).1 e
      omega
    by_cases hm : n + 1 ∈ l
    · have := List.length_erase_of_mem hm; omega
    · rw [List.erase_of_not_mem hm] at this; omega

/-- **What deferring costs.** The scan asks only about spans it deferred, and about each at
most once, whether it stops or not: at most `n` questions, never more than a scan that computes
every answer, whatever the input. Compare `asks_forced`. -/
theorem run_asks (o P a) (n : Nat) :
    let s := (run o P a n).1
    s.asked.Nodup ∧ (∀ k ∈ s.asked, k ≤ n ∧ a k = .unknown) ∧ s.asked.length ≤ n := by
  obtain ⟨h1, h2⟩ := run_deferred o P a n
  have hd := (List.nodup_append.1 h1).2.1
  have hk := fun k hk => h2 k (List.mem_append_right _ hk)
  exact ⟨hd, fun k h => (hk k h).2, length_le_of_nodup n _ hd fun k h => ⟨(hk k h).1, (hk k h).2.1⟩⟩

/-- A descending list inside `(a, b]` has at most `b - a` entries. -/
theorem length_le_of_sorted {a : Nat} : ∀ {l : List Nat} {b : Nat}, l.Pairwise (· > ·) →
    (∀ k ∈ l, a < k ∧ k ≤ b) → l.length ≤ b - a
  | [], _, _, _ => by simp
  | x :: xs, b, hs, hb => by
    rw [List.pairwise_cons] at hs
    have hx := hb x List.mem_cons_self
    have := length_le_of_sorted (a := a) (b := x - 1) hs.2 fun k hk => by
      have := hs.1 k hk; have := hb k (List.mem_cons_of_mem _ hk); omega
    simp only [List.length_cons]; omega

/-- The engine's fixed buffer of `P` deferred spans never overflows, not even in the instant
before the window is examined. -/
theorem pending_fits {o P j s a} (hi : Inv o P j s) (ha : a.Honest o (j + 1)) :
    (record s (j + 1) a).pending.length ≤ P := by
  have hr := pre_record hi ha
  have := length_le_of_sorted hr.sorted fun k hk => ⟨(hr.pend k hk).1, (hr.pend k hk).2⟩
  have := hr.wide; omega

/-- Any way at all of deciding whether the scan stops, by asking about spans one at a time and
choosing each question from the answers so far: a decision tree. -/
inductive Method
  | done (stops : Bool)
  | ask (k : Nat) (over notOver : Method)

/-- What the method concludes when the truth is `o`. -/
def Method.says (o : Nat → Bool) : Method → Bool
  | .done b => b
  | .ask k m m' => if o k then m.says o else m'.says o

/-- The spans it asks about when the truth is `o`. -/
def Method.asks (o : Nat → Bool) : Method → List Nat
  | .done _ => []
  | .ask k m m' => k :: if o k then m.asks o else m'.asks o

/-- No stop, if every multiple of `P + 1` is not over and neither is some span of each full
block of `P` between two of them. -/
theorem no_stop {f : Nat → Bool} {P n : Nat} (hsep : ∀ b, f (b * (P + 1)) = false)
    (hblk : ∀ b < (n + 1) / (P + 1), ∃ k, b * (P + 1) < k ∧ k < b * (P + 1) + (P + 1) ∧ f k = false) :
    ∀ j ≤ n, ¬ Stops f P j := by
  intro j hj ⟨h1, h2⟩
  have hd := Nat.div_add_mod j (P + 1)
  have hm := Nat.mod_lt j (show 0 < P + 1 by omega)
  rw [Nat.mul_comm] at hd
  have hs := hsep (j / (P + 1))
  have hb := hblk (j / (P + 1))
  rw [Nat.lt_iff_add_one_le, Nat.le_div_iff_mul_le (show 0 < P + 1 by omega), Nat.add_mul, Nat.one_mul] at hb
  generalize j / (P + 1) * (P + 1) = t at *
  by_cases h : j < t + P
  · have := h2 t h (by omega) (by omega); simp [hs] at this
  · obtain ⟨k, hk1, hk2, hk3⟩ := hb (by omega)
    have := h2 k (by omega) (by omega) (by omega); simp [hk3] at this

/-- The adversary. `K` is what has been asked, `f` the answers given, false elsewhere; it says
"over" as long as that leaves an unasked span in the block. -/
theorem adversary {P n : Nat} (m : Method) : ∀ (K : List Nat) (f : Nat → Bool),
    (∀ b, f (b * (P + 1)) = false) → (∀ k, k ∉ K → f k = false) →
    (∀ b < (n + 1) / (P + 1), ∃ k, b * (P + 1) < k ∧ k < b * (P + 1) + (P + 1) ∧ f k = false) →
    (∀ b < (n + 1) / (P + 1), ∀ k, b * (P + 1) < k → k < b * (P + 1) + (P + 1) → k ∉ K →
      ∀ i ∈ K, b * (P + 1) < i → i < b * (P + 1) + (P + 1) → f i = true) →
    (∀ o : Nat → Bool, (∀ k ∈ K, o k = f k) → (m.says o = true ↔ ∃ j ≤ n, Stops o P j)) →
    ∃ o : Nat → Bool, (∀ k ∈ K, o k = f k) ∧ (∀ j ≤ n, ¬ Stops o P j) ∧
      ∀ b < (n + 1) / (P + 1), ∀ k, b * (P + 1) < k → k < b * (P + 1) + (P + 1) →
        k ∈ K ∨ k ∈ m.asks o := by
  induction m with
  | done s =>
    intro K f hsep hout hblk hall hm
    have hno := no_stop hsep hblk
    refine ⟨f, fun _ _ => rfl, hno, fun b hb k h1 h2 => .inl ?_⟩
    refine Classical.byContradiction fun hk => ?_
    -- Everything unasked in the block may still be over, and then the scan stops there.
    have h := hm (fun i => if i ∉ K ∧ b * (P + 1) < i ∧ i < b * (P + 1) + (P + 1) then true else f i)
      (fun i hi => by simp [hi])
    have hstop : s = true := by
      refine h.2 ⟨b * (P + 1) + P, ?_, by omega, fun i h3 h4 _ => ?_⟩
      · rw [Nat.lt_iff_add_one_le, Nat.le_div_iff_mul_le (show 0 < P + 1 by omega), Nat.add_mul,
          Nat.one_mul] at hb
        omega
      · by_cases hi : i ∈ K
        · simp [hi, hall b hb k h1 h2 hk i hi (by omega) (by omega)]
        · exact ite_eq_left ⟨hi, by omega, by omega⟩
    obtain ⟨j, hj, hs⟩ := (hm f fun _ _ => rfl).1 hstop
    exact hno j hj hs
  | ask q m m' ihm ihm' =>
    intro K f hsep hout hblk hall hm
    -- Carry on below the answer `g q`, with `q` asked.
    have go : ∀ g : Nat → Bool, (∀ k ∈ K, g k = f k) → (∀ b, g (b * (P + 1)) = false) →
        (∀ k, k ∉ q :: K → g k = false) →
        (∀ b < (n + 1) / (P + 1), ∃ k, b * (P + 1) < k ∧ k < b * (P + 1) + (P + 1) ∧ g k = false) →
        (∀ b < (n + 1) / (P + 1), ∀ k, b * (P + 1) < k → k < b * (P + 1) + (P + 1) → k ∉ q :: K →
          ∀ i ∈ q :: K, b * (P + 1) < i → i < b * (P + 1) + (P + 1) → g i = true) →
        ∃ o : Nat → Bool, (∀ k ∈ K, o k = f k) ∧ (∀ j ≤ n, ¬ Stops o P j) ∧
          ∀ b < (n + 1) / (P + 1), ∀ k, b * (P + 1) < k → k < b * (P + 1) + (P + 1) →
            k ∈ K ∨ k ∈ (Method.ask q m m').asks o := by
      intro g hgf h1 h2 h3 h4
      have hm' : ∀ o : Nat → Bool, (∀ k ∈ q :: K, o k = g k) →
          ((if g q then m.says o else m'.says o) = true ↔ ∃ j ≤ n, Stops o P j) := by
        intro o ho
        have := hm o fun k hk => by rw [ho k (List.mem_cons_of_mem _ hk), hgf k hk]
        simpa only [Method.says, ho q List.mem_cons_self] using this
      have done : ∀ o : Nat → Bool, (∀ k ∈ q :: K, o k = g k) → (∀ j ≤ n, ¬ Stops o P j) →
          (∀ b < (n + 1) / (P + 1), ∀ k, b * (P + 1) < k → k < b * (P + 1) + (P + 1) →
            k ∈ q :: K ∨ k ∈ if g q then m.asks o else m'.asks o) →
          ∃ o : Nat → Bool, (∀ k ∈ K, o k = f k) ∧ (∀ j ≤ n, ¬ Stops o P j) ∧
            ∀ b < (n + 1) / (P + 1), ∀ k, b * (P + 1) < k → k < b * (P + 1) + (P + 1) →
              k ∈ K ∨ k ∈ (Method.ask q m m').asks o := fun o ho hs hc =>
        ⟨o, fun k hk => by rw [ho k (List.mem_cons_of_mem _ hk), hgf k hk], hs,
          fun b hb k hk1 hk2 => by
            have := hc b hb k hk1 hk2
            simp only [Method.asks, ho q List.mem_cons_self, List.mem_cons] at this ⊢
            rcases this with (h | h) | h
            · exact .inr (.inl h)
            · exact .inl h
            · exact .inr (.inr h)⟩
      cases hq : g q with
      | true =>
        simp only [hq, ite_true] at hm' done
        obtain ⟨o, h⟩ := ihm (q :: K) g h1 h2 h3 h4 hm'
        exact done o h.1 h.2.1 h.2.2
      | false =>
        simp only [hq, Bool.false_eq_true, ite_false] at hm' done
        obtain ⟨o, h⟩ := ihm' (q :: K) g h1 h2 h3 h4 hm'
        exact done o h.1 h.2.1 h.2.2
    by_cases hqK : q ∈ K
    · refine go f (fun _ _ => rfl) hsep (fun k hk => hout k fun h => hk (List.mem_cons_of_mem _ h))
        hblk fun b hb k h1 h2 hk i hi => hall b hb k h1 h2 (fun h => hk (List.mem_cons_of_mem _ h)) i ?_
      rcases List.mem_cons.1 hi with rfl | hi <;> assumption
    by_cases hx : ∃ b < (n + 1) / (P + 1), (b * (P + 1) < q ∧ q < b * (P + 1) + (P + 1)) ∧
        ∃ k, b * (P + 1) < k ∧ k < b * (P + 1) + (P + 1) ∧ k ∉ K ∧ k ≠ q
    · -- Another span of its block is unasked: over.
      obtain ⟨b, hb, hq, k', hk1, hk2, hk3, hk4⟩ := hx
      have block : ∀ c, c * (P + 1) < q → q < c * (P + 1) + (P + 1) → c = b := by
        intro c h1 h2
        rcases Nat.lt_trichotomy c b with h | h | h
        · have := Nat.mul_le_mul_right (P + 1) h; rw [Nat.succ_mul] at this; omega
        · exact h
        · have := Nat.mul_le_mul_right (P + 1) h; rw [Nat.succ_mul] at this; omega
      refine go (fun i => if i = q then true else f i)
        (fun k hk => by have : k ≠ q := fun h => hqK (h ▸ hk); simp [this]) (fun c => ?_)
        (fun k hk => ?_) (fun c hc => ?_) (fun c hc k h1 h2 hk i hi h3 h4 => ?_)
      · have : c * (P + 1) ≠ q := by
          intro h
          rcases Nat.lt_or_ge b c with h' | h'
          · have := Nat.mul_le_mul_right (P + 1) h'; rw [Nat.succ_mul] at this; omega
          · have := Nat.mul_le_mul_right (P + 1) h'; omega
        simp [this, hsep c]
      · simp only [List.mem_cons, not_or] at hk; simp [hk.1, hout k hk.2]
      · by_cases h : c = b
        · subst h; exact ⟨k', hk1, hk2, by simp [hk4, hout k' hk3]⟩
        · obtain ⟨k, h1, h2, h3⟩ := hblk c hc
          have : k ≠ q := fun e => h (block c (e ▸ h1) (e ▸ h2))
          exact ⟨k, h1, h2, by simp [this, h3]⟩
      · by_cases e : i = q
        · simp [e]
        · simp only [List.mem_cons, not_or, e, false_or] at hk hi
          simp [e, hall c hc k h1 h2 hk.2 i hi h3 h4]
    · -- The last of its block, or in none: not over.
      refine go f (fun _ _ => rfl) hsep (fun k hk => hout k fun h => hk (List.mem_cons_of_mem _ h))
        hblk fun b hb k h1 h2 hk i hi h3 h4 => ?_
      simp only [List.mem_cons, not_or] at hk
      rcases List.mem_cons.1 hi with rfl | hi
      · exact absurd ⟨b, hb, ⟨h3, h4⟩, k, h1, h2, hk.2, hk.1⟩ hx
      · exact hall b hb k h1 h2 hk.2 i hi h3 h4

/-- A list holding `P` consecutive numbers is `P` longer than one holding the rest of it. -/
theorem drop_block (t : Nat) : ∀ (P : Nat) (Q : List Nat), (∀ k, t < k → k ≤ t + P → k ∈ Q) →
    ∃ Q' : List Nat, Q'.length + P = Q.length ∧ ∀ k ∈ Q, (k ≤ t ∨ t + P < k) → k ∈ Q'
  | 0, Q, _ => ⟨Q, rfl, fun _ h _ => h⟩
  | P + 1, Q, h => by
    obtain ⟨Q', h1, h2⟩ := drop_block t P Q fun k h3 h4 => h k h3 (by omega)
    have hm := h2 _ (h (t + P + 1) (by omega) (by omega)) (by omega)
    have := List.length_erase_of_mem hm
    have := List.length_pos_of_mem hm
    exact ⟨Q'.erase (t + P + 1), by omega, fun k hk hb =>
      (List.mem_erase_of_ne (by omega)).2 (h2 k hk (by omega))⟩

theorem length_of_blocks {P : Nat} : ∀ (B : Nat) (Q : List Nat),
    (∀ b < B, ∀ k, b * (P + 1) < k → k < b * (P + 1) + (P + 1) → k ∈ Q) → P * B ≤ Q.length
  | 0, _, _ => by simp
  | B + 1, Q, h => by
    obtain ⟨Q', h1, h2⟩ := drop_block (B * (P + 1)) P Q fun k h3 h4 => h B (by omega) k h3 (by omega)
    have := length_of_blocks B Q' fun b hb k h3 h4 => by
      have := Nat.mul_le_mul_right (P + 1) hb
      rw [Nat.succ_mul] at this
      exact h2 k (h b (by omega) k h3 h4) (by omega)
    rw [Nat.mul_succ]; omega

/-- **No order of asking is safe from asking nearly everything.** Whatever questions a method
asks, and however it picks the next from the answers so far, if it is always right about
whether the scan stops within `n` spans then some scan of `n` spans that never stops makes it
ask about at least `P * ⌊(n + 1) / (P + 1)⌋` of them: `P` in every `P + 1`. -/
theorem asks_forced {P n : Nat} (hP : 0 < P) (m : Method)
    (hm : ∀ o : Nat → Bool, m.says o = true ↔ ∃ j ≤ n, Stops o P j) :
    ∃ o : Nat → Bool, (∀ j ≤ n, ¬ Stops o P j) ∧
      P * ((n + 1) / (P + 1)) ≤ (m.asks o).length := by
  obtain ⟨o, _, h1, h2⟩ := adversary (P := P) (n := n) m [] (fun _ => false) (fun _ => rfl)
    (fun _ _ => rfl) (fun b _ => ⟨b * (P + 1) + 1, by omega, by omega, rfl⟩) (by simp)
    fun o _ => hm o
  exact ⟨o, h1, length_of_blocks _ _ fun b hb k h3 h4 => by simpa using h2 b hb k h3 h4⟩

end Inkvec.CutOff
