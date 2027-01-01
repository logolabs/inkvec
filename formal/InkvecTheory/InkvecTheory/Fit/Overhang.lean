/-
Copyright (c) 2026 LogoLabs. Released under the Apache 2.0 licence (see LICENSE).
-/
import InkvecTheory.NullSpace
import InkvecTheory.Deconvolution

/-!
# A polygon with the right areas sticks out

The boundary solve finds a polygon with one vertex per pixel border whose pixel areas are the
picture's, and the fit then reads its vertices as points of the outline. They are not: a chord
cuts every bend short, so a polygon with the *right* areas has to stand outside the bend at its
vertices.

* `overhang`: for every cubic outline, every such polygon is the outline less a twelfth of its
  bend at each vertex, plus a multiple of the one pattern the pixels cannot see (the zigzag of
  `polyline_kernel`). Nothing else is possible.
* `overhang_undone`: adding a twelfth of the polygon's own second difference takes that back
  **exactly**, for every cubic, and leaves only two thirds of whatever zigzag there was.

So the correction needs no estimate of the outline's shape: the polygon's own turn at a vertex
says how far to move it. `boundary_opt/doubt.rs` applies it before anything is fitted.
-/

namespace Inkvec

open Set MeasureTheory Finset

/-- **What the vertices of a polygon with the right areas are.** One vertex per pixel border,
every column mean that of the cubic `f`: then `z k = f k - f''(k)/12`, up to the zigzag. -/
theorem overhang (c₀ c₁ c₂ c₃ : ℝ) (z : ℕ → ℝ) (n : ℕ)
    (hz : ∀ i < n, ∫ x in (i : ℝ)..(i + 1), polyline z n x =
      ∫ x in (i : ℝ)..(i + 1), cubic c₀ c₁ c₂ c₃ x) :
    ∃ δ, ∀ k ≤ n, z k = cubic c₀ c₁ c₂ c₃ k - (2 * c₂ + 6 * c₃ * k) / 12 + zigzag δ k := by
  set w : ℕ → ℝ := fun k => z k - (cubic c₀ c₁ c₂ c₃ k - (2 * c₂ + 6 * c₃ * k) / 12) with hw
  have hker := polyline_kernel w n (fun i hi => by
    have h := hz i hi
    rw [integral_polyline_column z n i hi, integral_cubic] at h
    rw [integral_polyline_column w n i hi]
    simp only [hw]
    unfold cubicPrim at h
    unfold cubic
    push_cast
    linarith)
  refine ⟨w 0, fun k hk => ?_⟩
  have := hker k hk
  simp only [hw] at this ⊢
  linarith

/-- **The overhang undone, exactly.** Moving each inner vertex by a twelfth of the polygon's
second difference puts it on the cubic; a zigzag shrinks to two thirds. -/
theorem overhang_undone (c₀ c₁ c₂ c₃ : ℝ) (z : ℕ → ℝ) (n : ℕ)
    (hz : ∀ i < n, ∫ x in (i : ℝ)..(i + 1), polyline z n x =
      ∫ x in (i : ℝ)..(i + 1), cubic c₀ c₁ c₂ c₃ x) :
    ∃ δ, (∀ k ≤ n, z k = cubic c₀ c₁ c₂ c₃ k - (2 * c₂ + 6 * c₃ * k) / 12 + zigzag δ k) ∧
      ∀ k, k + 2 ≤ n → z (k + 1) + (z k - 2 * z (k + 1) + z (k + 2)) / 12 =
        cubic c₀ c₁ c₂ c₃ (k + 1 : ℕ) + 2 / 3 * zigzag δ (k + 1) := by
  obtain ⟨δ, h⟩ := overhang c₀ c₁ c₂ c₃ z n hz
  refine ⟨δ, h, fun k hk => ?_⟩
  rw [h k (by omega), h (k + 1) (by omega), h (k + 2) hk]
  unfold cubic zigzag
  push_cast
  ring

end Inkvec
