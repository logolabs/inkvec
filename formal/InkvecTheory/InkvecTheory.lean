/-
Copyright (c) 2026 LogoLabs. Released under the Apache 2.0 licence (see LICENSE).
-/
import InkvecTheory.Basic
import InkvecTheory.Coverage
import InkvecTheory.NullSpace
import InkvecTheory.Identifiability
import InkvecTheory.Deconvolution
import InkvecTheory.LevelSetBias
import InkvecTheory.Quantization
import InkvecTheory.ThinStroke
import InkvecTheory.Rank
import InkvecTheory.Noise
import InkvecTheory.Supersampling
import InkvecTheory.Naturality
import InkvecTheory.Gen.Expr
import InkvecTheory.Gen.Rust
import InkvecTheory.Gen.Strip
import InkvecTheory.Design.Layers
import InkvecTheory.Design.Noise
import InkvecTheory.Gen.Design
import InkvecTheory.Windows
import InkvecTheory.Gen.Evidence
import InkvecTheory.Search.CutOff
import InkvecTheory.Search.TakeBack
import InkvecTheory.Fit.Overhang
import InkvecTheory.Fit.Envelope
import InkvecTheory.Fit.Price
import InkvecTheory.Fit.Joints
import InkvecTheory.Invert.Zone
import InkvecTheory.Invert.Merge
import InkvecTheory.Invert.Search
import InkvecTheory.Invert.Corner

/-!
# Inkvec theory: inverting box-filter rasterisation

Machine-checked theorems behind inkvec's coverage-first design. `README.md` maps each
theorem to the code it bears on; `Audit.lean` prints the axioms each depends on.
-/
