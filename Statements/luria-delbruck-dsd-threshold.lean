import Mathlib

/-!
Draft formal statement for the Left to Solve biology problem
`luria-delbruck-dsd-threshold` (Pakes, Axioms 11 (2022) 584).

ψ_γ(x) = x (x^(-γ) - (x+1)^(-γ)).
γ_i is the unique γ > 0 with ψ_γ(i+1) = ψ_γ(i+2).

Claim: γ_i is uniquely defined, strictly decreasing, tends to 0, and for
γ in (γ_{i+1}, γ_i) the sequence n ↦ ψ_γ(n), n ≥ 1, increases strictly up to
n = i+2 and is nonincreasing afterwards.

Formalizes the main target of the problem file: every γᵢ unique, (γᵢ) strictly
decreasing to 0, and n ↦ ψ_γ(n) strictly increasing up to n = i+2 and nonincreasing
afterwards for γ ∈ (γᵢ₊₁, γᵢ). The warm-up (γ > γ₀ ⇒ nonincreasing) follows from it.
-/

theorem Bio.luria_delbruck_dsd_threshold.statement :
    let ψ : ℝ → ℝ → ℝ := fun γ x => x * (x ^ (-γ) - (x + 1) ^ (-γ))
    ∃ g : ℕ → ℝ,
      (∀ i : ℕ, 0 < g i ∧ ψ (g i) ((i : ℝ) + 1) = ψ (g i) ((i : ℝ) + 2) ∧
        ∀ γ : ℝ, 0 < γ → ψ γ ((i : ℝ) + 1) = ψ γ ((i : ℝ) + 2) → γ = g i) ∧
      StrictAnti g ∧
      Filter.Tendsto g Filter.atTop (nhds 0) ∧
      ∀ (i : ℕ) (γ : ℝ), g (i + 1) < γ → γ < g i →
        (∀ n : ℕ, 1 ≤ n → n < i + 2 → ψ γ (n : ℝ) < ψ γ ((n : ℝ) + 1)) ∧
        (∀ n : ℕ, i + 2 ≤ n → ψ γ ((n : ℝ) + 1) ≤ ψ γ (n : ℝ)) := by
  sorry
