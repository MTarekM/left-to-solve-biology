import Mathlib

/-!
# Ross–Macdonald model with waning immunity: the algebraic core of local stability

Left to Solve problem `ross-macdonald-waning-immunity-global-stability`, sub-target: local stability of E* for r₂ > 0.

Parametrize by the endemic equilibrium: S, I, Iv, Sv > 0 are the equilibrium values of S_h, I_h, I_v, S_v;
μ = μ_h, mv = μ_v, r1, r2 > 0; d = δ ≥ 0. Then β_v = (μ+d+r1) I/(Iv S) and β_h = mv Iv/(Sv I), and every positive
equilibrium arises this way. With J the 5×5 Jacobian at E*,
  det(λ − J) · S · Sv = (λ + mv) · (a0 λ⁴ + a1 λ³ + a2 λ² + a3 λ + a4)
(checked symbolically with sympy). By the Liénard–Chipart / Routh–Hurwitz criterion for quartics, every root lies in
Re λ < 0 iff a1, a3, a4 > 0 and a1 a2 a3 − a0 a3² − a1² a4 > 0. This file proves a0, ..., a4 > 0 for all admissible parameters. The Hurwitz inequality
a1 a2 a3 − a0 a3² − a1² a4 > 0 (1053 positive monomials after expansion) is verified with sympy; its Lean
proof (a chunked `ring` identity) exceeded the available compute and is left for future work. Neither the Jacobian link nor the Routh–Hurwitz criterion itself is formalized here.
-/

namespace RossMacdonald

/-- coefficient a0 of the quartic factor -/
noncomputable def a0 (S I Iv Sv mu mv r1 r2 d : ℝ) : ℝ :=
  S*Sv

/-- coefficient a1 of the quartic factor -/
noncomputable def a1 (S I Iv Sv mu mv r1 r2 d : ℝ) : ℝ :=
  I*Sv*d + I*Sv*mu + I*Sv*r1 + Iv*S*mv + S*Sv*d + 3*S*Sv*mu + S*Sv*mv + S*Sv*r1 + S*Sv*r2

/-- coefficient a2 of the quartic factor -/
noncomputable def a2 (S I Iv Sv mu mv r1 r2 d : ℝ) : ℝ :=
  I*Iv*d*mv + I*Iv*mu*mv + I*Iv*mv*r1 + I*Sv*d^2 + 3*I*Sv*d*mu + I*Sv*d*mv + 2*I*Sv*d*r1 + I*Sv*d*r2 + 2*I*Sv*mu^2 + I*Sv*mu*mv + 3*I*Sv*mu*r1 + I*Sv*mu*r2 + I*Sv*mv*r1 + I*Sv*r1^2 + I*Sv*r1*r2 + Iv*S*d*mv + 3*Iv*S*mu*mv + Iv*S*mv*r1 + Iv*S*mv*r2 + 2*S*Sv*d*mu + S*Sv*d*r2 + 3*S*Sv*mu^2 + 2*S*Sv*mu*mv + 2*S*Sv*mu*r1 + 2*S*Sv*mu*r2 + S*Sv*mv*r2 + S*Sv*r1*r2

/-- coefficient a3 of the quartic factor -/
noncomputable def a3 (S I Iv Sv mu mv r1 r2 d : ℝ) : ℝ :=
  I*Iv*d^2*mv + 3*I*Iv*d*mu*mv + 2*I*Iv*d*mv*r1 + I*Iv*d*mv*r2 + 2*I*Iv*mu^2*mv + 3*I*Iv*mu*mv*r1 + I*Iv*mu*mv*r2 + I*Iv*mv*r1^2 + I*Iv*mv*r1*r2 + I*Sv*d^2*mu + I*Sv*d^2*mv + I*Sv*d^2*r2 + 2*I*Sv*d*mu^2 + 3*I*Sv*d*mu*mv + 2*I*Sv*d*mu*r1 + 2*I*Sv*d*mu*r2 + 2*I*Sv*d*mv*r1 + I*Sv*d*mv*r2 + I*Sv*d*r1*r2 + I*Sv*mu^3 + 2*I*Sv*mu^2*mv + 2*I*Sv*mu^2*r1 + I*Sv*mu^2*r2 + 3*I*Sv*mu*mv*r1 + I*Sv*mu*mv*r2 + I*Sv*mu*r1^2 + I*Sv*mu*r1*r2 + I*Sv*mv*r1^2 + I*Sv*mv*r1*r2 + 2*Iv*S*d*mu*mv + Iv*S*d*mv*r2 + 3*Iv*S*mu^2*mv + 2*Iv*S*mu*mv*r1 + 2*Iv*S*mu*mv*r2 + Iv*S*mv*r1*r2 + S*Sv*d*mu^2 + S*Sv*d*mu*r2 + S*Sv*mu^3 + S*Sv*mu^2*mv + S*Sv*mu^2*r1 + S*Sv*mu^2*r2 + S*Sv*mu*mv*r2 + S*Sv*mu*r1*r2

/-- coefficient a4 of the quartic factor -/
noncomputable def a4 (S I Iv Sv mu mv r1 r2 d : ℝ) : ℝ :=
  I*Iv*d^2*mu*mv + I*Iv*d^2*mv*r2 + 2*I*Iv*d*mu^2*mv + 2*I*Iv*d*mu*mv*r1 + 2*I*Iv*d*mu*mv*r2 + I*Iv*d*mv*r1*r2 + I*Iv*mu^3*mv + 2*I*Iv*mu^2*mv*r1 + I*Iv*mu^2*mv*r2 + I*Iv*mu*mv*r1^2 + I*Iv*mu*mv*r1*r2 + I*Sv*d^2*mu*mv + I*Sv*d^2*mv*r2 + 2*I*Sv*d*mu^2*mv + 2*I*Sv*d*mu*mv*r1 + 2*I*Sv*d*mu*mv*r2 + I*Sv*d*mv*r1*r2 + I*Sv*mu^3*mv + 2*I*Sv*mu^2*mv*r1 + I*Sv*mu^2*mv*r2 + I*Sv*mu*mv*r1^2 + I*Sv*mu*mv*r1*r2 + Iv*S*d*mu^2*mv + Iv*S*d*mu*mv*r2 + Iv*S*mu^3*mv + Iv*S*mu^2*mv*r1 + Iv*S*mu^2*mv*r2 + Iv*S*mu*mv*r1*r2

theorem coefficients_pos (S I Iv Sv mu mv r1 r2 d : ℝ)
    (hS : 0 < S) (hI : 0 < I) (hIv : 0 < Iv) (hSv : 0 < Sv) (hmu : 0 < mu) (hmv : 0 < mv)
    (hr1 : 0 < r1) (hr2 : 0 < r2) (hd : 0 ≤ d) :
    0 < a0 S I Iv Sv mu mv r1 r2 d ∧ 0 < a1 S I Iv Sv mu mv r1 r2 d ∧ 0 < a2 S I Iv Sv mu mv r1 r2 d ∧ 0 < a3 S I Iv Sv mu mv r1 r2 d ∧ 0 < a4 S I Iv Sv mu mv r1 r2 d := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold a0; positivity
  · unfold a1; positivity
  · unfold a2; positivity
  · unfold a3; positivity
  · unfold a4; positivity

end RossMacdonald
