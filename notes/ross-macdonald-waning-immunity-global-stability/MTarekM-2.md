# A candidate Lyapunov function for δ = 0 (numerical evidence, not yet a proof)

**Problem:** `ross-macdonald-waning-immunity-global-stability`. **Status:** a conjecture with strong numerical support,
offered to help whoever proves the positive direction. It is not a proof.

## Setting
Take δ = 0. Then N = S_h + I_h + R_h satisfies N' = Λ_h − μ_h N and M = S_v + I_v satisfies M' = Λ_v − μ_v M,
so both converge to N* = Λ_h/μ_h and M* = Λ_v/μ_v. On the limiting system (N ≡ N*, M ≡ M*), the state is
(I, R, I_v), with S = N − I − R and S_v = M − I_v. Write W_X = X − X* − X* ln(X/X*) ≥ 0.

## Candidate

    V = W_S + W_I + k (W_Sv + W_Iv) + (r₂ / (2 r₁ N)) (R − R*)²,     k = β_v I_v* S* / (β_h S_v* I*)

The first four terms are the classical vector–host function. The last term is new, and so is its weight
r₂/(2r₁N), with N the total host population.

## Exact derivative (checked symbolically with sympy)
With s = S − S*, s_v = S_v − S_v*, r = R − R*, a = β_v I_v* S*:

    V̇ = − a·G − k μ_v s_v²/S_v − μ_h s²/S + r₂ (I + R) r s /(S N) − r₂ (r₁ + r₂ + μ_h)/(r₁ N) · r²,

    G = S*/S + S_v*/S_v + (I_v S I*)/(I_v* S* I) + (S_v I I_v*)/(S_v* I* I_v) − 4 ≥ 0 (AM–GM, the four ratios multiply to 1).

Every term is ≤ 0 except the cross term r₂ (I+R) r s/(S N). Proving V̇ ≤ 0 therefore means showing that this
cross term is dominated by the others.

## Evidence
- **6000 random parameter sets**, log-uniform over factors up to 10¹⁰ (all with R₀ > 1). V̇ is evaluated at about 25,000
  points per set: uniform in the feasible region, plus points concentrated near every face and corner and near E*.
  Every point where V̇ looked ≥ 0 in floating point was re-evaluated at 50 significant digits. Result: **no point with
  V̇ > 0**.
- **Long simulations** (LSODA, rtol 1e-10) in the hardest parameter regimes (r₁/μ_h up to about 180) converge to E*
  from all 40 random initial states per set.

## What does not work (to save others time)
- Replacing the R term by a Volterra W_R term, or using I, R, I_v Volterra terms only: these work only with
  per-parameter weights. No fixed formula worked.
- Weight r₂/(r₁S*) (the analogue of O'Regan et al.'s SIRS choice): fails, confirmed at 50 digits, in about 1% of
  high-transmission sets (S*/N ≈ 1e-5).
- Weights θ·r₂/(r₁S*): θ = 1/2 fails in 38/3000 wide-range sets, and θ = 1/4 fails as well.
- Among the formulas tested, c = r₂/(r₁N), r₂/(r₁(S*+R*)), r₂/(r₁(S*+I*)) and r₂/(r₁(S*+2R*)) were inside the
  admissible window for all 2000 sets checked. r₂/(r₁N) is the simplest.
- Bounding G below only by its S-part, G ≥ S*/S + 3(S/S*)^{1/3} − 4, and dropping the vector terms is **too lossy**:
  the resulting one-variable inequality fails in 4–14% of sets. A proof must use the I- and I_v-dependence of G.

## If V̇ ≤ 0 is proved
LaSalle's principle on the limiting system gives global attraction to E* (the largest invariant set in {V̇ = 0} is
{E*}). The theory of asymptotically autonomous systems (Thieme 1992; Castillo-Chavez & Thieme 1995) then lifts this to
the full five-dimensional system with δ = 0. The disease-free boundary is repelling when R₀ > 1.

Developed with an AI assistant (Claude); numerics in Python (NumPy, SciPy, mpmath, sympy).
