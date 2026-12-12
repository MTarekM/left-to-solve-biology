# A natural Lyapunov candidate for δ = 0, and why it is NOT universal (counterexamples included)

**Problem:** `ross-macdonald-waning-immunity-global-stability`. **Status:** negative/partial. The candidate below
satisfies V̇ ≤ 0 on large random samples, but an adversarial search found genuine counterexamples, verified at 60 digits.
So it is **not** a Lyapunov function for all parameters. The model still converges in those cases, so global stability
itself remains plausible. This note is meant to save others from following the same path.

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

## Counterexample (adversarial search)
After nondimensionalising (time in units of 1/(μ_h+r₁), I* = I_v* = 1), V̇/a depends only on ε = μ_h/(μ_h+r₁),
ω = r₂/(μ_h+r₁), σ = S*/I*, τ = S_v*/I_v* and the state ratios u = S/S*, y = R/R*, v = S_v/S_v*. Differential evolution,
minimising −V̇ divided by the sum of its nonpositive parts, found points with **V̇ > 0**. With all parameters restricted
to [10⁻², 10²], one example is

    ε ≈ 0.00985, ω ≈ 100.5, σ ≈ 0.0229, τ ≈ 100.5, at u ≈ 0.125, y ≈ 5e-14 (R ≈ 0), v ≈ 0.985,

where −V̇/a = −0.194 (60-digit arithmetic). The regime is fast waning (r₂ ≫ r₁), small natural mortality and R near 0.
Unbounded searches find more extreme ones. At these parameters (R₀ ≈ 6.75, μ_v ∈ {0.01, 1, 100}), simulations of the
full 5-dimensional model from 25 random initial states still converge to E* (relative error < 1e-11 at the end time). So
the failure belongs to this function, not to the conjecture.

## Random-sampling evidence (insufficient, as the counterexample shows)
- **6000 random parameter sets**, log-uniform over factors up to 10¹⁰ (all with R₀ > 1). V̇ is evaluated at about 25,000
  points per set: uniform in the feasible region, plus points concentrated near every face and corner and near E*.
  Every point where V̇ looked ≥ 0 in floating point was re-evaluated at 50 significant digits. Result: no point with
  V̇ > 0 among the samples. The failing region above was simply never sampled.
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

## Parameter-dependent weights (update)
With V_θ = W_S + W_I + k(W_Sv + W_Iv) + θ·(r₂/(2r₁N))(R − R*)², V̇ is affine in θ. A cutting-plane loop (an LP chooses the
weights; differential evolution then searches for a state with V̇ > 0; any such state is added and the LP is re-solved)
**certified, against that adversary, a valid θ at every one of 13 parameter points tried**. These include the
counterexample point above, where θ ≈ 0.077 works but θ = 1 fails. Often θ = 0, the plain classical function, already
works. A positive θ is needed only when waning is fast (ω = r₂/(μ_h+r₁) ≫ 1).

So the approach is not dead, but the weight must depend on the parameters, and no fixed multiple works:
- c = κ(μ_h + r₁)/(r₁N) (that is, θ = κ/ω): κ = 2 passed 60 random points but is too small at the fast-waning point
  (which needs κ ≳ 10.6). κ = 8 and κ = 30 fail at 2–3 of 60 points, mainly with slow waning and S* ≫ I*.
- Valid θ windows at 8 points (θ in units of r₂/(r₁N)), given as (ε, ω, σ, τ): [lower, upper]:
  (0.818, 117.5, 27.3, 0.037): [0, 546]; (0.989, 0.00264, 47.2, 35.3): [0, 2.3e6]; (0.405, 0.0941, 0.0700, 0.0528):
  [0, 5704]; (0.514, 1.90, 382, 33.5): [0, 279]; (0.812, 353, 0.0328, 0.0170): [0, 4753]; (0.00418, 0.00380, 1.20,
  0.667): [0, 2.6e5]; (0.993, 4.71, 1.18, 0.963): [0, 17685]; (0.111, 346, 0.114, 31.9): [0.031, 0.215].

## Directions
- Use a weight c (and possibly k) that depends on the parameters, or add further terms (for example W_R or (S − S*)(R − R*)),
  and check each candidate with the adversarial search before attempting a proof.
- Try the geometric (Li–Muldowney second-compound) approach on the 3-dimensional limiting system.

## If some V with V̇ ≤ 0 is found
LaSalle's principle on the limiting system gives global attraction to E* (the largest invariant set in {V̇ = 0} is
{E*}). The theory of asymptotically autonomous systems (Thieme 1992; Castillo-Chavez & Thieme 1995) then lifts this to
the full five-dimensional system with δ = 0. The disease-free boundary is repelling when R₀ > 1.

Developed with an AI assistant (Claude); numerics in Python (NumPy, SciPy, mpmath, sympy).
