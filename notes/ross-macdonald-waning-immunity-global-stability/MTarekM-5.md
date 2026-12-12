# The case δ > 0: a Lyapunov function with quadratic terms in N and R, reduced to a one-variable condition

**Problem:** `ross-macdonald-waning-immunity-global-stability`. **Status:**

- A rigorous reduction: for any δ ≥ 0, global stability follows from a one-variable inequality.
- Numerical evidence that the inequality holds for most parameters.
- It is not yet a parameter-free proof, and the per-parameter checks are on a fine grid, not yet interval-certified.

## Why the compound-matrix method (note 4) stalls for δ > 0
When the host total N varies, the limiting system is 4-D, in (I, R, I_v, N). The three pairs involving N in the 6×6 second compound form a block equal to the 3×3 Jacobian of (I, R, I_v) minus μ_h. A diagonal weight would therefore need that flow to contract at rate μ_h.

At a test point, the best diagonal monomial weight gives a measure of +0.45, against μ_h = 0.02.

## Lyapunov function
Let X = S−S*, Y = R−R*, Z = I−I* and W = N−N* = X+Y+Z. Take

    V = W_S + W_I + k(W_Sv + W_Iv) + (A/2) W² + (B/2) Y² + C Y W,   with A, B > 0 and C real.

The two new equations needed are N' = −μ_h W − δ Z and R' = r₁ Z − m₂ Y, with m₂ = μ_h + r₂. Then

    −V' = a_G G̃ + μ_h X²/S − r₂ X Y/S + Q(W, Y, Z),
    Q = B m₂ Y² − B r₁ Y Z + A μ_h W² + A δ W Z + C(μ_h+m₂) Y W + C δ Y Z − C r₁ W Z,

where a_G = β_v I_v* S* and G̃ ≥ g(u) = 1/u + 3u^{1/3} − 4, with u = S/S*. This is the same bound as for δ = 0.

## Theorem (reduction)
Suppose that for some A, B > 0 and C, and every 0 < u < Λ_h/(μ_h S*), the condition below holds, with equality only at u = 1:

    min over (W, Y) in T(u) of  [ a_G g(u) + μ_h S*(u−1)²/u − r₂ (u−1) Y/u + Q(W, Y, W−Y−X) ] ≥ 0.

Here X = S*(u−1), and T(u) is the feasible triangle Y ≥ −R*, Z ≥ −I*, W ≤ Λ_h/μ_h − N* (+η).

Then E* is globally asymptotically stable for every δ ≥ 0. The argument runs on the limiting system with the vector total at N_v, and lifts to the full system by asymptotic autonomy.

A quadratic's minimum over a triangle is elementary: compare the vertices, the three edge minima and the interior stationary point. So the condition is one-dimensional in u.

## Checks
- **The decomposition:** −V' and the bound G̃ ≥ g(u) were checked against the vector field at 600,000 random states, with random (A, B, C) including negative C (`chk5.py`).
- **Coverage, δ > 0:** for random parameters with every ratio log-uniform in e^±2.3, the condition holds at 40/40 sets. With e^±4.6 it holds at 37/40. The 3 failures are marginal (minimum ≈ −1e-3) and lie at extreme δ/μ_h or r₁/(μ_h+r₂).
- **Coverage, δ = 0:** the condition covers 18 of 20 random points of the corner that notes 2–4 miss (ε → 0, ρ > 1).
