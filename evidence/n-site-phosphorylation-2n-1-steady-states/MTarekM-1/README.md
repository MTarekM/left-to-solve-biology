# 9 nondegenerate positive steady states for the 5-site phosphorylation network

**Result.** For n = 5, the sequential distributive phosphorylation/dephosphorylation network
(S_i + E <-> ES_i -> S_{i+1} + E, S_{i+1} + F <-> FS_{i+1} -> S_i + F, i = 0..4, mass action)
has exactly 9 = 2n − 1 nondegenerate positive steady states in one stoichiometric compatibility
class for the explicit positive rational rate constants and totals embedded in `run.py`
(field `DATA`; 30 rate constants plus E_tot, F_tot, S_tot). This attains the Wang–Sontag upper
bound for n = 5, which was previously realized only for n ≤ 4 (Flockerzi–Holstein–Conradi 2014).

Rounded values (exact rationals are in run.py):

| i | kon | koff | kcat | lon | loff | lcat |
|---|---|---|---|---|---|---|
| 0 | 1 | 1.34327e-3 | 1.34327e-3 | 1 | 7.51821e20 | 3.11977e17 |
| 1 | 1 | 4.1368e7 | 4.1368e7 | 1 | 1.39501e5 | 1.31809e4 |
| 2 | 1 | 1.38736e9 | 1.53564e6 | 1 | 1.92688e-5 | 1.92688e-5 |
| 3 | 1 | 1918.32 | 1918.32 | 1 | 80.2723 | 7.50361 |
| 4 | 1 | 10.7435 | 3.07003e-8 | 1 | 4.87434e-11 | 4.87434e-11 |

E_tot ≈ 0.0192064, F_tot ≈ 0.234512, S_tot ≈ 0.447277. (kon/koff/kcat belong to the kinase step
S_i -> S_{i+1}; lon/loff/lcat to the phosphatase step S_{i+1} -> S_i.) The constants span many
orders of magnitude; the claim is purely mathematical.

**Method (what run.py checks, in exact arithmetic).**
1. Steady-state parametrization. At steady state ES_i = E S_i / K_i, FS_{i+1} = F S_{i+1} / L_i with
   K_i = (koff_i + kcat_i)/kon_i, L_i = (loff_i + lcat_i)/lon_i, and flux balance
   kcat_i ES_i = lcat_i FS_{i+1} gives S_i = S_0 u^i Λ_i, where u = E/F and Λ_i = ∏_{j<i} λ_j,
   λ_j = kcat_j L_j / (lcat_j K_j). With P = Σ Λ_i u^i/K_i, Q = Σ Λ_i u^i/L_{i−1}, T = Σ Λ_i u^i, the
   enzyme conservation laws give S_0 = (E_tot − u F_tot)/(u F_tot P − E_tot Q) and
   F = (u F_tot P − E_tot Q)/(u (P − Q)), E = uF. Positive steady states are in bijection with the
   u > 0 where S_0 > 0, F > 0 and the substrate law S_tot = S_0 (T + F(uP + Q)) holds. Clearing
   denominators gives a polynomial G(u) with rational coefficients (degree 11 here).
2. G is checked squarefree (Sturm chain ends in a nonzero constant), and its positive roots are
   isolated by exact bisection with Sturm sequences over Q (10 positive roots).
3. Each isolating interval is shrunk until N = E_tot − uF_tot, D/u and P − Q have no root in it
   (Sturm counts), so their signs are exact; 9 roots give S_0 > 0 and F > 0, hence all 18
   concentrations positive.
4. For each of the 9, the steady state is enclosed with mpmath interval arithmetic (100 digits,
   u enclosed in an interval of relative width 1e-60): all concentrations are certified > 0, and
   the Jacobian of the full 18-species mass-action system, with the rows of E, F and S_0 replaced
   by the three conservation laws, has an interval determinant excluding 0 (nondegeneracy on the
   compatibility class). The determinants alternate in sign, as degree theory predicts.

**Error analysis.** Steps 1–3 are exact rational arithmetic (fractions.Fraction); no rounding
occurs. Step 4 uses outward-rounded interval arithmetic, so the enclosures are rigorous; the
determinant intervals are far from 0 (|det| ≥ 1e10). The printed interval is the integer count.

**Independent cross-check (not part of run.py).** With sympy (exact real-root isolation) the same
count of 10 positive roots / 9 admissible was obtained, and each of the 9 states, reconstructed at
80 digits, satisfies the full mass-action ODE right-hand side to |f| < 1e-83 and the three totals to
< 1e-69.

**How the parameters were found.** In G, the coefficients Λ_1..Λ_n and S_tot enter linearly and do
not affect admissibility (the signs of N, D, P − Q). So for fixed P, Q, E_tot, F_tot one can
prescribe n + 1 = 6 roots by solving a linear system (the idea of Flockerzi–Holstein–Conradi), and a
random search over the remaining parameters and root positions found choices with 3 extra admissible
roots. Run time of run.py: about 3 minutes on one core.
