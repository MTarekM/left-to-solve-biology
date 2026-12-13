import Mathlib

/-!
# Ross–Macdonald model with waning immunity: formalised cores of the global-stability results

This file formalises the algebraic and analytic ingredients used in the paper
"Global stability in a Ross–Macdonald malaria model with waning immunity".
NOT formalised here (absent from Mathlib or out of scope):
* LaSalle's invariance principle and the Li–Muldowney theorem themselves;
* the formula for the second additive compound matrix (we use its entries as definitions);
* the interval-arithmetic computer certificates (Theorems 2', 5 per-point, 7).
-/

open Real

namespace RM

/-! ## 1. Three-term AM–GM (gives G̃ ≥ 1/u + 3u^{1/3} - 4) -/

theorem amgm3 {x y z : ℝ} (hx : 0 < x) (hy : 0 < y) (hz : 0 < z) :
    3 * (x * y * z) ^ ((1:ℝ)/3) ≤ x + y + z := by
  have h := Real.geom_mean_le_arith_mean3_weighted (w₁ := 1/3) (w₂ := 1/3) (w₃ := 1/3)
    (p₁ := x) (p₂ := y) (p₃ := z) (by norm_num) (by norm_num) (by norm_num)
    hx.le hy.le hz.le (by norm_num)
  rw [Real.mul_rpow (by positivity) hz.le, Real.mul_rpow hx.le hy.le]
  linarith

/-- The AM–GM bound for the Lyapunov term G̃: if the last three terms multiply to `u`,
then `1/u + a + b + c - 4 ≥ 1/u + 3 u^{1/3} - 4`. -/
theorem Gtilde_bound {u a b c : ℝ} (ha : 0 < a) (hb : 0 < b) (hc : 0 < c)
    (hprod : a * b * c = u) :
    1 / u + 3 * u ^ ((1:ℝ)/3) - 4 ≤ 1 / u + a + b + c - 4 := by
  have := amgm3 ha hb hc
  rw [hprod] at this
  linarith

/-! ## 2. Lemma A (Theorem 2): in t = u^{1/3}, (t²+t+1)² ≤ 4t³(3t²+2t+1) for t ≥ 1 -/

theorem lemmaA {t : ℝ} (ht : 1 ≤ t) :
    (t ^ 2 + t + 1) ^ 2 ≤ 4 * t ^ 3 * (3 * t ^ 2 + 2 * t + 1) := by
  have h0 : 0 ≤ t - 1 := by linarith
  have h1 : t ^ 2 + t + 1 ≤ 3 * t ^ 2 := by nlinarith
  have h2 : 0 ≤ t ^ 2 + t + 1 := by positivity
  have h3 : (t ^ 2 + t + 1) ^ 2 ≤ 9 * t ^ 4 := by nlinarith
  have h4 : 9 * t ^ 4 ≤ 4 * t ^ 3 * (3 * t ^ 2 + 2 * t + 1) := by
    have : 0 ≤ t ^ 3 := by positivity
    nlinarith [mul_nonneg this h0, mul_nonneg (mul_nonneg this h0) h0]
  linarith

/-! ## 3. ωρ = r₁/(μ+r₁) · r₂/(μ+r₂) < 1 -/

theorem omega_rho_lt_one {mu r1 r2 : ℝ} (hmu : 0 < mu) (h1 : 0 < r1) (h2 : 0 < r2) :
    r1 / (mu + r1) * (r2 / (mu + r2)) < 1 := by
  rw [div_mul_div_comm, div_lt_one (by positivity)]
  nlinarith [mul_pos hmu h1, mul_pos hmu h2, mul_pos hmu hmu]

/-! ## 4. The shifted Volterra term has bounded derivative on r ≥ 0 -/

/-- derivative factor of W_η(r) = r - 1 - (1+η) log((r+η)/(1+η)) -/
noncomputable def dWeta (η r : ℝ) : ℝ := 1 - (1 + η) / (r + η)

theorem dWeta_bounded {η r : ℝ} (hη : 0 < η) (hr : 0 ≤ r) :
    |dWeta η r| ≤ 1 + 1 / η := by
  unfold dWeta
  have hpos : 0 < r + η := by linarith
  rw [abs_le]
  constructor
  · -- 1 - (1+η)/(r+η) ≥ 1 - (1+η)/η = -1/η
    have : (1 + η) / (r + η) ≤ (1 + η) / η :=
      div_le_div_of_nonneg_left (by linarith) hη (by linarith)
    have e : (1 + η) / η = 1 + 1 / η := by field_simp; ring
    have : (0:ℝ) < 1 / η := by positivity
    linarith
  · have : 0 ≤ (1 + η) / (r + η) := by positivity
    have : (0:ℝ) < 1 / η := by positivity
    linarith

/-! ## 5. Theorem 4 (δ = 0): the Li–Muldowney row sums, exactly, and their negativity

Limiting system in (I, R, I_v): S = N - I - R, S_v = N_v - I_v,
I' = βᵥ I_v S - m₁ I,  I_v' = βₕ S_v I - μᵥ I_v.
Weight P = diag(1/I, k/I_v, 1/I_v); sup-norm Lozinskii measure.
Second-compound entries (from J): J2₁₁ = -βᵥI_v - m₁ - m₂, J2₁₃ = -βᵥS,
J2₂₂ = -βᵥI_v - m₁ - βₕI - μᵥ, J2₂₃ = -βᵥI_v,
J2₃₁ = -βₕS_v, J2₃₂ = r₁, J2₃₃ = -m₂ - βₕI - μᵥ  (J2₁₂ = J2₂₁ = 0). -/

section Thm4
variable (bv bh mv m1 m2 r1 k N Nv I R Iv : ℝ)

/-- row sums b_ii + Σ_{j≠i} |b_ij| of B = P_f P⁻¹ + P J2 P⁻¹ -/
noncomputable def row1 : ℝ :=
  (-bv * Iv - m1 - m2) - (bv * Iv * (N - I - R) - m1 * I) / I
    + |(Iv / I) * (-(bv * (N - I - R)))|
noncomputable def row2 : ℝ :=
  (-bv * Iv - m1 - bh * I - mv) - (bh * (Nv - Iv) * I - mv * Iv) / Iv + |k * (-(bv * Iv))|
noncomputable def row3 : ℝ :=
  (-m2 - bh * I - mv) - (bh * (Nv - Iv) * I - mv * Iv) / Iv
    + |(I / Iv) * (-(bh * (Nv - Iv)))| + |(1 / k) * r1|

variable {bv bh mv m1 m2 r1 k N Nv I R Iv}

theorem row1_eq (hbv : 0 < bv) (hI : 0 < I) (hIv : 0 < Iv) (hS : 0 < N - I - R) :
    row1 bv m1 m2 N I R Iv = -bv * Iv - m2 := by
  unfold row1
  rw [abs_of_neg (by
      have : 0 < Iv / I * (bv * (N - I - R)) := by positivity
      linarith [show Iv / I * -(bv * (N - I - R)) = -(Iv / I * (bv * (N - I - R))) by ring])]
  field_simp
  ring

theorem row2_eq (hbv : 0 < bv) (hk : 0 < k) (hIv : 0 < Iv) :
    row2 bv bh mv m1 k Nv I Iv = bv * Iv * (k - 1) - m1 - bh * I - bh * (Nv - Iv) * I / Iv := by
  unfold row2
  rw [abs_of_neg (by nlinarith [mul_pos hk (mul_pos hbv hIv)])]
  field_simp
  ring

theorem row3_eq (hbh : 0 < bh) (hk : 0 < k) (hr1 : 0 < r1) (hI : 0 < I) (hIv : 0 < Iv)
    (hSv : 0 < Nv - Iv) :
    row3 bh mv m2 r1 k Nv I Iv = -m2 - bh * I + r1 / k := by
  unfold row3
  rw [abs_of_neg (by
      have : 0 < I / Iv * (bh * (Nv - Iv)) := by positivity
      linarith [show I / Iv * -(bh * (Nv - Iv)) = -(I / Iv * (bh * (Nv - Iv))) by ring]),
    abs_of_pos (by positivity)]
  field_simp
  ring

/-- Theorem 4, analytic core: under r₁/m₂ < k < 1 + m₁/(βᵥN_v) all three row sums are
bounded by an explicit negative constant on the whole interior. -/
theorem thm4_rows_negative (hbv : 0 < bv) (hbh : 0 < bh) (hm1 : 0 < m1) (hm2 : 0 < m2)
    (hr1 : 0 < r1) (hk : 0 < k) (hNv : 0 < Nv) (hI : 0 < I) (hIv : 0 < Iv)
    (hS : 0 < N - I - R) (hSv : 0 < Nv - Iv)
    (hklo : r1 / m2 < k) (hkhi : k < 1 + m1 / (bv * Nv)) :
    row1 bv m1 m2 N I R Iv ≤ -m2 ∧
    row2 bv bh mv m1 k Nv I Iv ≤ max 0 (bv * Nv * (k - 1)) - m1 ∧
    max 0 (bv * Nv * (k - 1)) - m1 < 0 ∧
    row3 bh mv m2 r1 k Nv I Iv ≤ -m2 + r1 / k ∧
    -m2 + r1 / k < 0 := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [row1_eq hbv hI hIv hS]; nlinarith [mul_pos hbv hIv]
  · rw [row2_eq hbv hk hIv]
    have h1 : 0 ≤ bh * I := by positivity
    have h2 : 0 ≤ bh * (Nv - Iv) * I / Iv := by positivity
    have h3 : bv * Iv * (k - 1) ≤ max 0 (bv * Nv * (k - 1)) := by
      rcases le_or_gt k 1 with hk1 | hk1
      · have : bv * Iv * (k - 1) ≤ 0 := by
          have : 0 ≤ bv * Iv := by positivity
          nlinarith
        exact le_trans this (le_max_left _ _)
      · have : bv * Iv * (k - 1) ≤ bv * Nv * (k - 1) := by
          have hk1' : 0 < k - 1 := by linarith
          have hIN : Iv ≤ Nv := by linarith
          have : bv * Iv ≤ bv * Nv := by nlinarith
          nlinarith [mul_le_mul_of_nonneg_right this hk1'.le]
        exact le_trans this (le_max_right _ _)
    linarith
  · have hb : 0 < bv * Nv := by positivity
    have : bv * Nv * (k - 1) < m1 := by
      have := (lt_div_iff₀ hb).mp (by linarith : k - 1 < m1 / (bv * Nv))
      linarith
    rcases le_total 0 (bv * Nv * (k - 1)) with h | h
    · rw [max_eq_right h]; linarith
    · rw [max_eq_left h]; linarith
  · rw [row3_eq hbh hk hr1 hI hIv hSv]; nlinarith [mul_pos hbh hI]
  · have : r1 < k * m2 := by
      have := (div_lt_iff₀ hm2).mp hklo; linarith
    have : r1 / k < m2 := by rw [div_lt_iff₀ hk]; linarith
    linarith

end Thm4

/-! ## 6. Theorem 5: the exact identity for -V'

Equilibrium-parametrised: parameters βᵥ, μᵥ, R*, Λ_h, Λ_v are defined from the equilibrium,
so that (S*, I*, R*, S_v*, I_v*) is an equilibrium; the vector total is at its limit
S_v = S_v* + I_v* - I_v. -/

section Thm5
variable (S I R Iv Ss Is Svs Ivs bh mu r1 r2 de A B C : ℝ)

noncomputable def bv' : ℝ := (mu + de + r1) * Is / (Ivs * Ss)
noncomputable def mv' : ℝ := bh * Svs * Is / Ivs
noncomputable def Rs' : ℝ := r1 * Is / (mu + r2)

noncomputable def Vdot : ℝ :=
  let bv := bv' Ss Is Ivs mu r1 de
  let mv := mv' Is Svs Ivs bh
  let Rs := Rs' Is mu r1 r2
  let Lh := bv * Ivs * Ss + mu * Ss - r2 * Rs
  let Lv := bh * Svs * Is + mv * Svs
  let Sv := Svs + Ivs - Iv
  let fS := Lh - bv * Iv * S - mu * S + r2 * R
  let fI := bv * Iv * S - (mu + de + r1) * I
  let fR := r1 * I - (mu + r2) * R
  let fIv := bh * Sv * I - mv * Iv
  let fSv := Lv - bh * Sv * I - mv * Sv
  let k := bv * Ivs * Ss / (bh * Svs * Is)
  let N := S + I + R
  let Ns := Ss + Is + Rs
  let fN := fS + fI + fR
  (1 - Ss / S) * fS + (1 - Is / I) * fI + k * ((1 - Svs / Sv) * fSv + (1 - Ivs / Iv) * fIv)
    + A * (N - Ns) * fN + B * (R - Rs) * fR + C * ((R - Rs) * fN + (N - Ns) * fR)

noncomputable def rhs : ℝ :=
  let bv := bv' Ss Is Ivs mu r1 de
  let Rs := Rs' Is mu r1 r2
  let Sv := Svs + Ivs - Iv
  let aG := bv * Ivs * Ss
  let Gt := Ss / S + S * Iv * Is / (Ss * Ivs * I) + Svs / Sv + Sv * I * Ivs / (Svs * Is * Iv) - 4
  let X := S - Ss
  let Y := R - Rs
  let Z := I - Is
  let W := X + Y + Z
  let m2 := mu + r2
  let Q := B * m2 * Y ^ 2 - B * r1 * Y * Z + A * mu * W ^ 2 + A * de * W * Z
    + C * (mu + m2) * Y * W + C * de * Y * Z - C * r1 * W * Z
  aG * Gt + aG * (Iv - Ivs) ^ 2 / (Ivs * Sv) + mu * X ^ 2 / S - r2 * X * Y / S + Q

variable {S I R Iv Ss Is Svs Ivs bh mu r1 r2 de A B C}

/-- Theorem 5 identity: -V' equals the AM–GM part, a nonnegative square term,
the μ/r₂ cross terms and the quadratic form Q. -/
theorem thm5_identity (hS : 0 < S) (hI : 0 < I) (hIv : 0 < Iv) (hSs : 0 < Ss) (hIs : 0 < Is)
    (hSvs : 0 < Svs) (hIvs : 0 < Ivs) (hbh : 0 < bh) (hmu : 0 < mu) (hr1 : 0 < r1) (hr2 : 0 < r2)
    (hde : 0 ≤ de) (hSv : 0 < Svs + Ivs - Iv) :
    -Vdot S I R Iv Ss Is Svs Ivs bh mu r1 r2 de A B C
      = rhs S I R Iv Ss Is Svs Ivs mu r1 r2 de A B C := by
  have h1 : (mu + r2) ≠ 0 := by positivity
  have h2 : (mu + de + r1) ≠ 0 := by positivity
  have hSv' : (Svs + Ivs - Iv) ≠ 0 := hSv.ne'
  simp only [Vdot, rhs, bv', mv', Rs']
  field_simp
  ring

end Thm5

end RM
