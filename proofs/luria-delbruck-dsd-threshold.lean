import Mathlib
import Statements.«luria-delbruck-dsd-threshold»

/-!
Proof of the Left to Solve biology problem `luria-delbruck-dsd-threshold`
(critical values γᵢ for the discretised Lea–Coulson / Luria–Delbrück mutant-number law; Pakes, Axioms 11 (2022) 584).

Outline (see notes for the pen-and-paper version):
1. Exponential bounds 1 − w/2 < w/(eʷ − 1) < 1 for w > 0.
2. Lemma 2: γ ↦ log ψ_γ(x+1) − log ψ_γ(x) is strictly decreasing on (0, ∞).
3. Lemma 3: it is positive for small γ (explicit bound, no limits) and negative at γ = 1, so each γᵢ exists, is unique, lies in (0,1).
4. Lemma 1: x ↦ ψ_γ(x) rises then falls (strict convexity of h(t) = (1−γ)t^{1+γ} − t + γ), so γᵢ₊₁ < γᵢ.
5. γᵢ → 0 because ψ_γ(n) ≤ γ n^(−γ) → 0, and assembly.
-/

namespace LDThreshold

open Real Set Filter

/-- Step 1. g(x) = eˣ(x − 1) + 1 is positive for x > 0. -/
theorem g_pos {x : ℝ} (hx : 0 < x) : 0 < exp x * (x - 1) + 1 := by
  -- g is strictly increasing on [0, ∞) because its derivative y·eʸ is positive inside.
  have hmono : StrictMonoOn (fun x => exp x * (x - 1) + 1) (Ici 0) := by
    apply strictMonoOn_of_deriv_pos (convex_Ici 0)
    · -- g is continuous
      fun_prop
    · intro y hy
      rw [interior_Ici] at hy            -- the interior of [0, ∞) is (0, ∞)
      have hy' : (0 : ℝ) < y := hy
      -- derivative by product rule: eʸ(y − 1) + eʸ·1
      have hd : HasDerivAt (fun x => exp x * (x - 1) + 1)
          (exp y * (y - 1) + exp y * 1) y :=
        ((hasDerivAt_exp y).mul ((hasDerivAt_id' y).sub_const 1)).add_const 1
      rw [hd.deriv]
      have := exp_pos y
      nlinarith                          -- eʸ(y − 1) + eʸ = y·eʸ > 0
  -- compare g(0) = 0 with g(x)
  have h := hmono (mem_Ici.mpr le_rfl) (mem_Ici.mpr hx.le) hx
  simpa using h

/-- Step 2. f(w) = eʷ(w − 2) + w + 2 is positive for w > 0. -/
theorem f_pos {w : ℝ} (hw : 0 < w) : 0 < exp w * (w - 2) + w + 2 := by
  have hmono : StrictMonoOn (fun w => exp w * (w - 2) + w + 2) (Ici 0) := by
    apply strictMonoOn_of_deriv_pos (convex_Ici 0)
    · fun_prop
    · intro y hy
      rw [interior_Ici] at hy
      have hy' : (0 : ℝ) < y := hy
      have hd : HasDerivAt (fun w => exp w * (w - 2) + w + 2)
          (exp y * (y - 2) + exp y * 1 + 1) y :=
        ((((hasDerivAt_exp y).mul ((hasDerivAt_id' y).sub_const 2)).add
          (hasDerivAt_id' y)).add_const 2)
      rw [hd.deriv]
      have := g_pos hy'                  -- f'(y) = g(y) > 0
      nlinarith
  have h := hmono (mem_Ici.mpr le_rfl) (mem_Ici.mpr hw.le) hw
  simpa using h

/-- Step 3. The bound B(w) = w/(eʷ − 1) > 1 − w/2 used in Lemma 2. -/
theorem B_lower {w : ℝ} (hw : 0 < w) : 1 - w / 2 < w / (exp w - 1) := by
  have hden : 0 < exp w - 1 := by
    linarith [add_one_lt_exp hw.ne']     -- eʷ > w + 1 > 1
  rw [lt_div_iff₀ hden]                  -- clear the denominator
  nlinarith [f_pos hw]

/-- The companion upper bound B(w) < 1, i.e. w < eʷ − 1. -/
theorem B_upper {w : ℝ} (hw : 0 < w) : w / (exp w - 1) < 1 := by
  have hden : 0 < exp w - 1 := by
    linarith [add_one_lt_exp hw.ne']
  rw [div_lt_one hden]
  linarith [add_one_lt_exp hw.ne']


/-!
# Lesson 2: Lemma 2 (the log-ratio is strictly decreasing in γ)

Pen-and-paper route:
  log ψ_γ(x+1) − log ψ_γ(x) = F(γ) = c₀ − γc₁ + log(e^{γc₁} − 1) − log(e^{γc₀} − 1),
  with c₀ = log((x+1)/x), c₁ = log((x+2)/(x+1)).
  F'(γ) = c₁/(e^{γc₁} − 1) − c₀e^{γc₀}/(e^{γc₀} − 1) < 1/γ − (1/γ + c₀/2) = −c₀/2 < 0,
  using B_upper for the first term and f_pos for the second.
Note: this works for ANY c₀, c₁ > 0; no comparison between c₀ and c₁ is needed.
-/

/-- Abstract form of the log-ratio: for constants c₀, c₁ > 0,
F(γ) = c₀ − γ c₁ + log(e^{γ c₁} − 1) − log(e^{γ c₀} − 1). -/
noncomputable def F (c₀ c₁ γ : ℝ) : ℝ :=
  c₀ - γ * c₁ + log (exp (γ * c₁) - 1) - log (exp (γ * c₀) - 1)

theorem hasDerivAt_log_exp_sub_one {c γ : ℝ} (hc : 0 < c) (hγ : 0 < γ) :
    HasDerivAt (fun γ => log (exp (γ * c) - 1))
      (exp (γ * c) * c / (exp (γ * c) - 1)) γ := by
  have hpos : 0 < exp (γ * c) - 1 := by
    have h0 := mul_pos hγ hc
    have := add_one_lt_exp h0.ne'
    linarith
  have h1 : HasDerivAt (fun γ => exp (γ * c) - 1) (exp (γ * c) * c) γ := by
    have := ((hasDerivAt_id' γ).mul_const c).exp
    simpa using this.sub_const 1
  exact h1.log hpos.ne'

/-- The derivative of F is below −c₀/2. -/
theorem F_deriv_lt {c₀ c₁ γ : ℝ} (h0 : 0 < c₀) (h1 : 0 < c₁) (hγ : 0 < γ) :
    -c₁ + exp (γ * c₁) * c₁ / (exp (γ * c₁) - 1)
      - exp (γ * c₀) * c₀ / (exp (γ * c₀) - 1) < -c₀ / 2 := by
  have w1 := mul_pos hγ h1
  have w0 := mul_pos hγ h0
  have e1 := add_one_lt_exp w1.ne'
  have e0 := add_one_lt_exp w0.ne'
  have d1 : 0 < exp (γ * c₁) - 1 := by linarith
  have d0 : 0 < exp (γ * c₀) - 1 := by linarith
  -- piece 1: c₁·E₁/(E₁−1) − c₁ < 1/γ
  have p1 : exp (γ * c₁) * c₁ / (exp (γ * c₁) - 1) < c₁ + 1 / γ := by
    rw [div_lt_iff₀ d1]
    have : c₁ * (exp (γ * c₁) - 1) * γ > c₁ * (γ * c₁) * γ := by
      have := mul_lt_mul_of_pos_left (by linarith : γ * c₁ < exp (γ * c₁) - 1) (mul_pos h1 hγ)
      nlinarith
    field_simp
    nlinarith
  -- piece 2: c₀·E₀/(E₀−1) > 1/γ + c₀/2, from f(w) = e^w(w−2)+w+2 > 0
  have fpos : 0 < exp (γ * c₀) * (γ * c₀ - 2) + γ * c₀ + 2 := by
    exact f_pos (mul_pos hγ h0)
  have p2 : 1 / γ + c₀ / 2 < exp (γ * c₀) * c₀ / (exp (γ * c₀) - 1) := by
    rw [lt_div_iff₀ d0]
    field_simp
    nlinarith
  linarith

theorem hasDerivAt_F {c₀ c₁ γ : ℝ} (h0 : 0 < c₀) (h1 : 0 < c₁) (hγ : 0 < γ) :
    HasDerivAt (F c₀ c₁)
      (-c₁ + exp (γ * c₁) * c₁ / (exp (γ * c₁) - 1)
        - exp (γ * c₀) * c₀ / (exp (γ * c₀) - 1)) γ := by
  have a := (((hasDerivAt_id' γ).mul_const c₁).const_sub c₀).add
    (hasDerivAt_log_exp_sub_one h1 hγ)
  have b := a.sub (hasDerivAt_log_exp_sub_one h0 hγ)
  exact b.congr_deriv (by ring)

/-- **Lemma 2 (abstract).** For any c₀, c₁ > 0, F is strictly decreasing on (0, ∞). -/
theorem F_strictAntiOn {c₀ c₁ : ℝ} (h0 : 0 < c₀) (h1 : 0 < c₁) :
    StrictAntiOn (F c₀ c₁) (Ioi 0) := by
  apply strictAntiOn_of_deriv_neg (convex_Ioi 0)
  · intro γ hγ
    exact (hasDerivAt_F h0 h1 hγ).continuousAt.continuousWithinAt
  · intro γ hγ
    rw [interior_Ioi] at hγ
    rw [(hasDerivAt_F h0 h1 hγ).deriv]
    have := F_deriv_lt h0 h1 hγ
    linarith

/-! ## Connecting F to ψ -/

/-- ψ_γ(x) = x (x^(−γ) − (x+1)^(−γ)). -/
noncomputable def psi (γ x : ℝ) : ℝ := x * (x ^ (-γ) - (x + 1) ^ (-γ))

theorem psi_eq {γ x : ℝ} (hx : 0 < x) :
    psi γ x = x * exp (-γ * log (x + 1)) * (exp (γ * (log (x + 1) - log x)) - 1) := by
  have hx1 : 0 < x + 1 := by linarith
  unfold psi
  rw [rpow_def_of_pos hx, rpow_def_of_pos hx1]
  have h : exp (log x * -γ) = exp (-γ * log (x + 1)) * exp (γ * (log (x + 1) - log x)) := by
    rw [← exp_add]; ring_nf
  have h' : exp (log (x + 1) * -γ) = exp (-γ * log (x + 1)) := by ring_nf
  rw [h, h']
  ring

theorem log_lt_log_succ {x : ℝ} (hx : 0 < x) : 0 < log (x + 1) - log x := by
  have := log_lt_log hx (by linarith : x < x + 1)
  linarith

theorem psi_pos {γ x : ℝ} (hγ : 0 < γ) (hx : 0 < x) : 0 < psi γ x := by
  rw [psi_eq hx]
  have h := mul_pos hγ (log_lt_log_succ hx)
  have := add_one_lt_exp h.ne'
  have : 0 < exp (γ * (log (x + 1) - log x)) - 1 := by linarith
  positivity

theorem log_psi {γ x : ℝ} (hγ : 0 < γ) (hx : 0 < x) :
    log (psi γ x) = log x + -γ * log (x + 1) + log (exp (γ * (log (x + 1) - log x)) - 1) := by
  have h := mul_pos hγ (log_lt_log_succ hx)
  have := add_one_lt_exp h.ne'
  have hE : 0 < exp (γ * (log (x + 1) - log x)) - 1 := by linarith
  rw [psi_eq hx, log_mul (by positivity) hE.ne', log_mul hx.ne' (exp_pos _).ne', log_exp]

/-- The log-ratio of consecutive ψ values is exactly F with c₀ = log((x+1)/x), c₁ = log((x+2)/(x+1)). -/
theorem logratio_eq_F {γ x : ℝ} (hγ : 0 < γ) (hx : 0 < x) :
    log (psi γ (x + 1)) - log (psi γ x)
      = F (log (x + 1) - log x) (log (x + 1 + 1) - log (x + 1)) γ := by
  rw [log_psi hγ (by linarith), log_psi hγ hx]
  unfold F
  ring_nf

/-- **Lemma 2.** For every x > 0, γ ↦ log ψ_γ(x+1) − log ψ_γ(x) is strictly decreasing on (0, ∞). -/
theorem logratio_strictAntiOn {x : ℝ} (hx : 0 < x) :
    StrictAntiOn (fun γ => log (psi γ (x + 1)) - log (psi γ x)) (Ioi 0) := by
  have hF := F_strictAntiOn (log_lt_log_succ hx) (log_lt_log_succ (by linarith : (0:ℝ) < x + 1))
  intro a ha b hb hab
  simp only
  rw [logratio_eq_F ha hx, logratio_eq_F hb hx]
  exact hF ha hb hab


/-- φ(t) = t·log(1 + 1/t) is strictly increasing on (0, ∞). -/
theorem phi_strictMonoOn :
    StrictMonoOn (fun t : ℝ => t * (log (t + 1) - log t)) (Ioi 0) := by
  apply strictMonoOn_of_deriv_pos (convex_Ioi 0)
  · intro t ht
    have ht' : (0:ℝ) < t := ht
    have : ContinuousAt (fun t : ℝ => t * (log (t + 1) - log t)) t := by
      apply ContinuousAt.mul continuousAt_id
      apply ContinuousAt.sub
      · exact (continuousAt_log (by linarith)).comp (continuousAt_id.add continuousAt_const)
      · exact continuousAt_log ht'.ne'
    exact this.continuousWithinAt
  · intro t ht
    rw [interior_Ioi] at ht
    have ht' : (0:ℝ) < t := ht
    have h1 : HasDerivAt (fun t : ℝ => log (t + 1)) (1 / (t + 1)) t := by
      have := ((hasDerivAt_id' t).add_const 1).log (by linarith)
      simpa using this
    have h2 : HasDerivAt (fun t : ℝ => log t) (1 / t) t := by
      have := (hasDerivAt_id' t).log ht'.ne'
      simpa using this
    have hd : HasDerivAt (fun t : ℝ => t * (log (t + 1) - log t))
        (1 * (log (t + 1) - log t) + t * (1 / (t + 1) - 1 / t)) t :=
      (hasDerivAt_id' t).mul (h1.sub h2)
    rw [hd.deriv]
    -- log(t+1) − log t > 1/(t+1), from log y < y − 1 at y = t/(t+1)
    have hy : 0 < t / (t + 1) := by positivity
    have hy1 : t / (t + 1) ≠ 1 := by
      intro h; rw [div_eq_one_iff_eq (by linarith)] at h; linarith
    have key := log_lt_sub_one_of_pos hy hy1
    rw [log_div ht'.ne' (by linarith)] at key
    have e : t / (t + 1) - 1 = -(1 / (t + 1)) := by field_simp; ring
    rw [e] at key
    have e2 : t * (1 / (t + 1) - 1 / t) = -(1 / (t + 1)) := by field_simp; ring
    nlinarith [e2]

/-! # Lesson 3: the threshold exists and is unique (Lemma 3 + IVT)

No limits needed: from w ≤ eʷ − 1 ≤ w·eʷ we get the explicit bound
  F(γ) ≥ c₀ + log c₁ − log c₀ − γ(c₀ + c₁),
which is positive for small γ, while F(1) < 0 because ψ₁(x) = 1/(x+1).
-/

theorem exp_sub_one_le_mul_exp (w : ℝ) : exp w - 1 ≤ w * exp w := by
  have h1 := add_one_le_exp (-w)
  have h2 : exp (-w) * exp w = 1 := by rw [← exp_add]; simp
  have h3 := exp_pos w
  nlinarith

theorem F_lower {c₀ c₁ γ : ℝ} (h0 : 0 < c₀) (h1 : 0 < c₁) (hγ : 0 < γ) :
    c₀ + log c₁ - log c₀ - γ * (c₀ + c₁) ≤ F c₀ c₁ γ := by
  have w1 := mul_pos hγ h1
  have w0 := mul_pos hγ h0
  have A : log (γ * c₁) ≤ log (exp (γ * c₁) - 1) :=
    log_le_log w1 (by linarith [add_one_le_exp (γ * c₁)])
  have B : log (exp (γ * c₀) - 1) ≤ log (γ * c₀ * exp (γ * c₀)) := by
    have := add_one_lt_exp w0.ne'
    exact log_le_log (by linarith) (exp_sub_one_le_mul_exp _)
  rw [log_mul hγ.ne' h1.ne'] at A
  rw [log_mul w0.ne' (exp_pos _).ne', log_exp, log_mul hγ.ne' h0.ne'] at B
  unfold F
  nlinarith

theorem psi_one {x : ℝ} (hx : 0 < x) : psi 1 x = 1 / (x + 1) := by
  unfold psi
  rw [rpow_neg_one, rpow_neg_one]
  field_simp
  ring

/-- The log-ratio R_x(γ) = log ψ_γ(x+1) − log ψ_γ(x). -/
noncomputable def R (x γ : ℝ) : ℝ := log (psi γ (x + 1)) - log (psi γ x)

theorem R_one_neg {x : ℝ} (hx : 0 < x) : R x 1 < 0 := by
  unfold R
  rw [psi_one (by linarith), psi_one hx]
  have := log_lt_log (by positivity : (0:ℝ) < 1 / (x + 1 + 1))
    (by rw [div_lt_div_iff₀ (by linarith) (by linarith)]; linarith : 1 / (x + 1 + 1) < 1 / (x + 1))
  linarith

/-- δ = c₀ + log c₁ − log c₀ > 0, i.e. (x+1)·log(1+1/(x+1)) > x·log(1+1/x). -/
theorem delta_pos {x : ℝ} (hx : 0 < x) :
    0 < (log (x + 1) - log x) + log (log (x + 1 + 1) - log (x + 1))
          - log (log (x + 1) - log x) := by
  set c₀ := log (x + 1) - log x with hc₀
  set c₁ := log (x + 1 + 1) - log (x + 1) with hc₁
  have h0 : 0 < c₀ := log_lt_log_succ hx
  have h1 : 0 < c₁ := log_lt_log_succ (by linarith)
  have hφ := phi_strictMonoOn (show x ∈ Ioi 0 from hx) (show x + 1 ∈ Ioi 0 from by
    simp only [mem_Ioi]; linarith) (by linarith : x < x + 1)
  simp only at hφ
  -- x/(x+1) < c₁/c₀
  have hr : x / (x + 1) < c₁ / c₀ := by
    rw [div_lt_div_iff₀ (by linarith) h0]
    nlinarith
  have := log_lt_log (by positivity) hr
  rw [log_div hx.ne' (by linarith), log_div h1.ne' h0.ne'] at this
  linarith

theorem R_eq_F {x γ : ℝ} (hx : 0 < x) (hγ : 0 < γ) :
    R x γ = F (log (x + 1) - log x) (log (x + 1 + 1) - log (x + 1)) γ :=
  logratio_eq_F hγ hx

/-- **Threshold theorem.** For each x > 0 there is a unique g ∈ (0,1) with R_x(g) = 0,
and R_x(γ) > 0 exactly for γ < g, R_x(γ) < 0 exactly for γ > g. -/
theorem threshold {x : ℝ} (hx : 0 < x) :
    ∃ g, 0 < g ∧ g < 1 ∧ R x g = 0 ∧
      ∀ γ, 0 < γ → ((0 < R x γ ↔ γ < g) ∧ (R x γ < 0 ↔ g < γ)) := by
  set c₀ := log (x + 1) - log x with hc₀
  set c₁ := log (x + 1 + 1) - log (x + 1) with hc₁
  have h0 : 0 < c₀ := log_lt_log_succ hx
  have h1 : 0 < c₁ := log_lt_log_succ (by linarith)
  have hδ := delta_pos hx
  set δ := c₀ + log c₁ - log c₀ with hδdef
  have hs : 0 < c₀ + c₁ := by linarith
  set a := min (1 / 2) (δ / (2 * (c₀ + c₁))) with ha
  have ha0 : 0 < a := lt_min (by norm_num) (by positivity)
  have ha1 : a < 1 := lt_of_le_of_lt (min_le_left _ _) (by norm_num)
  have Fa : 0 < F c₀ c₁ a := by
    have hlow := F_lower h0 h1 ha0
    have : a * (c₀ + c₁) ≤ δ / 2 := by
      have := min_le_right (1 / 2 : ℝ) (δ / (2 * (c₀ + c₁)))
      rw [← ha] at this
      calc a * (c₀ + c₁) ≤ δ / (2 * (c₀ + c₁)) * (c₀ + c₁) :=
            mul_le_mul_of_nonneg_right this hs.le
        _ = δ / 2 := by field_simp
    linarith
  have F1 : F c₀ c₁ 1 < 0 := by
    have := R_one_neg hx; rwa [R_eq_F hx one_pos] at this
  have hcont : ContinuousOn (F c₀ c₁) (Icc a 1) := by
    intro γ hγ
    exact (hasDerivAt_F h0 h1 (lt_of_lt_of_le ha0 hγ.1)).continuousAt.continuousWithinAt
  obtain ⟨g, hg, hFg⟩ := intermediate_value_Icc' ha1.le hcont
    (show (0:ℝ) ∈ Icc (F c₀ c₁ 1) (F c₀ c₁ a) from ⟨F1.le, Fa.le⟩)
  have hg0 : 0 < g := lt_of_lt_of_le ha0 hg.1
  have hg1 : g < 1 := by
    rcases lt_or_eq_of_le hg.2 with h | h
    · exact h
    · rw [h] at hFg; linarith
  have hanti := F_strictAntiOn h0 h1
  refine ⟨g, hg0, hg1, by rw [R_eq_F hx hg0]; exact hFg, fun γ hγ => ?_⟩
  rw [R_eq_F hx hγ]
  constructor
  · constructor
    · intro hpos
      by_contra hle; rw [not_lt] at hle
      rcases lt_or_eq_of_le hle with h | h
      · have := hanti (show g ∈ Ioi 0 from hg0) (show γ ∈ Ioi 0 from hγ) h; linarith
      · rw [← h] at hpos; linarith
    · intro hlt
      have := hanti (show γ ∈ Ioi 0 from hγ) (show g ∈ Ioi 0 from hg0) hlt; linarith
  · constructor
    · intro hneg
      by_contra hle; rw [not_lt] at hle
      rcases lt_or_eq_of_le hle with h | h
      · have := hanti (show γ ∈ Ioi 0 from hγ) (show g ∈ Ioi 0 from hg0) h; linarith
      · rw [h] at hneg; linarith
    · intro hlt
      have := hanti (show g ∈ Ioi 0 from hg0) (show γ ∈ Ioi 0 from hγ) hlt; linarith


/-! # Lesson 4: the shape of ψ_γ in x (Lemma 1)

Work with ℓ(x) = log ψ_γ(x) = log x − γ log(x+1) + log(E − 1),  E = e^{γ(log(x+1) − log x)} = (1+1/x)^γ.
  ℓ'(x) · x(x+1)(E − 1) = H(x) := (1−γ)(x+1)E − (x+1) + γx = x · h(1 + 1/x),
  h(t) = (1−γ) t^{1+γ} − t + γ,  strictly convex for 0 < γ < 1,  h(1) = 0.
Convexity: h(t₀) ≤ 0 and 1 < s < t₀ ⇒ h(s) < 0. Since t = 1 + 1/x decreases in x,
once ℓ' ≤ 0 at some point it is < 0 at every larger x.
-/

/-- E(x) = exp(γ (log(x+1) − log x)). -/
noncomputable def Ex (γ x : ℝ) : ℝ := exp (γ * (log (x + 1) - log x))

theorem Ex_gt_one {γ x : ℝ} (hγ : 0 < γ) (hx : 0 < x) : 1 < Ex γ x := by
  unfold Ex
  have := add_one_lt_exp (mul_pos hγ (log_lt_log_succ hx)).ne'
  have := mul_pos hγ (log_lt_log_succ hx)
  linarith

/-- Derivative of ℓ(x) = log ψ_γ(x). -/
theorem hasDerivAt_logpsi {γ x : ℝ} (hγ : 0 < γ) (hx : 0 < x) :
    HasDerivAt (fun x => log (psi γ x))
      (1 / x + -γ * (1 / (x + 1)) + Ex γ x * (γ * (1 / (x + 1) - 1 / x)) / (Ex γ x - 1)) x := by
  have hx1 : (0:ℝ) < x + 1 := by linarith
  have hE := Ex_gt_one hγ hx
  have dlx : HasDerivAt (fun x : ℝ => log x) (1 / x) x := by
    simpa using (hasDerivAt_id' x).log hx.ne'
  have dlx1 : HasDerivAt (fun x : ℝ => log (x + 1)) (1 / (x + 1)) x := by
    simpa using ((hasDerivAt_id' x).add_const 1).log hx1.ne'
  have dE : HasDerivAt (fun x => Ex γ x) (Ex γ x * (γ * (1 / (x + 1) - 1 / x))) x := by
    unfold Ex
    exact ((dlx1.sub dlx).const_mul γ).exp
  have dL : HasDerivAt
      (fun x => log x + -γ * log (x + 1) + log (Ex γ x - 1))
      (1 / x + -γ * (1 / (x + 1)) + Ex γ x * (γ * (1 / (x + 1) - 1 / x)) / (Ex γ x - 1)) x :=
    (dlx.add (dlx1.const_mul (-γ))).add ((dE.sub_const 1).log (by linarith))
  apply dL.congr_of_eventuallyEq
  filter_upwards [Ioi_mem_nhds hx] with y hy
  rw [log_psi hγ hy]
  rfl

/-- h(t) = (1−γ) t^{1+γ} − t + γ. -/
noncomputable def hfun (γ t : ℝ) : ℝ := (1 - γ) * t ^ (1 + γ) - t + γ

/-- Convexity step: h(1) = 0, h strictly convex ⇒ h(t₀) ≤ 0, 1 < s < t₀ ⇒ h(s) < 0. -/
theorem hfun_neg {γ s t₀ : ℝ} (hγ0 : 0 < γ) (hγ1 : γ < 1) (hs : 1 < s) (hst : s < t₀)
    (ht : hfun γ t₀ ≤ 0) : hfun γ s < 0 := by
  have hp : (1:ℝ) < 1 + γ := by linarith
  have hc := (strictConvexOn_rpow hp)
  set b := (s - 1) / (t₀ - 1) with hb
  set a := (t₀ - s) / (t₀ - 1) with ha
  have ht1 : 0 < t₀ - 1 := by linarith
  have ha0 : 0 < a := div_pos (by linarith) ht1
  have hb0 : 0 < b := div_pos (by linarith) ht1
  have hab : a + b = 1 := by rw [ha, hb, ← add_div]; field_simp; ring
  have hcomb : a * 1 + b * t₀ = s := by rw [ha, hb]; field_simp; ring
  have key := hc.2 (show (1:ℝ) ∈ Ici 0 from by simp) (show t₀ ∈ Ici 0 from by
      simp only [mem_Ici]; linarith) (by linarith : (1:ℝ) ≠ t₀) ha0 hb0 hab
  simp only [smul_eq_mul, one_rpow, mul_one] at key
  rw [mul_one] at hcomb
  rw [hcomb] at key
  unfold hfun at ht ⊢
  have hg : 0 < 1 - γ := by linarith
  have := mul_lt_mul_of_pos_left key hg
  nlinarith

theorem rpow_one_add_eq {γ x : ℝ} (hx : 0 < x) :
    (1 + 1 / x) ^ (1 + γ) = (1 + 1 / x) * Ex γ x := by
  have ht : (0:ℝ) < 1 + 1 / x := by positivity
  rw [rpow_add ht, rpow_one, rpow_def_of_pos ht]
  unfold Ex
  congr 1
  have : 1 + 1 / x = (x + 1) / x := by field_simp
  rw [this, log_div (by linarith) hx.ne']
  ring_nf

/-- The derivative of log ψ times x(x+1)(E−1) equals x·h(1 + 1/x). -/
theorem deriv_identity {γ x : ℝ} (hγ : 0 < γ) (hx : 0 < x) :
    (1 / x + -γ * (1 / (x + 1)) + Ex γ x * (γ * (1 / (x + 1) - 1 / x)) / (Ex γ x - 1))
      * (x * (x + 1) * (Ex γ x - 1)) = x * hfun γ (1 + 1 / x) := by
  have hE := Ex_gt_one hγ hx
  have hE1 : Ex γ x - 1 ≠ 0 := by linarith
  have hx1 : x + 1 ≠ 0 := by linarith
  unfold hfun
  rw [rpow_one_add_eq hx]
  field_simp
  ring

theorem deriv_neg_of {γ ξ y : ℝ} (hγ0 : 0 < γ) (hγ1 : γ < 1) (hξ : 0 < ξ) (hξy : ξ < y)
    (h : hfun γ (1 + 1 / ξ) ≤ 0) :
    1 / y + -γ * (1 / (y + 1)) + Ex γ y * (γ * (1 / (y + 1) - 1 / y)) / (Ex γ y - 1) < 0 := by
  have hy : 0 < y := by linarith
  have hneg : hfun γ (1 + 1 / y) < 0 := by
    apply hfun_neg hγ0 hγ1 _ _ h
    · have : 0 < 1 / y := by positivity
      linarith
    · have : 1 / y < 1 / ξ := one_div_lt_one_div_of_lt hξ hξy
      linarith
  have hid := deriv_identity hγ0 hy
  have hE := Ex_gt_one hγ0 hy
  have hpos : 0 < y * (y + 1) * (Ex γ y - 1) := by
    have : 0 < Ex γ y - 1 := by linarith
    positivity
  have : y * hfun γ (1 + 1 / y) < 0 := mul_neg_of_pos_of_neg hy hneg
  by_contra hc
  rw [not_lt] at hc
  have := mul_nonneg hc hpos.le
  linarith

/-- **Lemma 1 consequence.** For 0 < γ < 1 and x > 0: if ψ_γ(x) = ψ_γ(x+1) then ψ_γ(x+2) < ψ_γ(x+1). -/
theorem R_succ_neg {γ x : ℝ} (hγ0 : 0 < γ) (hγ1 : γ < 1) (hx : 0 < x) (h : R x γ = 0) :
    R (x + 1) γ < 0 := by
  set f := fun x => log (psi γ x) with hf
  set D := fun x => 1 / x + -γ * (1 / (x + 1)) + Ex γ x * (γ * (1 / (x + 1) - 1 / x)) / (Ex γ x - 1)
    with hD
  have hderiv : ∀ y, 0 < y → HasDerivAt f (D y) y := fun y hy => hasDerivAt_logpsi hγ0 hy
  -- Rolle on [x, x+1]
  have hfeq : f x = f (x + 1) := by
    unfold R at h; simp only [hf]; linarith
  obtain ⟨ξ, hξ, hDξ⟩ := exists_hasDerivAt_eq_zero (by linarith : x < x + 1)
    (fun y hy => (hderiv y (by linarith [hy.1])).continuousAt.continuousWithinAt) hfeq
    (fun y hy => hderiv y (by linarith [hy.1]))
  have hξ0 : 0 < ξ := by linarith [hξ.1]
  -- h(1 + 1/ξ) = 0
  have hhξ : hfun γ (1 + 1 / ξ) ≤ 0 := by
    have hid := deriv_identity hγ0 hξ0
    simp only [hD] at hDξ
    rw [hDξ, zero_mul] at hid
    have : hfun γ (1 + 1 / ξ) = 0 := by
      rcases mul_eq_zero.mp hid.symm with h1 | h1
      · linarith
      · exact h1
    linarith
  -- f strictly decreasing on [x+1, ∞)
  have hanti : StrictAntiOn f (Ici (x + 1)) := by
    apply strictAntiOn_of_deriv_neg (convex_Ici _)
    · intro y hy
      exact (hderiv y (by linarith [mem_Ici.mp hy])).continuousAt.continuousWithinAt
    · intro y hy
      rw [interior_Ici] at hy
      have hy' : x + 1 < y := hy
      rw [(hderiv y (by linarith)).deriv]
      exact deriv_neg_of hγ0 hγ1 hξ0 (by linarith [hξ.2]) hhξ
  have := hanti (show x + 1 ∈ Ici (x + 1) from mem_Ici.mpr le_rfl)
    (show x + 1 + 1 ∈ Ici (x + 1) from by simp only [mem_Ici]; linarith) (by linarith)
  unfold R
  simp only [hf] at this
  linarith


/-! # Lesson 5: assembling the theorem -/

theorem R_pos_iff {γ x : ℝ} (hγ : 0 < γ) (hx : 0 < x) :
    0 < R x γ ↔ psi γ x < psi γ (x + 1) := by
  unfold R
  rw [sub_pos, log_lt_log_iff (psi_pos hγ hx) (psi_pos hγ (by linarith))]

theorem R_neg_iff {γ x : ℝ} (hγ : 0 < γ) (hx : 0 < x) :
    R x γ < 0 ↔ psi γ (x + 1) < psi γ x := by
  unfold R
  rw [sub_neg, log_lt_log_iff (psi_pos hγ (by linarith)) (psi_pos hγ hx)]

theorem R_zero_iff {γ x : ℝ} (hγ : 0 < γ) (hx : 0 < x) :
    R x γ = 0 ↔ psi γ x = psi γ (x + 1) := by
  constructor
  · intro h
    rcases lt_trichotomy (psi γ x) (psi γ (x + 1)) with h1 | h1 | h1
    · have := (R_pos_iff hγ hx).2 h1; linarith
    · exact h1
    · have := (R_neg_iff hγ hx).2 h1; linarith
  · intro h; unfold R; rw [h]; ring

/-- ψ_γ(x) ≤ γ x^(−γ), so ψ_γ(n) → 0. -/
theorem psi_le {γ x : ℝ} (hγ : 0 < γ) (hx : 0 < x) : psi γ x ≤ γ * x ^ (-γ) := by
  have hx1 : (0:ℝ) < x + 1 := by linarith
  set c := log (x + 1) - log x with hc
  have hc0 : 0 < c := log_lt_log_succ hx
  have hxc : x * c ≤ 1 := by
    have h := log_le_sub_one_of_pos (show 0 < (x + 1) / x by positivity)
    rw [log_div hx1.ne' hx.ne'] at h
    have e : (x + 1) / x - 1 = 1 / x := by field_simp; ring
    rw [e] at h
    have := mul_le_mul_of_nonneg_left h hx.le
    rw [mul_one_div_cancel hx.ne'] at this
    linarith
  have hw := add_one_le_exp (-(γ * c))
  unfold psi
  rw [rpow_def_of_pos hx, rpow_def_of_pos hx1]
  have e1 : exp (log (x + 1) * -γ) = exp (log x * -γ) * exp (-(γ * c)) := by
    rw [← exp_add]; congr 1; rw [hc]; ring
  rw [e1]
  have hp := exp_pos (log x * -γ)
  have : x * (exp (log x * -γ) - exp (log x * -γ) * exp (-(γ * c)))
      = exp (log x * -γ) * (x * (1 - exp (-(γ * c)))) := by ring
  rw [this, show γ * exp (log x * -γ) = exp (log x * -γ) * γ by ring]
  apply mul_le_mul_of_nonneg_left _ hp.le
  nlinarith

/-- The thresholds: γᵢ is the root for x = i + 1. -/
noncomputable def gam (i : ℕ) : ℝ := Classical.choose (threshold (show (0:ℝ) < (i : ℝ) + 1 by positivity))

theorem gam_spec (i : ℕ) :
    0 < gam i ∧ gam i < 1 ∧ R ((i : ℝ) + 1) (gam i) = 0 ∧
      ∀ γ, 0 < γ → ((0 < R ((i : ℝ) + 1) γ ↔ γ < gam i) ∧ (R ((i : ℝ) + 1) γ < 0 ↔ gam i < γ)) :=
  Classical.choose_spec (threshold (show (0:ℝ) < (i : ℝ) + 1 by positivity))

theorem gam_succ_lt (i : ℕ) : gam (i + 1) < gam i := by
  obtain ⟨h0, h1, hR, _⟩ := gam_spec i
  have hneg := R_succ_neg h0 h1 (by positivity) hR
  have hc : ((i + 1 : ℕ) : ℝ) + 1 = (i : ℝ) + 1 + 1 := by push_cast; ring
  obtain ⟨_, _, _, hsign⟩ := gam_spec (i + 1)
  rw [← hc] at hneg
  exact ((hsign _ h0).2).1 hneg

theorem gam_strictAnti : StrictAnti gam := strictAnti_nat_of_succ_lt gam_succ_lt

theorem gam_tendsto : Tendsto gam atTop (nhds 0) := by
  rw [tendsto_order]
  refine ⟨fun a ha => Eventually.of_forall fun i => lt_trans ha (gam_spec i).1, fun ε hε => ?_⟩
  -- find i with gam i < ε
  suffices hex : ∃ i, gam i < ε by
    obtain ⟨i, hi⟩ := hex
    rw [eventually_atTop]
    exact ⟨i, fun j hj => lt_of_le_of_lt (gam_strictAnti.antitone hj) hi⟩
  by_contra hno
  push Not at hno
  set γ := min ε (1 / 2) / 2 with hγdef
  have hγ0 : 0 < γ := by positivity
  have hγlt : ∀ i, γ < gam i := fun i => by
    have := hno i
    have : min ε (1 / 2) ≤ ε := min_le_left _ _
    have : 0 < min ε (1 / 2) := by positivity
    linarith [hno i]
  -- then ψ_γ(n) increases strictly along n ≥ 1
  have hinc : ∀ n : ℕ, psi γ 1 ≤ psi γ ((n : ℝ) + 1) := by
    intro n
    induction n with
    | zero => simp
    | succ k ih =>
      have hk := ((gam_spec k).2.2.2 γ hγ0).1.2 (hγlt k)
      rw [R_pos_iff hγ0 (by positivity)] at hk
      have hc : ((k + 1 : ℕ) : ℝ) + 1 = (k : ℝ) + 1 + 1 := by push_cast; ring
      rw [hc]; linarith
  -- but ψ_γ(n) ≤ γ n^(−γ) → 0
  have hp1 := psi_pos hγ0 one_pos
  have ht : Tendsto (fun n : ℕ => γ * ((n : ℝ) + 1) ^ (-γ)) atTop (nhds 0) := by
    have h1 := (tendsto_rpow_neg_atTop hγ0).comp
      (tendsto_atTop_add_const_right atTop 1 tendsto_natCast_atTop_atTop)
    simpa using h1.const_mul γ
  obtain ⟨N, hN⟩ := (eventually_atTop.1 ((tendsto_order.1 ht).2 _ hp1))
  have := hN N le_rfl
  have := psi_le hγ0 (show (0:ℝ) < (N : ℝ) + 1 by positivity)
  have := hinc N
  linarith

/-- **Main theorem**, in the form of the drafted Left to Solve statement. -/
theorem main :
    let ψ : ℝ → ℝ → ℝ := fun γ x => x * (x ^ (-γ) - (x + 1) ^ (-γ))
    ∃ g : ℕ → ℝ,
      (∀ i : ℕ, 0 < g i ∧ ψ (g i) ((i : ℝ) + 1) = ψ (g i) ((i : ℝ) + 2) ∧
        ∀ γ : ℝ, 0 < γ → ψ γ ((i : ℝ) + 1) = ψ γ ((i : ℝ) + 2) → γ = g i) ∧
      StrictAnti g ∧
      Filter.Tendsto g Filter.atTop (nhds 0) ∧
      ∀ (i : ℕ) (γ : ℝ), g (i + 1) < γ → γ < g i →
        (∀ n : ℕ, 1 ≤ n → n < i + 2 → ψ γ (n : ℝ) < ψ γ ((n : ℝ) + 1)) ∧
        (∀ n : ℕ, i + 2 ≤ n → ψ γ ((n : ℝ) + 1) ≤ ψ γ (n : ℝ)) := by
  intro ψ
  have hψ : ∀ γ x, ψ γ x = psi γ x := fun _ _ => rfl
  have two : ∀ i : ℕ, (i : ℝ) + 2 = (i : ℝ) + 1 + 1 := fun i => by ring
  refine ⟨gam, fun i => ?_, gam_strictAnti, gam_tendsto, fun i γ hlo hhi => ?_⟩
  · obtain ⟨h0, _, hR, hsign⟩ := gam_spec i
    refine ⟨h0, ?_, fun γ hγ heq => ?_⟩
    · rw [hψ, hψ, two]; exact (R_zero_iff h0 (by positivity)).1 hR
    · rw [hψ, hψ, two] at heq
      have hR0 := (R_zero_iff hγ (by positivity)).2 heq
      rcases lt_trichotomy γ (gam i) with h | h | h
      · have := ((hsign γ hγ).1).2 h; linarith
      · exact h
      · have := ((hsign γ hγ).2).2 h; linarith
  · have hγ0 : 0 < γ := lt_trans (gam_spec (i + 1)).1 hlo
    constructor
    · intro n hn1 hn2
      obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
      have hki : k ≤ i := by omega
      have hlt : γ < gam k := lt_of_lt_of_le hhi (gam_strictAnti.antitone hki)
      have hk := ((gam_spec k).2.2.2 γ hγ0).1.2 hlt
      rw [R_pos_iff hγ0 (by positivity)] at hk
      rw [hψ, hψ]; push_cast; exact hk
    · intro n hn
      obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
      have hki : i + 1 ≤ k := by omega
      have hlt : gam k < γ := lt_of_le_of_lt (gam_strictAnti.antitone hki) hlo
      have hk := ((gam_spec k).2.2.2 γ hγ0).2.2 hlt
      rw [R_neg_iff hγ0 (by positivity)] at hk
      rw [hψ, hψ]; push_cast; exact hk.le

end LDThreshold

theorem Bio.luria_delbruck_dsd_threshold.proof :
    type_of% @Bio.luria_delbruck_dsd_threshold.statement :=
  LDThreshold.main
