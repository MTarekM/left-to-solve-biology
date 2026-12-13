# Global stability in a Ross–Macdonald malaria model with waning immunity

Code, Lyapunov weights and validated certificates for the paper

> M. Tarek, *Global stability in a Ross–Macdonald malaria model with waning immunity: analytic theorems, Lyapunov reductions and validated computer-assisted certificates* (2026). The source is in `paper/`.

## What is proved

| Result | Statement | How |
|---|---|---|
| Thm 1 | E* is locally asymptotically stable for all parameters, δ ≥ 0 | Hurwitz certificate (1053 positive monomials); partly in Lean 4 (`lean/`) |
| Thm 2, 2′ | δ = 0: global stability under one-variable conditions; validated box ε∈[0.3,0.999], ω,σ∈[e^-2.3, e^2.3] | analytic + interval arithmetic (`delta0/`) |
| Thm 3 | δ = 0 with an α·W_R term: one-variable sufficient condition | analytic; per-point interval certificate (`alpha/`) |
| Thm 4 | δ = 0: global stability if r₁/(μ_h+r₂) < 1 + μ_v(μ_h+r₁)/(β_vΛ_v), in particular if r₁ < μ_h+r₂ | **fully analytic** (Li–Muldowney); numerical cross-check in `lm/` |
| Thm 5 | δ ≥ 0: exact one-variable reduction; per-point validated certificates | analytic + interval (`rig/`, `d4/`) |
| Thm 7 | global stability at points where every reduction fails, including realistic malaria with δ = 10⁻³/day | validated 4-D certificates (`c4/`) |

**Not proved:** global stability for all parameters at once (see the paper's open problems).

## Reproduce

```bash
pip install -r requirements.txt
python reproduce/thm7_global.py malaria   # Thm 7(b), about 1 s
python reproduce/thm7_global.py hp1       # Thm 7(a), about 2 min
python reproduce/thm5_point.py 1e-4       # Thm 5, malaria with delta = 1e-4 per day, about 1 min
python reproduce/thm2prime_box.py         # Thm 2' region, about 6 s
python reproduce/thm4_verify.py           # Thm 4 cross-check
python reproduce/sym_identity.py          # exact identity behind Thm 5
```

## Lean 4 (Mathlib, toolchain v4.33.1)

Put the files in a Lean 4 project with Mathlib, then run `lake env lean <file>`. None contains `sorry`, and each uses only the standard axioms (`propext`, `Classical.choice`, `Quot.sound`).

| File | What it checks |
|---|---|
| `lean/RossMacdonaldCoeffs.lean` | Theorem 1: aₖ > 0 for all δ ≥ 0 |
| `lean/RossMacdonaldHurwitz0.lean` | Theorem 1 with δ = 0: the full Liénard–Chipart conditions |
| `lean/RMGlobal.lean` | three-term AM–GM and G̃ ≥ g(u); Lemma A; ωρ < 1; bound on W_η′; **Theorem 4's row sums and their negativity**; **the exact identity behind Theorem 5** |

Not formalised:

- LaSalle's principle and the Li–Muldowney theorem (not in Mathlib);
- the compound-matrix formula;
- the interval-arithmetic certificates.

## Validation level

The certificates use floating-point interval arithmetic with outward rounding (`nextafter`).

Two components are not yet fully rigorous:

- **Weyl test near E\*:** it uses a floating-point eigenvalue with a 1e-9 relative margin.
- **`exp`/`log` ranges:** they are widened by a few ulps rather than computed with a correctly rounded library.

Replacing both with a verified interval library and a verified eigenvalue bound is routine but not yet done.

## Layout

| Folder | Contents |
|---|---|
| `lean/` | Lean 4 proofs for Thm 1 |
| `delta0/` | Thm 2′ region certificate |
| `alpha/` | Thm 3 |
| `lm/` | Thm 4 checks and weight search |
| `d4/` | δ > 0 reduction tools |
| `rig/` | Thm 5 certificates, symbolic identity |
| `c4/` | 4-D certifiers (`cert4d.py`, `global4d.py`), certifier-in-the-loop search (`oracle*.py`), parameter-box tools (`gbox.py`, `gmv.py`), stored weights |
| `lp/` | LP search for Lyapunov weights |

## Use of AI tools

The scripts and drafts were produced with substantial assistance from an AI system (Anthropic's Claude), working under the author's direction. Every computer-assisted claim can be reproduced with the commands above. The paper reports the errors found during the work.

## License

MIT (see `LICENSE`). If you use this code, please cite the paper (`CITATION.cff`).
