# IINTS-SDK Lean 4 Formal Verification Suite (`iints_sdk_proofs`)

Zero-external-dependency Lean 4 (`leanprover/lean4:v4.36.0`) formal proof suite and native differential verifier (`iints_sdk_lean_verifier`) for the mathematical, algorithmic, fixed-point quantization, control-safety, and statistical invariants of `IINTS-SDK`.

## Governance & Scope Boundary

- **Zero `sorry` & Zero Custom `axiom`**: `IintsSdkProofs/AuditAxioms.lean` runs inside the Lean 4 elaborator during `lake build` and fails compilation if any audited theorem depends on `sorryAx` or on any axiom outside `{propext, Quot.sound, Classical.choice}`.
- **Pre-Clinical Research Software Only**: `clinicalUse = false`, `medicalDevice = false`. These theorems verify mathematical properties of the software specifications and fixed-point/rational implementations; they do **not** establish physiological or clinical safety in human subjects (for example, a dose supervisor cannot withdraw insulin already delivered subcutaneously).

## Modules (`118` Kernel-Checked Theorems)

1. **`IintsSdkProofs/Symbolic11p61pDefs.lean` & `Symbolic11p61pProofs.lean` (`M1`)**:
   - Exact rational (`Rat`) and bit-exact `C99 Q8/Q12/Q16` specifications of `Symbolic11pPredictor` (`11` params, `12 B` state) and `SymbolicSparse61pPredictor` (`61` params, `12 B` state).
   - 3-state recurrence eigenvalues (`0`, `81/400 = 0.2025`, `3/4 = 0.75`), error-contraction equations, unique constant-input equilibrium, sharp invariant bounds (`|G - f| <= 72.9 mg/dL`, `|v| <= 90 mg/dL` with constructive attainment witnesses), `1`-Lipschitz `[40, 400]` clipping and `max(90 - G, 0)` hinge, `±1 LSB` Q8 velocity deadband, and signed `int32`/`int64` overflow freedom.
2. **`IintsSdkProofs/AidControlAndSafety.lean` (`M2`)**:
   - `WhiteBoxAIDPumpAlgorithm` homothetic pediatric scaling `rho_ped ∈ [3/25, 1]`, monotonicity, and adult neutrality (`rho_ped = 1`).
   - AlphaEvolve `EvolvedV3` vs `V2` causal PISA/physics innovation gate `[0, 1]` bounds, universal dominance (`gate_v2 <= gate_v3`), strict cliff-onset witness, lazy fast-path exactness, and convex forecast envelope bounds.
   - Warsaw–Hovorka FPU dual-wave bolus split (`alpha_fast ∈ [12/25, 1]`, pure-carb identity, insulin mass conservation, contractive non-negative delayed pool, and zero delivery under hypoglycemia guard).
   - `IndependentSupervisor` dose-approval safety contract (`0 <= u_approved <= max_bolus`, IOB ceiling invariant, and unconditional `u_approved = 0` shutoff on any current, predicted-30m, momentum-30m, or falling-rate hypoglycemia guard).
3. **`IintsSdkProofs/QuantileTcnAndMcu.lean` (`M3`)**:
   - Strict non-crossing 3-quantile head (`d_05 < d_50 < d_95` with `>= 1/1000` margin) and physiological ordering (`20 <= Q_05 <= Q_50 <= Q_95 <= 600`).
   - `LagSafeCQR` 90% conformal interval enclosure and non-shrinking expansion.
   - `hypo_prob_from_3q` probability bounds `[0, 1]`, exact quantile anchors `{0.05, 0.50, 0.95}`, and regime bounds.
   - `tdd_adaptive_v2` `smooth_c1_knee` core identity, odd symmetry, and hard `|z_out| <= 4.5` saturation cap, plus symmetric per-channel `INT8` (`[-127, 127]`) quantization error bound `<= w_max / 254`.
4. **`IintsSdkProofs/GlycemicAndProtocolMath.lean` (`M4`)**:
   - Kovatchev point-risk non-negativity, branch orthogonality (`r_low * r_high = 0`), and exact `LBGI + HBGI = BGRI` decomposition.
   - Continuous-time piecewise-linear `trapezoidal_time_in_bands` conservation theorem (5 consensus bands lie in `[0, 1]` and sum to exact `1` on every flat, rising, or falling segment).
   - Jury–Schur `AR(2)` stability-triangle projection (`|a_2| < 1`, `1 - a_1 - a_2 > 0`, `1 + a_1 - a_2 > 0` for all inputs).
   - 1-D `BoxQP` variational inequality & quadratic optimality, Winkler proper interval score lower bound, and ICH-E9 / Protocol v1.1 6-category MECE equivalence/superiority partition (`A1, A2, B1, B2, C1, C2`, proving `B2 != B1`).
5. **`IintsSdkProofs/SymbolicContextAndShield.lean` (`M5`)**:
   - 9-state multimodal `Symbolic_context 133p` (`3` CGM + `6` fast/slow pump & meal filters `lambda_fast = 1/5`, `lambda_slow = 1/25`) in exact `Rat` and multi-scale `Q8/Q18/Q14` (`Q32` MAC `>> 24`), odd-divisor rounding bounds, naive-`Q8` `12-LSB` deadband falsification (`> 9.15 mg/dL` vs `< 0.01 mg/dL` in `Q18`), 9-state invariant preservation, and `int64`/`int32` overflow freedom.
   - Closed-loop `Q8/Q18` `c99PredictiveSafetyShieldStep`: `[0, u_max]` actuation safety under arbitrary runaway upstream proposals, inductive integer `0 <= IOB <= IOB_max` invariance, conservative floor IOB clearance `iob - iob/25 >= (24/25)*iob`, and `29-LSB` (`0.11328125 mg/dL`) guard-band PLGS soundness (`0` missed exact hypo suspends) + bounded conservatism.
6. **`IintsSdkProofs/ScientificValidityAndPhysioShield.lean` (`M6`)**:
   - Necessary & sufficient algebraic characterization `(0 <= 1 + w0) /\ (w3 <= 1 + w0)` for global glucose-level monotonicity of symbolic low-glucose hinge readouts.
   - Formal scientific falsification theorems on unconstrained observational closed-loop weights (`frozen_61p_30m_violates_low_glucose_monotonicity`, `frozen_11p_30m_violates_low_glucose_monotonicity`, `frozen_133p_violates_causal_basal_pharmacology`, and `legacy_c99_shield_active_hypo_hole_witness` at `G = 68 mg/dL`).
   - Formal monotonicity, exact `[40, 400] mg/dL` flat-glucose equilibrium (`monotoneZeroRescue_exact_equilibrium_fixed_point`), and Pearl `do`-calculus sign proofs — both over `Rat` AND directly on the bit-exact quantized C99 `Q8/Q18/Q14` `>> 24` integer kernel (`c99CausalMonoContext_zero_input_equilibrium_q8`, `c99CausalMonoContextMacQ32_overflow_free`, `c99CausalMonoContext_do_calculus_monotone_q8`).
   - Biophysical 2-compartment `Q8/Q18` physiological safety shield `c99PhysioSafeShieldStep` (`tau_PK = 55 min = 11 * 5 min`): `[0, u_max]` actuation bounds, 2-compartment non-negativity and `s1 + s2 <= IOB_max` invariance, inter-compartment mass conservation, zero first-step bolus loss (`s2 = 0 => iobRem = s1`), `+0.602 U` higher `+30 min` post-bolus IOB retention than 1st-order `/25` (`4.5158 U` vs `3.9138 U` on `5.0 U`), unconditional active-hypo shutoff (`gCurQ8 <= suspQ8 + guardQ8`), unconditional unrescued falling-glucose shutoff (`gCurQ8 + 4 * min(0, velQ8) <= suspQ8 + guardQ8`), and preserved `29-LSB` exact-model PLGS soundness.

## Build & Verify

```bash
cd formal/lean_sdk_proofs
lake build
./.lake/build/bin/iints_sdk_lean_verifier info
```
