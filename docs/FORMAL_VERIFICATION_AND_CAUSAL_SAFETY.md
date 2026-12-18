# Formal Verification (Lean 4) & Causal Safety Architecture

<div class="doc-notice">
  <strong>Pre-clinical research boundary (<code>clinical_use = False</code>, <code>medical_device = False</code>):</strong> Machine-checked theorems in Lean 4 prove exact mathematical properties of software specifications and integer fixed-point implementations. Formal software proofs and retrospective benchmarks do <strong>not</strong> constitute clinical validation or regulatory clearance, and this software must never be used to control real insulin dosing hardware or make treatment decisions.
</div>

Starting in **SDK v1.5.39 / v1.5.40** and **Research Workbench beta 0.2.17**, `IINTS-AF` pairs empirical multi-cohort benchmarks with a **zero-external-dependency Lean 4 formal proof suite (`118` kernel-audited theorems)** and **biophysically constrained default forecasters** across Python, freestanding ANSI C99, and `#![no_std]` Rust.

<div class="doc-facts">
  <div>
    <span class="doc-fact__value">118 theorems</span>
    <span class="doc-fact__label">0 <code>sorry</code> · 0 custom axioms (Lean v4.36.0)</span>
  </div>
  <div>
    <span class="doc-fact__value">21.37 mg/dL</span>
    <span class="doc-fact__label">OhioT1DM zero-shot +30m RMSE (N = 12)</span>
  </div>
  <div>
    <span class="doc-fact__value">0.0% → 74.3%</span>
    <span class="doc-fact__label">Hypo alert recall (&lt;75 mg/dL) after monotone projection</span>
  </div>
  <div>
    <span class="doc-fact__value">0-LSB parity</span>
    <span class="doc-fact__label">Python · ANSI C99 · <code>#![no_std]</code> Rust · Lean 4</span>
  </div>
</div>

---

## 1. Why Software Parity Alone Is Not Enough (`SCI-1 .. SCI-5`)

Bit-exact parity between Python, C99 fixed-point arithmetic, and Lean 4 guarantees that an algorithm executes its equations without overflow or drift—**not** that observational closed-loop weights remain valid under intervention or open-loop shifts. A four-pillar audit across `29,875` untouched clinical windows of `OhioT1DM` ($N = 12$), Pearl's causal `do`-calculus, and two-compartment subcutaneous insulin pharmacokinetics identified five structural failure modes that are now solved **by default (`True`)** in `IINTS-SDK`:

| ID | Scientific pitfall found in unconstrained frozen closed-loop models | Resolution shipped as SDK default (`v1.5.39+`) | Kernel Lean 4 proof (`M6`) |
| --- | --- | --- | --- |
| **`SCI-1`** | **Non-monotone rescue-carb rebound:** Below `90 mg/dL`, observational closed-loop `11p`/`61p` had $\partial\hat{G}_{t+30}/\partial G_t = -0.90 < 0$ (predicting *higher* glucose when current glucose drops), causing `0.00%` `+30m` hypo recall on open-loop `OhioT1DM`. | `enforce_monotone_low_glucose = True` default projects the hinge weight so $\partial\hat{y}/\partial G \ge 0$ globally on `[40, 400] mg/dL` with exact flat equilibrium $\hat{y}_h(G^*) = G^*$. | `frozen_61p_30m_violates_low_glucose_monotonicity`, `monotoneZeroRescue_exact_equilibrium_fixed_point` |
| **`SCI-2`** | **Pharmacological sign inversion on basal insulin:** Confounding by indication caused frozen `Symbolic_context 133p` to predict rising glucose (`+21.74 mg/dL` at `+60m`) under $\text{do}(\text{basal} \uparrow)$. | `enforce_causal_pharmacology = True` default constrains $w_{\text{basal}}, w_{\text{bolus}} \le 0$ and $w_{\text{carbs}} \ge 0$; `predict_counterfactual_intervention()` raises `ValueError` on confounded `obs780g` weights. | `frozen_133p_violates_causal_basal_pharmacology`, `c99CausalMonoContext_do_calculus_monotone_q8` |
| **`SCI-3`** | **Active-hypo & free-fall blind spot:** A model-only predictive shield checking only $h \in \{1..12\}$ approved insulin at `G = 68 mg/dL` whenever the forecaster predicted a fast rebound. | `PhysioSafePredictiveShieldQ18` enforces unconditional active-hypo shutoff (`G <= 70 + guard`) and unrescued 30-min kinematic descent cutoff (`G + 4 * min(0, vel) <= 70 + guard`) alongside the `29-LSB` quantization guard band. | `legacy_c99_shield_active_hypo_hole_witness`, `physioShield_closes_active_hypo_hole`, `physioShield_closes_unrescued_falling_hole` |
| **`SCI-4`** | **Early post-bolus IOB underestimation (`-0.60 U`):** Memoryless 1st-order `/25` decay dropped a `5.0 U` bolus to `3.914 U` at `+30m`, underestimating active insulin by `~12%` right when stacking risk peaks. | 2-compartment pure-integer `/11` subcutaneous depot ($\tau_{\text{PK}} = 55\text{ min}$) retains `5.000 U` at `+5m` (zero first-step loss) and **`4.516 U` at `+30m`**, closely matching Walsh (`4.543 U`) and Hovorka (`4.479 U`). | `physioShield_zero_first_step_bolus_loss`, `physioShield_retains_more_early_post_bolus_iob_than_1st_order`, `physioShield_2comp_nonneg_and_iob_invariant` |
| **`SCI-5`** | **Closed-loop vs. open-loop cohort shift:** Unprotected frozen `11p`/`61p`/`133p` (`24.62–27.89 mg/dL`) trailed `Persistence` (`23.41 mg/dL`) on open-loop `OhioT1DM`. | Zero-shot monotone projection lowers `+30m` RMSE to **`21.37` / `21.42 mg/dL`** without touching `OhioT1DM` training data, and personal refit reaches **`19.92 mg/dL`**. Explicit `*_obs780g` archive aliases remain available for passive log replication. | Empirical benchmark (`OhioT1DM` $N=12$, `29,875` windows) + `test_symbolic_coupling_and_lean4_sdk_proofs.py` |

---

## 2. Empirical Benchmark on `OhioT1DM` (N = 12, 29,875 Causal Test Windows)

| Forecaster (strictly causal `5-min` evaluation, `0` cross-gap windows) | `+30m` RMSE (`mg/dL`) | `+60m` RMSE (`mg/dL`) | `+30m` Hypo Bias ($y < 70$) | `+30m` Hypo Recall ($\hat{y}<70$ / $<75$) | Dangerous Missed Hypo ($\hat{y}>80 \mid y<70$) |
| --- | :---: | :---: | :---: | :---: | :---: |
| `Persistence` (zero-order hold) | `23.406` | `38.484` | `+9.61` | `55.47%` / `68.25%` | `20.80%` |
| `Damped Linear` (`15-min` slope, $\tau = 45\text{ min}$) | `22.951` | `40.393` | `-0.29` | `79.32%` / `88.93%` | `6.69%` |
| `Symbolic 11p` — *unprotected obs780g* | `24.618` | `42.515` | `+55.57` | `0.00%` / `0.00%` | `100.00%` |
| **`Symbolic 11p` — *monotone default (zero-shot)*** | **`21.365`** | **`38.808`** | **`+7.64`** | **`60.71%` / `74.33%`** | **`17.40%`** |
| `SymbolicSparse 61p` — *unprotected obs780g* | `25.005` | `41.255` | `+57.85` | `0.00%` / `0.00%` | `100.00%` |
| **`SymbolicSparse 61p` — *monotone default (zero-shot)*** | **`21.416`** | **`38.352`** | **`+7.77`** | **`60.58%` / `73.97%`** | **`17.52%`** |
| **`SymbolicSparse 61p` — *personal refit + monotone*** | **`19.924`** | **`33.679`** | `+15.37` | `25.67%` / `45.74%` | `33.58%` |
| **`Symbolic_context 133p` — *personal + causal + monotone*** | **`21.064`** | **`34.806`** | **`+10.77`** | **`43.19%` / `60.46%`** | **`25.79%`** |
| **`A_niveau_CGM 25f` — *personal Ridge ($\alpha = 200$)*** | **`20.091`** | **`33.522`** | `+15.37` | `25.91%` / `44.53%` | `31.87%` |

---

## 3. Lean 4 Proof Suite (`formal/lean_sdk_proofs/` — `118` Audited Theorems)

```mermaid
flowchart TB
  subgraph SDK["IINTS-SDK Defaults (Monotone &amp; Causal = True)"]
    direction LR
    S11["Symbolic11p (11p · 12 B)"]
    S61["SymbolicSparse61p (61p · 12 B)"]
    S133["SymbolicContext133p (133p · 36 B)"]
    SHD["PhysioSafePredictiveShieldQ18 (2-Comp /11 PK · 24 B)"]
    S11 --> SHD
    S61 --> SHD
    S133 --> SHD
  end

  subgraph MCU["Zero-Float Embedded Firmware (deploy/mcu_nostd)"]
    direction LR
    C99["ANSI C99 Header (0 float · 0 heap)"]
    RUST["#![no_std] Rust Crate (14/14 cargo test)"]
  end

  subgraph LEAN["Lean 4 Kernel (v4.36.0 — 118 Audited Theorems)"]
    direction LR
    M14["M1..M4: Microdynamics, AID, TCN/CQR, TIR/MECE-6"]
    M56["M5..M6: 9-State Context, SCI-1..4, C99 do-Calculus &amp; 2-Comp Shield"]
    AUD["AuditAxioms.lean (118 theorems · 0 sorry · 0 custom axioms)"]
    EXE["iints_sdk_lean_verifier (0-LSB JSON Oracle)"]
    M14 --> M56 --> AUD
    M56 --> EXE
  end

  SDK <-->|"0-LSB Parity"| MCU
  EXE <-->|"Differential Testing"| SDK
  EXE <-->|"Differential Testing"| MCU
```

| Module | File (`formal/lean_sdk_proofs/IintsSdkProofs/`) | Scope & Key Theorems |
| --- | --- | --- |
| **`M1`** | `Symbolic11p61pDefs.lean` & `Symbolic11p61pProofs.lean` | 3-state spectral poles (`0`, `81/400`, `3/4`), sharp reachable bounds (`|G - f| <= 72.9`, `|v| <= 90`), `1`-Lipschitz clipping/hinge, `±1 LSB` Q8 deadband, `int64` overflow freedom. |
| **`M2`** | `AidControlAndSafety.lean` | Homothetic pediatric scaling $\rho_{\text{ped}} \in [3/25, 1]$, AlphaEvolve `EvolvedV3` PISA gate dominance (`gate_v2 <= gate_v3`), Warsaw–Hovorka FPU dual-wave mass conservation, `IndependentSupervisor` unconditional hypo shutoff & IOB cap. |
| **`M3`** | `QuantileTcnAndMcu.lean` | Non-crossing 3-quantile head (`20 <= Q05 <= Q50 <= Q95 <= 600`), `LagSafeCQR` interval enclosure, `hypo_prob_from_3q` anchors, `smooth_c1_knee` `|z| <= 4.5` saturation, symmetric `INT8` error bound `<= w_max / 254`. |
| **`M4`** | `GlycemicAndProtocolMath.lean` | Kovatchev `LBGI + HBGI = BGRI` orthogonality, continuous-time `trapezoidal_time_in_bands` exact partition of unity (`= 1`), Jury–Schur `AR(2)` triangle projection, 1-D `BoxQP` optimality, ICH-E9 / Protocol v1.1 MECE-6 classification (`B2 != B1`). |
| **`M5`** | `SymbolicContextAndShield.lean` | 9-state `Symbolic_context 133p` (`Q8/Q18/Q14` `>> 24`), naive-`Q8` `12-LSB` slow-filter deadband falsification, `int64` MAC overflow freedom, `29-LSB` guard-band exact-model PLGS soundness. |
| **`M6`** | `ScientificValidityAndPhysioShield.lean` | Exact monotonicity iff condition, `SCI-1..SCI-4` falsification witnesses, exact `[40, 400]` flat equilibrium, bit-exact `0-LSB` C99 `do`-calculus sign monotonicity (`c99CausalMonoContext_do_calculus_monotone_q8`), and 2-compartment `c99PhysioSafeShieldStep` safety & PK theorems. |
| **`Audit`** | `AuditAxioms.lean` | Compile-time elaborator check verifying all **`118`** theorems depend **only** on Lean's standard foundational axioms (`propext`, `Quot.sound`, `Classical.choice`). |

---

## 4. Reproduce Locally

=== "Python SDK & Differential Tests"

    ```bash
    python -m pip install -U "iints-sdk-python35[full]"
    pytest tests/test_symbolic_coupling_and_lean4_sdk_proofs.py -v
    ```

=== "Lean 4 Kernel Proof Suite"

    ```bash
    cd formal/lean_sdk_proofs
    lake build
    ./.lake/build/bin/iints_sdk_lean_verifier info
    # {"lean_version":"4.36.0","package":"iints_sdk_proofs","audited_theorems":118,"custom_axioms":0,"sorries":0,"clinical_use":false,"medical_device":false}
    ```

=== "#![no_std] Rust & C99 Firmware"

    ```bash
    cd deploy/mcu_nostd
    cargo test
    # 14/14 passed (including 0-LSB C99/Rust/Python parity & 2-compartment shield invariants)
    ```
