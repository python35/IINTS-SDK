# Acht-Cohorten Klinische Generalisatie (`N = 214`) & Horizon-3 Validatie

> **Onderzoeks- en veiligheidsgrens (`clinical_use = False`, `medical_device = False`):** Preklinisch onderzoekssoftware- en benchmarkdocument. Nul hertraining op externe cohorten.

Zie voor alle reproduceerbare CSV- en JSON-artefacten:
- `results/expanded_cohorts_and_horizon3_validation/preregistered_protocol.json` (`SHA-256: 40bd7057004e595e7e06352e5ffc421d9161aabcbe40ca649be38894fc143205`)
- `results/expanded_cohorts_and_horizon3_validation/validation_summary.json`
- `results/expanded_cohorts_and_horizon3_validation/grand_eight_cohort_ledger.csv`
- `docs/neural_forecasting/figures/fig21_seven_cohort_pedap_wearable_and_riccati_mpc.png`

## Kernresultaten
1. **8 Klinische T1D-Cohorten (`N = 214`, 2 tot ≥65 jaar):** `OhioT1DM` (`11,18 mg/dL`), `AZT1D` (`11,57 mg/dL`), `HUPA-UCM` (`13,79 mg/dL`), `ShanghaiT1DM` (`13,97 mg/dL`), `MTOS-T1D` (`14,75 mg/dL`), `T1D-UOM` (`15,83 mg/dL`), `PEDAP` peuters 2–5 jaar (`21,68 mg/dL` vs `26,15` persistentie) en `AIDE-T1D` ouderen ≥65 jaar (`14,85 mg/dL`).
2. **Pediatrische `16 B` TDD-Scaler op Echte Peuters (`PEDAP`, $N=66$):** Monotone verbetering van `rho_min = 1,00` (`21,59 mg/dL`) → `0,40` (`21,35 mg/dL`) → `0,15` (`21,21 mg/dL`, Wilcoxon $p = 5{,}59 \times 10^{-11}$).
3. **Wearable-Inspanning & Dexcom G6 Sensorveroudering:** Dag 1 (`<24u` na plaatsing) vertoont `17,01 mg/dL` MAE tegenover `14,57 mg/dL` op Dagen 2–7 en `14,08 mg/dL` op Dagen 8–10 (`60.804` vensters op `AIDE-T1D`).
4. **Riccati `BoxQP` Meal-MPC + `IINTS v2` Foutenschild & Pareto `Guard C`:** KKT-residu $< 7{,}9 \times 10^{-8}$, `5,8×` beter basaalbehoud tijdens nachtelijke PISA-compressie en strikte Pareto-dominantie van `guard_c_pareto_iob_adaptive=True` op `UVa/Padova`.
