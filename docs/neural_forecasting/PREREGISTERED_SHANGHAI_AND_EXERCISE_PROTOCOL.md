# Pre-Registered Protocol: Cohort 4 (`ShanghaiT1DM`) & Real Fitbit Exercise Stress Audit

- **Protocol ID**: `iints-round9c-shanghai-t1dm-and-hupa-exercise-v2-preregistration`
- **Protocol JSON SHA-256**: `e8c1fd5fe70b8e51e25e7a3003f5998f6d7120f559484328df3c0e3b74e76034`
- **Locked Before Inference**: `True` (`zero_retraining_zero_recalibration_on_external_cohort = True`)
- **Safety Flags**: `clinical_use = False`, `medical_device = False`

## 1. External Cohort 4: Official `ShanghaiT1DM` (2023)
- **Source**: Zhao et al., *Scientific Data* 10, 35 (2023), DOI `10.1038/s41597-023-01940-7`; Figshare DOI `10.6084/m9.figshare.21600933.v5` (`CC BY 4.0`).
- **Archive Integrity**: Publisher MD5 `4bfb61cfa506b48155fd9e841ee48e21`, Verified ZIP SHA-256 `59b5f5c4053a32bb6b7827844a0191597dc82228fe88ce332a189fdfc659c4cb`.
- **Cohort & Zero-Lookahead Rule**: `12` East Asian T1D adults (`SH1001`–`SH1012`) across `16` hospital monitoring streams (`15`-min Abbott FreeStyle Libre Pro/H). Forecast origins `t_0`, lookback boundary `t_0 - 60m`, and all 4 targets (`+15, +30, +60, +90m`) are restricted strictly to uninterpolated 15-min sensor anchors (`is_sensor_anchor = True`) within the same hospitalization.
- **Natural vs Synthetic Fault Separation**:
  - *Natural (`0%` synthetic)*: `N1` all clean anchors; `N2` high sensor roughness (`RMS_acc >= 10 mg/dL`); `N3` natural 15-min V-dips (`<= -15 mg/dL` drop + `>= +12 mg/dL` immediate rebound); `N4` inpatient capillary-reference `CBG` vs `CGM` discordance admissions (`MARD >= 20%`).
  - *Synthetic (`100%` synthetic)*: `S1` PISA `-25 mg/dL`; `S2` PISA `-40 mg/dL`; `S3` `15-min` `NaN` dropout (`LOCF`).

## 2. Real Measured Fitbit Physical Activity & Heart-Rate Stress Audit (`HUPA-UCM`)
- **Source**: Official `HUPA-UCM` (`DOI: 10.17632/3hbcscwz44.1`, `CC BY 4.0`) Fitbit Ionic `steps` & `heart_rate` streams (`100%` HR coverage across `24` real sensor subjects, `0%` synthetic).
- **Strictly Causal Pre-Origin Strata (`<= t_0` only)**:
  - `E0_resting_sedentary`: `steps_30m <= 30`, `mean_hr_30m < 85 bpm`, `max_steps_prior90m <= 150`.
  - `E1_moderate_ambulation`: `(steps_30m >= 250 or mean_hr_30m >= 100 bpm)` and not `E2`.
  - `E2_vigorous_aerobic_bout`: `steps_30m >= 800` or `mean_hr_30m >= 115 bpm`.
  - `E3_post_exercise_recovery_90m`: currently resting (`steps_30m < 250`, `mean_hr_30m < 100 bpm`), preceded within `[t_0 - 90m, t_0 - 30m]` by a vigorous bout (`E2`).
