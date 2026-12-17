/-
IINTS-SDK Formal Verification Suite — Compile-Time Kernel Axiom & `sorry`-Freedom Auditor
File: IintsSdkProofs/AuditAxioms.lean

Runs inside the Lean 4 elaborator during `lake build` to verify that every single theorem in
`IintsSdkProofs` depends ONLY on Lean 4's standard foundational axioms
(`propext`, `Quot.sound`, `Classical.choice`) — ZERO `sorryAx` and ZERO custom `axiom`s.
-/

import Lean
import IintsSdkProofs.ScientificValidityAndPhysioShield

namespace IintsSdkProofs

def auditedSdkTheorems : List Lean.Name :=
  [ ``clinicalUse_is_false,
    ``medicalDevice_is_false,
    ``sym_filter_pole_exact,
    ``sym_velocity_pole_exact,
    ``sym_constant_equilibrium,
    ``sym_error_propagation_step,
    ``sym_filter_invariant_and_sharp_diff,
    ``sym_filter_diff_bound_attained,
    ``symVelAux_reset_in_range,
    ``symVelAux_step_identity,
    ``sym_velocity_invariant_and_sharp_bound,
    ``sym_velocity_bound_attained,
    ``ratClamp_bounds,
    ``symClipRat_bounds,
    ``symClipRat_idempotent,
    ``symClipRat_monotone,
    ``symClipRat_lipschitz1,
    ``symHingeRat_nonneg_and_range,
    ``symHingeRat_lipschitz1,
    ``symForecast11Rat_in_physiological_range,
    ``symForecast61Rat_in_physiological_range,
    ``c99ClipQ8_bounds,
    ``c99RefinedUpdate_constant_equilibrium,
    ``c99Velocity_deadband_1lsb,
    ``c99Filter_update_invariant_and_int64_safe,
    ``c99Forecast11Q8_in_q8_range,
    ``c99Forecast61Q8_in_q8_range,
    ``c99LinearMacQ20_overflow_free,
    ``pediatricRho_bounds,
    ``pediatricRho_adult_neutral,
    ``pediatricRho_monotone,
    ``pediatric_scaled_ceiling_bounds,
    ``gateV2Pisa_unit_interval,
    ``gateEvolvedV3Pisa_unit_interval,
    ``gateEvolvedV3_dominates_gateV2,
    ``gateEvolvedV3_strict_onset_witness,
    ``physicsGateCombine_unit_interval,
    ``physicsGateBlend_lazy_zero_exact,
    ``physicsGateBlend_convex_envelope,
    ``fpuAlphaFast_pure_carb_is_one,
    ``fpuAlphaFast_bounds,
    ``fpuDualWave_mass_conservation,
    ``fpuPoolStep_nonneg_and_contractive,
    ``fpuPoolStep_zero_delivery_on_hypo_guard,
    ``supervisor_nonneg_and_bolus_capped,
    ``supervisor_iob_ceiling_invariant,
    ``supervisor_unconditional_hypo_shutoff,
    ``noncrossing_deltas_strict,
    ``ratClamp_monotone,
    ``reconstructed_quantiles_ordered_and_bounded,
    ``cqrInterval90_encloses_median,
    ``cqrInterval90_non_shrinking_expansion,
    ``hypoProbFrom3Q_unit_bounds,
    ``hypoProbFrom3Q_regime_bounds,
    ``hypoProbFrom3Q_exact_anchors,
    ``smoothC1Knee_identity_inside_knee,
    ``smoothC1Knee_hard_saturation_bound,
    ``smoothC1Knee_odd_symmetry,
    ``clampInt8Sym_bounds,
    ``int8_symmetric_dequant_error_bound,
    ``rat_sq_nonneg,
    ``kovatchev_risk_nonneg,
    ``kovatchev_orthogonal_and_bgri_exact,
    ``rat_div_nonneg_of_pos,
    ``clamp_interval_telescopes,
    ``clamp_interval_telescopes_rev,
    ``slopedFiniteBand_rising_telescopes,
    ``slopedFiniteBand_falling_telescopes,
    ``trapezoidal_time_in_bands_partition_of_unity,
    ``projectAr2_satisfies_jury_schur_triangle,
    ``boxQp_1d_projection_variational_and_optimal,
    ``winklerScore_lower_bounded_by_width,
    ``mece6_mutually_exclusive_and_exhaustive,
    ``mece6_B1_characterization_and_point_bound,
    ``mece6_B2_never_implies_equivalence,
    ``symContext_poles_inside_unit_disc,
    ``symContext_constant_equilibrium_rat,
    ``symContext_telemetry_ema_box_invariant_rat,
    ``symForecastContextRat_in_physiological_range,
    ``c99RoundedDiv5_half_bound,
    ``c99RoundedDiv25_half_bound,
    ``naive_q8_slow_filter_12lsb_deadband_falsification,
    ``c99_div5_preserves_nonneg_cap,
    ``c99_div25_preserves_nonneg_cap,
    ``c99_fast_telemetry_2lsb_deadband,
    ``c99_slow_telemetry_12lsb_deadband,
    ``c99ContextResetFP_telemetry_in_bounds,
    ``c99ContextUpdateFP_preserves_telemetry_bounds,
    ``c99ContextForecastHeadQ8_in_q8_range,
    ``c99ContextMacQ32_overflow_free,
    ``shipped_context_guard_band_29lsb_certificate,
    ``c99MinForecast12Q8_spec,
    ``c99_shield_actuation_bounds,
    ``c99_shield_preserves_iob_invariant,
    ``c99_iob_floor_decay_conservative_int,
    ``c99_shield_plgs_forces_zero,
    ``guard_band_zero_missed_exact_hypo_suspend_rat,
    ``guard_band_bounded_conservatism_rat,
    ``symbolic_unclipped_level_monotone_iff,
    ``symbolic_clipped_level_monotone_of_conditions,
    ``frozen_61p_30m_violates_low_glucose_monotonicity,
    ``frozen_11p_30m_violates_low_glucose_monotonicity,
    ``frozen_133p_violates_causal_basal_pharmacology,
    ``legacy_c99_shield_active_hypo_hole_witness,
    ``projectMonotoneWeights4Rat_restores_level_monotonicity,
    ``projectCausalWeights10Rat_enforces_do_calculus_signs,
    ``physioShield_actuation_bounds,
    ``physioShield_2comp_nonneg_and_iob_invariant,
    ``physioShield_intercompartment_mass_conservation,
    ``physioShield_zero_first_step_bolus_loss,
    ``physioShield_retains_more_early_post_bolus_iob_than_1st_order,
    ``physioShield_closes_active_hypo_hole,
    ``physioShield_closes_unrescued_falling_hole,
    ``physioShield_preserves_29lsb_exact_model_plgs_soundness,
    ``monotoneZeroRescue_exact_equilibrium_fixed_point,
    ``c99CausalMonoContext_zero_input_equilibrium_q8,
    ``c99CausalMonoContextMacQ32_overflow_free,
    ``c99CausalMonoContext_do_calculus_monotone_q8 ]

def auditedSdkTheoremCount : Nat := auditedSdkTheorems.length

open Lean Elab Command in
#eval show CommandElabM Unit from do
  let env ← getEnv
  let allowed : List Name := [``propext, ``Quot.sound, ``Classical.choice]
  for thmName in auditedSdkTheorems do
    let some cinfo := env.find? thmName
      | throwError s!"Missing audited theorem in environment: {thmName}"
    match cinfo with
    | .thmInfo _ => pure ()
    | _ => throwError s!"Declaration {thmName} is not a kernel theorem!"
    let usedAxioms ← Lean.collectAxioms thmName
    for ax in usedAxioms do
      if ax == ``sorryAx then
        throwError s!"AUDIT FAILURE: theorem {thmName} depends on sorryAx!"
      if !(allowed.contains ax) then
        throwError s!"AUDIT FAILURE: theorem {thmName} depends on non-standard axiom {ax}!"

end IintsSdkProofs
