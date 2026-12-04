//! Generation v2 `#![no_std]` Bare-Metal TDD-Adaptive Exogenous Scaler (`16` bytes SRAM)
//! + Physics-Gated Clean/Fault INT8 Specialist Router (`3,196` bytes ROM).
//!
//! Safety Gate: `CLINICAL_USE = false`, `MEDICAL_DEVICE = false` (pre-clinical research only).

use crate::{micro_c12_std, nano_c8_fault_kd, physics_gate_hybrid};

pub const CLINICAL_USE: bool = false;
pub const MEDICAL_DEVICE: bool = false;
pub const MODEL_ID: &str = "iints-v2-tdd-physics-gated-int8";
pub const TDD_STATE_SRAM_BYTES: usize = 16;
pub const EMA_ETA: f32 = 0.0025_f32;
pub const KNEE_Z: f32 = 3.0_f32;
pub const KNEE_SPAN: f32 = 1.5_f32;
pub const DEFAULT_MIN_RHO: f32 = 1.0_f32;
pub const PEDIATRIC_MIN_RHO: f32 = 0.40_f32;
pub const TODDLER_PEDAP_MIN_RHO: f32 = 0.15_f32;
pub const MAX_RHO: f32 = 10.0_f32;
pub const REF_ADULT_BASAL_U_HR: f32 = 0.85_f32;
pub const REF_ADULT_CARB_RATE_G_HR: f32 = 8.5_f32;

/// 16-byte persistent per-patient causal second-moment EMA state (`[iob, ins_act, cob, carb_ra]`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TddExoState {
    pub s2: [f32; 4],
}

impl Default for TddExoState {
    fn default() -> Self {
        let mut s2 = [0.0_f32; 4];
        let mut k = 0usize;
        while k < 4 {
            let mu = micro_c12_std::EXO_MEAN[k];
            let sd = micro_c12_std::EXO_STD[k];
            s2[k] = mu * mu + sd * sd;
            k += 1;
        }
        Self { s2 }
    }
}

impl TddExoState {
    /// Initialize `16 B` causal TDD state from observable `t=0` pump profile (`basal_u_hr`, optional `icr_g_u`).
    pub fn from_basal_prior(basal_u_hr: f32, icr_g_u: f32, min_rho: f32, max_rho: f32) -> Self {
        let base = Self::default();
        if !basal_u_hr.is_finite() || basal_u_hr <= 0.0_f32 {
            return base;
        }
        let rho_ins = clamp_f32(basal_u_hr / REF_ADULT_BASAL_U_HR, min_rho, max_rho);
        let rho_carb = if icr_g_u.is_finite() && icr_g_u > 0.0_f32 {
            clamp_f32((basal_u_hr * icr_g_u) / REF_ADULT_CARB_RATE_G_HR, min_rho, max_rho)
        } else {
            clamp_f32(sqrt_f32(rho_ins), min_rho, max_rho)
        };
        let rho = [rho_ins, rho_ins, rho_carb, rho_carb];
        let mut s2 = [0.0_f32; 4];
        let mut k = 0usize;
        while k < 4 {
            s2[k] = rho[k] * rho[k] * base.s2[k];
            k += 1;
        }
        Self { s2 }
    }
}

#[inline(always)]
fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

#[inline(always)]
fn clamp_f32(x: f32, lo: f32, hi: f32) -> f32 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[inline]
fn sqrt_f32(x: f32) -> f32 {
    if x <= 0.0_f32 {
        return 0.0_f32;
    }
    let mut y = f32::from_bits((x.to_bits() >> 1) + 0x1FC0_0000);
    y = 0.5_f32 * (y + x / y);
    y = 0.5_f32 * (y + x / y);
    y = 0.5_f32 * (y + x / y);
    y = 0.5_f32 * (y + x / y);
    y
}

#[inline]
fn tanh_pos_f32(x: f32) -> f32 {
    // x >= 0: tanh(x) = (1 - exp(-2x)) / (1 + exp(-2x))
    let e2 = micro_c12_std::exp_f32(-2.0_f32 * clamp_f32(x, 0.0, 20.0));
    (1.0_f32 - e2) / (1.0_f32 + e2)
}

#[inline]
fn smooth_c1_knee_f32(z: f32) -> f32 {
    let az = abs_f32(z);
    if az <= KNEE_Z {
        z
    } else {
        let sat = KNEE_Z + KNEE_SPAN * tanh_pos_f32((az - KNEE_Z) / KNEE_SPAN);
        if z >= 0.0_f32 { sat } else { -sat }
    }
}

/// Causally standardize a physical `[cgm, iob, ins_act, cob, carb_ra, sin, cos]` window with custom `[min_rho, max_rho]`.
pub fn standardize_window_tdd_adaptive_bounded(
    state: &mut TddExoState,
    raw_window: &[[f32; 7]; 12],
    min_rho: f32,
    max_rho: f32,
) -> ([[f32; 7]; 12], [f32; 4]) {
    let lo_rho = if min_rho.is_finite() && min_rho >= 0.05_f32 { min_rho } else { DEFAULT_MIN_RHO };
    let hi_rho = if max_rho.is_finite() && max_rho >= lo_rho { max_rho } else { MAX_RHO };
    let mut rho = [1.0_f32; 4];
    for k in 0..4 {
        let mu = micro_c12_std::EXO_MEAN[k];
        let sd = micro_c12_std::EXO_STD[k];
        let s2_0 = mu * mu + sd * sd;
        if !state.s2[k].is_finite() || state.s2[k] <= 0.0_f32 {
            state.s2[k] = s2_0;
        }
        let num = if state.s2[k] > 1.0e-12_f32 { state.s2[k] } else { 1.0e-12_f32 };
        rho[k] = clamp_f32(sqrt_f32(num / s2_0), lo_rho, hi_rho);
    }

    let mut last_g = 120.0_f32;
    for t in 0..12 {
        let gv = raw_window[t][0];
        if gv.is_finite() && (20.0_f32..=600.0_f32).contains(&gv) {
            last_g = gv;
            break;
        }
    }

    let mut std_win = [[0.0_f32; 7]; 12];
    let mut last_x_dose = [0.0_f32; 4];
    for t in 0..12 {
        let gv = raw_window[t][0];
        let gc = if gv.is_finite() && (20.0_f32..=600.0_f32).contains(&gv) {
            last_g = gv;
            gv
        } else {
            last_g
        };
        std_win[t][0] = gc;
        for k in 0..4 {
            let xv_raw = raw_window[t][1 + k];
            let xv = if xv_raw.is_finite() { clamp_f32(xv_raw, -50.0_f32, 5000.0_f32) } else { 0.0_f32 };
            if t == 11 {
                last_x_dose[k] = xv;
            }
            let mu_eff = rho[k] * micro_c12_std::EXO_MEAN[k];
            let sd_eff = rho[k] * micro_c12_std::EXO_STD[k];
            std_win[t][1 + k] = smooth_c1_knee_f32((xv - mu_eff) / sd_eff);
        }
        let sin_v = if raw_window[t][5].is_finite() { clamp_f32(raw_window[t][5], -1.0_f32, 1.0_f32) } else { 0.0_f32 };
        let cos_v = if raw_window[t][6].is_finite() { clamp_f32(raw_window[t][6], -1.0_f32, 1.0_f32) } else { 1.0_f32 };
        std_win[t][5] = (sin_v - micro_c12_std::EXO_MEAN[4]) / micro_c12_std::EXO_STD[4];
        std_win[t][6] = (cos_v - micro_c12_std::EXO_MEAN[5]) / micro_c12_std::EXO_STD[5];
    }

    for k in 0..4 {
        let xk = last_x_dose[k];
        state.s2[k] = (1.0_f32 - EMA_ETA) * state.s2[k] + EMA_ETA * (xk * xk);
    }
    (std_win, rho)
}

/// Causally standardize a physical `[cgm, iob, ins_act, cob, carb_ra, sin, cos]` window and advance `state` (`min_rho = 1.0`).
pub fn standardize_window_tdd_adaptive(
    state: &mut TddExoState,
    raw_window: &[[f32; 7]; 12],
) -> ([[f32; 7]; 12], [f32; 4]) {
    standardize_window_tdd_adaptive_bounded(state, raw_window, DEFAULT_MIN_RHO, MAX_RHO)
}

/// Full Generation v2/v3 single-tick MCU inference with configurable `[min_rho, max_rho]` and `GateMode`.
pub fn predict_v2_physical_window_with_mode(
    tdd_state: &mut TddExoState,
    raw_window: &[[f32; 7]; 12],
    min_rho: f32,
    max_rho: f32,
    gate_mode: physics_gate_hybrid::GateMode,
) -> (micro_c12_std::McuForecast, physics_gate_hybrid::GateDiagnostics, [f32; 4]) {
    let (std_win, rho) = standardize_window_tdd_adaptive_bounded(tdd_state, raw_window, min_rho, max_rho);

    // Evaluate gate using sanitized CGM `std_win[t][0]` and TDD-normalized `z_iact = std_win[11][2]`
    let mut gate_phys_in = std_win;
    gate_phys_in[11][2] =
        micro_c12_std::EXO_MEAN[1] + std_win[11][2] * micro_c12_std::EXO_STD[1];
    let diag = physics_gate_hybrid::compute_gate_physical_with_mode(&gate_phys_in, gate_mode);

    let fc_clean = micro_c12_std::predict_standardized_window(&std_win);
    if !diag.fault_branch_executed {
        return (fc_clean, diag, rho);
    }

    let fc_fault = nano_c8_fault_kd::predict_standardized_window(&std_win);
    let g = diag.gate;
    let wc = 1.0_f32 - g;
    let mut out = micro_c12_std::McuForecast::default();
    for h in 0..4 {
        let q05 = wc * fc_clean.quantiles_mgdl[h][0] + g * fc_fault.quantiles_mgdl[h][0];
        let q50 = wc * fc_clean.quantiles_mgdl[h][1] + g * fc_fault.quantiles_mgdl[h][1];
        let q95 = wc * fc_clean.quantiles_mgdl[h][2] + g * fc_fault.quantiles_mgdl[h][2];
        out.quantiles_mgdl[h] = [q05, q50, q95];
        out.median_mgdl[h] = q50;
        out.pi90_lower_mgdl[h] = wc * fc_clean.pi90_lower_mgdl[h] + g * fc_fault.pi90_lower_mgdl[h];
        out.pi90_upper_mgdl[h] = wc * fc_clean.pi90_upper_mgdl[h] + g * fc_fault.pi90_upper_mgdl[h];
        out.hypo_prob[h] = micro_c12_std::hypo_prob_from_3q(q05, q50, q95, 70.0);
    }
    (out, diag, rho)
}

/// Full Generation v2 single-tick MCU inference with configurable `[min_rho, max_rho]` (e.g. `PEDIATRIC_MIN_RHO = 0.40`).
pub fn predict_v2_physical_window_bounded(
    tdd_state: &mut TddExoState,
    raw_window: &[[f32; 7]; 12],
    min_rho: f32,
    max_rho: f32,
) -> (micro_c12_std::McuForecast, physics_gate_hybrid::GateDiagnostics, [f32; 4]) {
    predict_v2_physical_window_with_mode(
        tdd_state,
        raw_window,
        min_rho,
        max_rho,
        physics_gate_hybrid::GateMode::V2,
    )
}

/// Full Generation v2 single-tick MCU inference (`16 B` TDD SRAM + `3,196 B` lazy gated INT8 ROM, default `min_rho = 1.0`).
pub fn predict_v2_physical_window(
    tdd_state: &mut TddExoState,
    raw_window: &[[f32; 7]; 12],
) -> (micro_c12_std::McuForecast, physics_gate_hybrid::GateDiagnostics, [f32; 4]) {
    predict_v2_physical_window_bounded(tdd_state, raw_window, DEFAULT_MIN_RHO, MAX_RHO)
}
