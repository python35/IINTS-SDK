#![no_std]
//! Zero-Dependency `#![no_std]` INT8 Multi-Horizon PK/PD Glucose Forecasting Crate (`iints-mcu-glucose-int8`).
//!
//! Contains two sensor-fault-hardened models distilled on real retrospective **OhioT1DM** (`N=12`,
//! `is_synthetic=false`, strictly pre-clinical `CLINICAL_USE = false`, `MEDICAL_DEVICE = false`):
//! - [`micro_c12_fault_kd`]: `1,484` parameters (`1,964` bytes INT8 ROM, `< 1.8 KiB` stack SRAM)
//! - [`nano_c8_fault_kd`]: `868` parameters (`1,216` bytes INT8 ROM, `< 1.3 KiB` stack SRAM)
//!
//! Suitable for Cortex-M4F / Cortex-M33 (`nRF52840`, `STM32L4/U5`), `ESP32-S3`, and RISC-V MCUs
//! without `std`, without `alloc` (zero heap), and without external crates.

pub mod micro_c12_fault_kd;
pub mod micro_c12_std;
pub mod nano_c8_fault_kd;
pub mod online_quarantined_v2;
pub mod symbolic_physio_shield;
pub mod tdd_adaptive_v2;

#[path = "../bench_stm32_nrf52/rust_cortexm_dwt_bench.rs"]
pub mod bench_stm32_nrf52;

/// Zero-Lookahead Causal Physics-Innovation Gate + Lazy Clean/Fault INT8 Router (`3,196` bytes ROM).
///
/// Routes between `micro_c12_std` (`1,964 B`, optimal clean accuracy) and `nano_c8_fault_kd`
/// (`1,216 B`, sensor-fault-hardened), executing the fault branch **only** when the causal
/// biophysical/kinematic gate `g_phys > 0` (`< 2%` of clean real OhioT1DM windows).
pub mod physics_gate_hybrid {
    use super::{micro_c12_std, nano_c8_fault_kd};

    pub const CLINICAL_USE: bool = false;
    pub const MEDICAL_DEVICE: bool = false;
    pub const MODEL_ID: &str = "iints-physics-gated-micro-nano-int8";
    pub const N_PARAMETERS: usize = micro_c12_std::N_PARAMETERS + nano_c8_fault_kd::N_PARAMETERS;
    pub const TOTAL_INT8_ROM_BYTES: usize =
        micro_c12_std::TOTAL_INT8_ROM_BYTES + nano_c8_fault_kd::TOTAL_INT8_ROM_BYTES + 16;

    /// Round 9 `val_tune`-calibrated roughness threshold (`mg/dL` 2nd-difference RMS) + physiological PISA floor.
    pub const ROUGHNESS_TAU: f32 = 17.343_587_f32;
    pub const ROUGHNESS_SPAN: f32 = 4.5_f32;
    pub const PISA_TAU: f32 = 19.5_f32;
    pub const PISA_SPAN: f32 = 6.0_f32;
    pub const EVOLVED_V3_PISA_TAU: f32 = 14.0_f32;
    pub const EVOLVED_V3_PISA_SPAN: f32 = 5.0115_f32;

    #[repr(u8)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum GateMode {
        V2 = 0,
        EvolvedV3 = 1,
    }

    #[derive(Clone, Copy, Debug, Default)]
    pub struct GateDiagnostics {
        pub gate: f32,
        pub s_flat: f32,
        pub s_rough: f32,
        pub s_pisa: f32,
        pub fault_branch_executed: bool,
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
    fn sqrt_nostd_f32(x: f32) -> f32 {
        if x <= 0.0_f32 {
            return 0.0_f32;
        }
        let mut y = f32::from_bits((x.to_bits() >> 1) + 0x1FC0_0000);
        y = 0.5_f32 * (y + x / y);
        y = 0.5_f32 * (y + x / y);
        y = 0.5_f32 * (y + x / y);
        y
    }

    /// Evaluate zero-lookahead anomaly gate on unstandardized physical channels `[cgm, iob, ins_act, ...]`.
    pub fn compute_gate_physical(raw_window: &[[f32; 7]; 12]) -> GateDiagnostics {
        compute_gate_physical_with_mode(raw_window, GateMode::V2)
    }

    /// Evaluate zero-lookahead anomaly gate with explicit `GateMode` (`V2` or AlphaEvolve `EvolvedV3`).
    pub fn compute_gate_physical_with_mode(
        raw_window: &[[f32; 7]; 12],
        mode: GateMode,
    ) -> GateDiagnostics {
        // 1. Trailing packet-freeze / LOCF flatline count
        let mut k_zero = 0usize;
        for step_back in (0..11).rev() {
            if abs_f32(raw_window[step_back + 1][0] - raw_window[step_back][0]) < 0.05_f32 {
                k_zero += 1;
            } else {
                break;
            }
        }
        let mut g_min = raw_window[0][0];
        let mut g_max = raw_window[0][0];
        for t in 1..10 {
            let v = raw_window[t][0];
            if v < g_min {
                g_min = v;
            }
            if v > g_max {
                g_max = v;
            }
        }
        let pre_span = g_max - g_min;
        let s_flat = if k_zero >= 5 || (k_zero >= 3 && pre_span >= 6.0_f32) {
            1.0_f32
        } else {
            0.0_f32
        };

        // 2. Second-difference diffusion roughness (`RMS(\Delta^2 G)`)
        let mut sum_sq = 0.0_f32;
        for t in 2..12 {
            let d2 = raw_window[t][0] - 2.0_f32 * raw_window[t - 1][0] + raw_window[t - 2][0];
            sum_sq += d2 * d2;
        }
        let rms_acc = sqrt_nostd_f32(sum_sq * 0.1_f32);
        let s_rough = clamp_f32((rms_acc - ROUGHNESS_TAU) / ROUGHNESS_SPAN, 0.0, 1.0);

        // 3. Insulin-inconsistent sudden compression drop (`PISA` signature)
        let drop_recent = raw_window[11][0] - raw_window[7][0];
        let slope_prior = raw_window[7][0] - raw_window[3][0];
        let z_iact = (raw_window[11][2] - micro_c12_std::EXO_MEAN[1]) / micro_c12_std::EXO_STD[1];
        let pos_iact = if z_iact > 0.0_f32 { z_iact } else { 0.0_f32 };
        let pisa_raw = if drop_recent < -12.0_f32 {
            let cand = -drop_recent + 0.60_f32 * slope_prior - 5.5_f32 * pos_iact;
            if cand > 0.0_f32 { cand } else { 0.0_f32 }
        } else {
            0.0_f32
        };
        let s_pisa = match mode {
            GateMode::V2 => clamp_f32((pisa_raw - PISA_TAU) / PISA_SPAN, 0.0, 1.0),
            GateMode::EvolvedV3 => {
                let step_cliff = -(raw_window[11][0] - raw_window[10][0]);
                let boost_term = if step_cliff > 11.0_f32 && pos_iact < 1.0_f32 {
                    let b = 1.2104_f32 * step_cliff - 3.5_f32 * pos_iact;
                    if b > 0.0_f32 { b } else { 0.0_f32 }
                } else {
                    0.0_f32
                };
                let pisa_boost = if boost_term > pisa_raw { boost_term } else { pisa_raw };
                clamp_f32((pisa_boost - EVOLVED_V3_PISA_TAU) / EVOLVED_V3_PISA_SPAN, 0.0, 1.0)
            }
        };

        let mut gate = s_flat;
        if s_rough > gate {
            gate = s_rough;
        }
        if s_pisa > gate {
            gate = s_pisa;
        }

        GateDiagnostics {
            gate,
            s_flat,
            s_rough,
            s_pisa,
            fault_branch_executed: gate > 1.0e-5_f32,
        }
    }

    /// Lazy physics-gated INT8 inference: skips `nano_c8_fault_kd` completely when `gate == 0`.
    pub fn predict_physical_window(
        raw_window: &[[f32; 7]; 12],
    ) -> (micro_c12_std::McuForecast, GateDiagnostics) {
        let diag = compute_gate_physical(raw_window);
        let fc_clean = micro_c12_std::predict_physical_window(raw_window);
        if !diag.fault_branch_executed {
            return (fc_clean, diag);
        }
        let fc_fault = nano_c8_fault_kd::predict_physical_window(raw_window);
        let g = diag.gate;
        let wc = 1.0_f32 - g;
        let mut out = micro_c12_std::McuForecast::default();
        for h in 0..4 {
            let q05 = wc * fc_clean.quantiles_mgdl[h][0] + g * fc_fault.quantiles_mgdl[h][0];
            let q50 = wc * fc_clean.quantiles_mgdl[h][1] + g * fc_fault.quantiles_mgdl[h][1];
            let q95 = wc * fc_clean.quantiles_mgdl[h][2] + g * fc_fault.quantiles_mgdl[h][2];
            out.quantiles_mgdl[h] = [q05, q50, q95];
            out.median_mgdl[h] = q50;
            out.pi90_lower_mgdl[h] =
                wc * fc_clean.pi90_lower_mgdl[h] + g * fc_fault.pi90_lower_mgdl[h];
            out.pi90_upper_mgdl[h] =
                wc * fc_clean.pi90_upper_mgdl[h] + g * fc_fault.pi90_upper_mgdl[h];
            out.hypo_prob[h] = micro_c12_std::hypo_prob_from_3q(q05, q50, q95, 70.0);
        }
        (out, diag)
    }
}

/// C-ABI bare-metal entrypoints (`libiints_mcu_glucose_int8.a`) for STM32CubeIDE / Zephyr / nRF Connect / ESP-IDF.
pub mod c_abi {
    use crate::{
        bench_stm32_nrf52, micro_c12_std, online_quarantined_v2, physics_gate_hybrid,
        tdd_adaptive_v2,
    };

    #[no_mangle]
    pub extern "C" fn iints_rust_v2_static_predict(
        tdd_state: &mut tdd_adaptive_v2::TddExoState,
        raw_window: &[[f32; 7]; 12],
        min_rho: f32,
        out_forecast: &mut micro_c12_std::McuForecast,
    ) -> f32 {
        let (fc, diag, _rho) = tdd_adaptive_v2::predict_v2_physical_window_bounded(
            tdd_state,
            raw_window,
            min_rho,
            tdd_adaptive_v2::MAX_RHO,
        );
        *out_forecast = fc;
        diag.gate
    }

    #[no_mangle]
    pub extern "C" fn iints_rust_v2_online_init_pediatric(
        state: &mut online_quarantined_v2::OnlineQuarantinedState,
        basal_u_hr: f32,
        icr_g_u: f32,
        min_rho: f32,
    ) {
        *state = online_quarantined_v2::OnlineQuarantinedState::from_basal_prior(
            basal_u_hr,
            icr_g_u,
            min_rho,
            tdd_adaptive_v2::MAX_RHO,
        );
    }

    #[no_mangle]
    pub extern "C" fn iints_rust_v2_online_step(
        state: &mut online_quarantined_v2::OnlineQuarantinedState,
        current_sec: u32,
        raw_window: &[[f32; 7]; 12],
        min_rho: f32,
        out_forecast: &mut micro_c12_std::McuForecast,
        out_diag: &mut physics_gate_hybrid::GateDiagnostics,
    ) {
        let (fc, diag, _rho) = state.step_physical_window_bounded(
            current_sec,
            raw_window,
            min_rho,
            tdd_adaptive_v2::MAX_RHO,
        );
        *out_forecast = fc;
        *out_diag = diag;
    }

    #[no_mangle]
    pub extern "C" fn iints_rust_v3_evolved_static_predict(
        tdd_state: &mut tdd_adaptive_v2::TddExoState,
        raw_window: &[[f32; 7]; 12],
        min_rho: f32,
        out_forecast: &mut micro_c12_std::McuForecast,
    ) -> f32 {
        let (fc, diag, _rho) = tdd_adaptive_v2::predict_v2_physical_window_with_mode(
            tdd_state,
            raw_window,
            min_rho,
            tdd_adaptive_v2::MAX_RHO,
            physics_gate_hybrid::GateMode::EvolvedV3,
        );
        *out_forecast = fc;
        diag.gate
    }

    #[no_mangle]
    pub extern "C" fn iints_rust_bench_v2_online_dwt(
        min_rho: f32,
    ) -> bench_stm32_nrf52::HardwareBenchReport {
        bench_stm32_nrf52::benchmark_v2_online_quarantined_on_board(min_rho)
    }
}

#[cfg(test)]
mod tests {
    use super::{physics_gate_hybrid, tdd_adaptive_v2};

    #[test]
    fn test_toddler_pedap_min_rho_basal_prior() {
        let st = tdd_adaptive_v2::TddExoState::from_basal_prior(
            0.18_f32,
            24.0_f32,
            tdd_adaptive_v2::TODDLER_PEDAP_MIN_RHO,
            tdd_adaptive_v2::MAX_RHO,
        );
        let mut st_mut = st;
        let win = [[125.0_f32, 0.10, 0.001, 0.0, 0.0, 0.0, 1.0]; 12];
        let (_std_win, rho) = tdd_adaptive_v2::standardize_window_tdd_adaptive_bounded(
            &mut st_mut,
            &win,
            tdd_adaptive_v2::TODDLER_PEDAP_MIN_RHO,
            tdd_adaptive_v2::MAX_RHO,
        );
        // 0.18 / 0.85 = 0.21176 >= 0.15 toddler floor (would have been clamped to 1.0 or 0.40 previously!)
        assert!(rho[0] > 0.20_f32 && rho[0] < 0.23_f32);
    }

    #[test]
    fn test_evolved_v3_gate_catches_single_step_pisa_onset() {
        let mut win = [[118.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]; 12];
        // Set ins_act physical equal to EXO_MEAN[1] so z_iact == 0.0 (exact match to standardized z_iact = 0)
        for row in win.iter_mut() {
            row[2] = super::micro_c12_std::EXO_MEAN[1];
        }
        win[11][0] = 102.0_f32; // -16 mg/dL single-step compression onset cliff
        let d_v2 = physics_gate_hybrid::compute_gate_physical_with_mode(
            &win,
            physics_gate_hybrid::GateMode::V2,
        );
        let d_v3 = physics_gate_hybrid::compute_gate_physical_with_mode(
            &win,
            physics_gate_hybrid::GateMode::EvolvedV3,
        );
        assert!(d_v2.gate < 0.10_f32);
        assert!(d_v3.gate > 0.50_f32);
    }

    #[test]
    fn test_nostd_v3_nan_inf_immunity() {
        let mut st = tdd_adaptive_v2::TddExoState::default();
        let mut win = [[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, 0.0, 0.0, 1.0]; 12];
        win[0][0] = 115.0_f32;
        let (fc, diag, rho) = tdd_adaptive_v2::predict_v2_physical_window_with_mode(
            &mut st,
            &win,
            tdd_adaptive_v2::TODDLER_PEDAP_MIN_RHO,
            tdd_adaptive_v2::MAX_RHO,
            physics_gate_hybrid::GateMode::EvolvedV3,
        );
        assert!(diag.gate.is_finite());
        assert!(rho[0].is_finite());
        for h in 0..4 {
            assert!(fc.median_mgdl[h].is_finite());
        }
    }
}

#[cfg(all(target_os = "none", not(test)))]
#[panic_handler]
fn iints_baremetal_panic(_info: &core::panic::PanicInfo) -> ! {
    loop {
        core::hint::spin_loop();
    }
}
