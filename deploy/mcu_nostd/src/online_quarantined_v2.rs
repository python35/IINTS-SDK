//! Zero-Heap `#![no_std]` Fault-Quarantined Online Head & Robbins-Monro CQR Adapter (`online_quarantined_v2`).
//!
//! Completes the full embedded Generation `v2` stack on bare-metal `ARM Cortex-M4F / M33`:
//! - Frozen `INT8` TCN trunks stay in read-only Flash (`3,196` bytes total for `Micro-C12 Std` + `Nano-C8 Fault-KD` + gate).
//! - Persistent per-patient mutable model state in SRAM (`OnlineQuarantinedState`):
//!   - `TddExoState` (`16` bytes: `4 x f32` causal second-moment EMAs)
//!   - Mutable `12 x 24` linear readout head + `12` biases + `8` CQR offsets (`1,232` bytes)
//!   - Unified `20`-slot maturation ring buffer (`100 min` @ `5 min` cadence, covering all 4 horizons
//!     `+15, +30, +60, +90 min` from a single shared `24`-float feature vector per tick = `2,880` bytes)
//!   - Zero `alloc`, zero `malloc`, zero `std`, `#[repr(C)]` deterministic memory layout!
//! - **Safety & Causality Guarantees (`CLINICAL_USE = false`, `MEDICAL_DEVICE = false`)**:
//!   1. Maturation updates fire **strictly causally** (`slot.origin_sec + h_sec <= current_sec`).
//!   2. Updates use **observed sensor glucose** (`g_obs_now`) ONLY and are **quarantined** whenever
//!      either the origin tick (`slot.gate_origin >= 0.25`) or the maturation tick (`diag_now.gate >= 0.25`)
//!      exhibits a biophysical/kinematic sensor fault (e.g. nocturnal PISA plunge or packet freeze).

#![allow(clippy::needless_range_loop)]

use crate::{micro_c12_std, nano_c8_fault_kd, physics_gate_hybrid, tdd_adaptive_v2};

pub const CLINICAL_USE: bool = false;
pub const MEDICAL_DEVICE: bool = false;
pub const MODEL_ID: &str = "iints-v2-online-quarantined-int8-mcu";

pub const FEAT_DIM: usize = 2 * micro_c12_std::TCN_CHANNELS; // 24
pub const HEAD_ROWS: usize = 3 * micro_c12_std::N_HORIZONS;  // 12
pub const RING_CAP: usize = 20;                              // 100 min @ 5-min ticks (>= 90m max horizon)

pub const HEAD_LR: f32 = 0.0035_f32;
pub const ANCHOR_MU: f32 = 0.08_f32;
pub const CQR_STEP_MGDL: f32 = 0.40_f32;
pub const QUARANTINE_GATE_THR: f32 = 0.25_f32;
pub const ALPHA_LO_STAR: f32 = 0.025_f32; // 0.25 * 0.10
pub const ALPHA_HI_STAR: f32 = 0.075_f32; // 0.75 * 0.10
pub const PINBALL_KAPPA: f32 = 0.02_f32;

const TAUS: [f32; 3] = [0.05_f32, 0.50_f32, 0.95_f32];
// _MINI_LEVEL_WEIGHTS = [1.35, 1.50, 1.00]; normalized by mean(1.2833333) * 3.0 = 3.85
const LEVEL_W_DIV3: [f32; 3] = [0.350_649_36_f32, 0.389_610_40_f32, 0.259_740_26_f32];
const HORIZON_SECONDS: [u32; 4] = [900, 1800, 3600, 5400];
const MATCH_TOL_SECONDS: u32 = 90;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MaturationSlot {
    pub origin_sec: u32,
    pub g_origin: f32,
    pub gate_origin: f32,
    pub feat: [f32; FEAT_DIM],
    pub pred_lo: [f32; 4],
    pub pred_hi: [f32; 4],
    pub matured_mask: u8,
    pub occupied: u8,
    pub _pad: [u8; 2],
}

impl Default for MaturationSlot {
    fn default() -> Self {
        Self {
            origin_sec: 0,
            g_origin: 120.0,
            gate_origin: 0.0,
            feat: [0.0; FEAT_DIM],
            pred_lo: [90.0; 4],
            pred_hi: [160.0; 4],
            matured_mask: 0,
            occupied: 0,
            _pad: [0; 2],
        }
    }
}

/// Complete zero-heap persistent per-patient online state (`1,232 B` head/CQR + `16 B` TDD + `2,880 B` ring).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct OnlineQuarantinedState {
    pub tdd: tdd_adaptive_v2::TddExoState,
    pub w_cur: [[f32; FEAT_DIM]; HEAD_ROWS],
    pub b_cur: [f32; HEAD_ROWS],
    pub cqr_lo: [f32; 4],
    pub cqr_hi: [f32; 4],
    pub ring: [MaturationSlot; RING_CAP],
    pub ring_write_idx: u32,
    pub updates_applied: u32,
    pub fault_updates_quarantined: u32,
}

impl Default for OnlineQuarantinedState {
    fn default() -> Self {
        Self::new()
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

#[inline(always)]
fn min_f32(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

#[inline(always)]
fn relu_f32(x: f32) -> f32 {
    if x > 0.0 { x } else { 0.0 }
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    let ax = abs_f32(x);
    micro_c12_std::ln_f32(1.0_f32 + micro_c12_std::exp_f32(-ax)) + if x > 0.0_f32 { x } else { 0.0_f32 }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0_f32 {
        1.0_f32 / (1.0_f32 + micro_c12_std::exp_f32(-x))
    } else {
        let ez = micro_c12_std::exp_f32(x);
        ez / (1.0_f32 + ez)
    }
}

fn pw_conv1d_int8(
    x: &[f32],
    c_in: usize,
    c_out: usize,
    w_q: &[i8],
    w_s: &[f32],
    b: &[f32],
    apply_relu: bool,
    out: &mut [f32],
) {
    let l_len = micro_c12_std::INPUT_LEN;
    for co in 0..c_out {
        let w_off = co * c_in;
        let sc = w_s[co];
        let bc = b[co];
        for t in 0..l_len {
            let mut acc = 0.0_f32;
            for ci in 0..c_in {
                acc += x[ci * l_len + t] * (w_q[w_off + ci] as f32);
            }
            let v = acc * sc + bc;
            out[co * l_len + t] = if apply_relu { relu_f32(v) } else { v };
        }
    }
}

fn dw_causal_conv1d_int8(
    x: &[f32],
    w_q: &[i8],
    w_s: &[f32],
    b: &[f32],
    dilation: usize,
    out: &mut [f32],
) {
    let ch = micro_c12_std::TCN_CHANNELS;
    let ks = micro_c12_std::KERNEL_SIZE;
    let l_len = micro_c12_std::INPUT_LEN;
    for c in 0..ch {
        let wc_off = c * ks;
        let sc = w_s[c];
        let bc = b[c];
        for t in 0..l_len {
            let mut acc = 0.0_f32;
            for k in 0..ks {
                let lag = (ks - 1 - k) * dilation;
                if t >= lag {
                    acc += x[c * l_len + (t - lag)] * (w_q[wc_off + k] as f32);
                }
            }
            out[c * l_len + t] = acc * sc + bc;
        }
    }
}

fn se_gate_int8(
    h_pre: &[f32],
    w1_q: &[i8], s1: &[f32], b1: &[f32],
    w2_q: &[i8], s2: &[f32], b2: &[f32],
    h_out: &mut [f32],
) {
    let ch = micro_c12_std::TCN_CHANNELS;
    let se_m = micro_c12_std::SE_MID;
    let l_len = micro_c12_std::INPUT_LEN;
    let mut gap = [0.0_f32; micro_c12_std::TCN_CHANNELS];
    let mut mid = [0.0_f32; micro_c12_std::SE_MID];
    let inv_len = 1.0_f32 / (l_len as f32);
    for c in 0..ch {
        let mut s = 0.0_f32;
        for t in 0..l_len {
            s += h_pre[c * l_len + t];
        }
        gap[c] = s * inv_len;
    }
    for m in 0..se_m {
        let mut acc = 0.0_f32;
        let off = m * ch;
        for c in 0..ch {
            acc += gap[c] * (w1_q[off + c] as f32);
        }
        mid[m] = relu_f32(acc * s1[m] + b1[m]);
    }
    for c in 0..ch {
        let mut acc = 0.0_f32;
        let off = c * se_m;
        for m in 0..se_m {
            acc += mid[m] * (w2_q[off + m] as f32);
        }
        let gate = sigmoid_f32(acc * s2[c] + b2[c]);
        for t in 0..l_len {
            h_out[c * l_len + t] = h_pre[c * l_len + t] * gate;
        }
    }
}

/// Extract the frozen `24`-float dual-scale `Micro-C12 Std INT8` trunk readout feature vector in stack SRAM.
pub fn extract_micro_c12_std_trunk_features(window: &[[f32; 7]; 12]) -> [f32; FEAT_DIM] {
    use micro_c12_std::*;
    let mut z = [0.0_f32; FEAT_CHANNELS * INPUT_LEN];
    let mut h0 = [0.0_f32; TCN_CHANNELS * INPUT_LEN];
    let mut ua = [0.0_f32; TCN_CHANNELS * INPUT_LEN];
    let mut ub = [0.0_f32; TCN_CHANNELS * INPUT_LEN];
    let mut h1 = [0.0_f32; TCN_CHANNELS * INPUT_LEN];
    let mut h2 = [0.0_f32; TCN_CHANNELS * INPUT_LEN];
    let mut feat = [0.0_f32; FEAT_DIM];

    const MEAN_G: f32 = 1.57495598e+02_f32;
    const STD_G: f32 = 6.01484770e+01_f32;
    const S_STEP: f32 = 5.69534318e+00_f32;

    for t in 0..INPUT_LEN {
        let gt = window[t][0];
        let gc = clamp_f32(gt, 20.0, 600.0);
        let v1 = if t >= 1 { (gt - window[t - 1][0]) / S_STEP } else { 0.0 };
        let v3 = if t >= 3 { (gt - window[t - 3][0]) / (3.0 * S_STEP) } else { 0.0 };
        let acc = if t >= 2 { (gt - 2.0 * window[t - 1][0] + window[t - 2][0]) / S_STEP } else { 0.0 };
        let kov = 0.5_f32 * 1.50900000e+00_f32
            * (pow_pos_f32(ln_f32(gc), 1.08400000e+00_f32) - 5.38100000e+00_f32);

        z[0 * INPUT_LEN + t] = (gt - MEAN_G) / STD_G;
        z[1 * INPUT_LEN + t] = v1;
        z[2 * INPUT_LEN + t] = v3;
        z[3 * INPUT_LEN + t] = acc;
        z[4 * INPUT_LEN + t] = kov;
        for e in 0..N_EXOGENOUS {
            z[(5 + e) * INPUT_LEN + t] = window[t][1 + e];
        }
    }

    pw_conv1d_int8(&z, FEAT_CHANNELS, TCN_CHANNELS, &STEM_W_Q, &STEM_S, &STEM_B, true, &mut h0);
    dw_causal_conv1d_int8(&h0, &B1_DW1_W_Q, &B1_DW1_S, &B1_DW1_B, DILATION_B1, &mut ua);
    pw_conv1d_int8(&ua, TCN_CHANNELS, TCN_CHANNELS, &B1_PW1_W_Q, &B1_PW1_S, &B1_PW1_B, true, &mut ub);
    dw_causal_conv1d_int8(&ub, &B1_DW2_W_Q, &B1_DW2_S, &B1_DW2_B, DILATION_B1, &mut ua);
    pw_conv1d_int8(&ua, TCN_CHANNELS, TCN_CHANNELS, &B1_PW2_W_Q, &B1_PW2_S, &B1_PW2_B, false, &mut ub);
    for i in 0..(TCN_CHANNELS * INPUT_LEN) {
        ua[i] = relu_f32(ub[i] + h0[i]);
    }
    se_gate_int8(&ua, &SE1_1_W_Q, &SE1_1_S, &SE1_1_B, &SE1_2_W_Q, &SE1_2_S, &SE1_2_B, &mut h1);

    dw_causal_conv1d_int8(&h1, &B2_DW1_W_Q, &B2_DW1_S, &B2_DW1_B, DILATION_B2, &mut ua);
    pw_conv1d_int8(&ua, TCN_CHANNELS, TCN_CHANNELS, &B2_PW1_W_Q, &B2_PW1_S, &B2_PW1_B, true, &mut ub);
    dw_causal_conv1d_int8(&ub, &B2_DW2_W_Q, &B2_DW2_S, &B2_DW2_B, DILATION_B2, &mut ua);
    pw_conv1d_int8(&ua, TCN_CHANNELS, TCN_CHANNELS, &B2_PW2_W_Q, &B2_PW2_S, &B2_PW2_B, false, &mut ub);
    for i in 0..(TCN_CHANNELS * INPUT_LEN) {
        ua[i] = relu_f32(ub[i] + h1[i]);
    }
    se_gate_int8(&ua, &SE2_1_W_Q, &SE2_1_S, &SE2_1_B, &SE2_2_W_Q, &SE2_2_S, &SE2_2_B, &mut h2);

    for c in 0..TCN_CHANNELS {
        feat[c] = h1[c * INPUT_LEN + (INPUT_LEN - 1)];
        feat[TCN_CHANNELS + c] = h2[c * INPUT_LEN + (INPUT_LEN - 1)];
    }
    feat
}

#[inline]
fn w0_val(row: usize, col: usize) -> f32 {
    (micro_c12_std::HEAD_W_Q[row * FEAT_DIM + col] as f32) * micro_c12_std::HEAD_S[row]
}

impl OnlineQuarantinedState {
    pub fn new() -> Self {
        let mut w_cur = [[0.0_f32; FEAT_DIM]; HEAD_ROWS];
        let mut b_cur = [0.0_f32; HEAD_ROWS];
        for r in 0..HEAD_ROWS {
            b_cur[r] = micro_c12_std::HEAD_B[r];
            for c in 0..FEAT_DIM {
                w_cur[r][c] = w0_val(r, c);
            }
        }
        Self {
            tdd: tdd_adaptive_v2::TddExoState::default(),
            w_cur,
            b_cur,
            cqr_lo: micro_c12_std::CQR_LO,
            cqr_hi: micro_c12_std::CQR_HI,
            ring: [MaturationSlot::default(); RING_CAP],
            ring_write_idx: 0,
            updates_applied: 0,
            fault_updates_quarantined: 0,
        }
    }

    /// Initialize `4,140 B` online quarantined state with observable `t=0` pump basal/ICR prior (`zero` extra SRAM).
    pub fn from_basal_prior(basal_u_hr: f32, icr_g_u: f32, min_rho: f32, max_rho: f32) -> Self {
        let mut s = Self::new();
        s.tdd = tdd_adaptive_v2::TddExoState::from_basal_prior(basal_u_hr, icr_g_u, min_rho, max_rho);
        s
    }

    /// Exact mutable adaptation parameter byte size (`12x24` weights + `12` biases + `8` CQR floats = `1,232` B).
    pub const fn mutable_head_and_cqr_bytes() -> usize {
        4 * (HEAD_ROWS * FEAT_DIM + HEAD_ROWS + 8)
    }

    /// Step one causal 5-min tick (`current_sec` monotonically increasing) with adult default `min_rho = 1.0`.
    pub fn step_physical_window(
        &mut self,
        current_sec: u32,
        raw_window: &[[f32; 7]; 12],
    ) -> (micro_c12_std::McuForecast, physics_gate_hybrid::GateDiagnostics, [f32; 4]) {
        self.step_physical_window_bounded(
            current_sec,
            raw_window,
            tdd_adaptive_v2::DEFAULT_MIN_RHO,
            tdd_adaptive_v2::MAX_RHO,
        )
    }

    /// Step one causal 5-min tick (`current_sec` monotonically increasing) with configurable `[min_rho, max_rho]`.
    pub fn step_physical_window_bounded(
        &mut self,
        current_sec: u32,
        raw_window: &[[f32; 7]; 12],
        min_rho: f32,
        max_rho: f32,
    ) -> (micro_c12_std::McuForecast, physics_gate_hybrid::GateDiagnostics, [f32; 4]) {
        let (std_win, rho) =
            tdd_adaptive_v2::standardize_window_tdd_adaptive_bounded(&mut self.tdd, raw_window, min_rho, max_rho);

        let mut gate_in = std_win;
        gate_in[11][2] = micro_c12_std::EXO_MEAN[1] + std_win[11][2] * micro_c12_std::EXO_STD[1];
        let diag = physics_gate_hybrid::compute_gate_physical(&gate_in);
        let raw_g_obs_valid = raw_window[11][0].is_finite() && (20.0_f32..=600.0_f32).contains(&raw_window[11][0]);
        let g_obs_now = std_win[11][0];
        let gate_now = if raw_g_obs_valid { diag.gate } else { 1.0_f32 };

        // 1. Strictly causal maturation across the 20-slot ring buffer (`origin_sec + h_sec <= current_sec`)
        for h_i in 0..4 {
            let h_sec = HORIZON_SECONDS[h_i];
            let bit = 1u8 << h_i;
            let dsc = micro_c12_std::DELTA_SCALES[h_i];

            for s_idx in 0..RING_CAP {
                if self.ring[s_idx].occupied == 0 || (self.ring[s_idx].matured_mask & bit) != 0 {
                    continue;
                }
                let tgt_sec = self.ring[s_idx].origin_sec.saturating_add(h_sec);
                if tgt_sec > current_sec {
                    continue;
                }
                // Mark this horizon as processed so it never fires twice
                self.ring[s_idx].matured_mask |= bit;

                // Only update if `current_sec` matches `tgt_sec` within 90s (`5-min` aligned maturation)
                if current_sec.saturating_sub(tgt_sec) > MATCH_TOL_SECONDS {
                    continue;
                }

                let gate_old = self.ring[s_idx].gate_origin;
                if gate_old >= QUARANTINE_GATE_THR || gate_now >= QUARANTINE_GATE_THR {
                    self.fault_updates_quarantined = self.fault_updates_quarantined.saturating_add(1);
                    continue;
                }

                let plo_old = self.ring[s_idx].pred_lo[h_i];
                let phi_old = self.ring[s_idx].pred_hi[h_i];
                let miss_lo = if g_obs_now < plo_old { 1.0_f32 } else { 0.0_f32 };
                let miss_hi = if g_obs_now > phi_old { 1.0_f32 } else { 0.0_f32 };
                self.cqr_lo[h_i] = clamp_f32(self.cqr_lo[h_i] + CQR_STEP_MGDL * (miss_lo - ALPHA_LO_STAR), -10.0, 55.0);
                self.cqr_hi[h_i] = clamp_f32(self.cqr_hi[h_i] + CQR_STEP_MGDL * (miss_hi - ALPHA_HI_STAR), -10.0, 75.0);

                let f_old = self.ring[s_idx].feat;
                let g_old = self.ring[s_idx].g_origin;
                let r_base = 3 * h_i;

                let mut raw3 = [0.0_f32; 3];
                for q in 0..3 {
                    let mut acc = self.b_cur[r_base + q];
                    for f in 0..FEAT_DIM {
                        acc += self.w_cur[r_base + q][f] * f_old[f];
                    }
                    raw3[q] = acc;
                }
                let u0 = raw3[0];
                let u1 = raw3[1];
                let u2 = raw3[2];
                let sp0 = softplus_f32(u0);
                let sp2 = softplus_f32(u2);
                let sig0 = sigmoid_f32(u0);
                let sig2 = sigmoid_f32(u2);

                let d_pred = [u1 - sp0 - 1.0e-3_f32, u1, u1 + sp2 + 1.0e-3_f32];
                let d_true = (g_obs_now - g_old) / dsc;

                let mut grad_d = [0.0_f32; 3];
                for q in 0..3 {
                    let err = d_true - d_pred[q];
                    let raw_g = if err >= 0.0_f32 {
                        -TAUS[q] * min_f32(1.0_f32, err / PINBALL_KAPPA)
                    } else {
                        (1.0_f32 - TAUS[q]) * min_f32(1.0_f32, -err / PINBALL_KAPPA)
                    };
                    grad_d[q] = raw_g * LEVEL_W_DIV3[q];
                }

                let grad_u = [
                    clamp_f32(-grad_d[0] * sig0, -1.0, 1.0),
                    clamp_f32(grad_d[0] + grad_d[1] + grad_d[2], -1.0, 1.0),
                    clamp_f32(grad_d[2] * sig2, -1.0, 1.0),
                ];

                let mut norm_sq = 0.0_f32;
                for f in 0..FEAT_DIM {
                    norm_sq += f_old[f] * f_old[f];
                }
                let lr_w = HEAD_LR / (1.0_f32 + norm_sq);
                let lr_b = 0.60_f32 * HEAD_LR;
                let decay_w = lr_w * ANCHOR_MU;
                let decay_b = lr_b * 0.25_f32 * ANCHOR_MU;

                for q in 0..3 {
                    let row = r_base + q;
                    let gu = grad_u[q];
                    for f in 0..FEAT_DIM {
                        self.w_cur[row][f] = (1.0_f32 - decay_w) * self.w_cur[row][f]
                            + decay_w * w0_val(row, f)
                            - lr_w * gu * f_old[f];
                    }
                    self.b_cur[row] = (1.0_f32 - decay_b) * self.b_cur[row]
                        + decay_b * micro_c12_std::HEAD_B[row]
                        - lr_b * gu;
                }
                self.updates_applied = self.updates_applied.saturating_add(1);
            }
        }

        // 2. Causal prediction at `current_sec` using adapted head + lazy fault specialist
        let feat_now = extract_micro_c12_std_trunk_features(&std_win);
        let mut qc_mgdl = [[0.0_f32; 3]; 4];
        let mut lo_c = [0.0_f32; 4];
        let mut hi_c = [0.0_f32; 4];

        for h in 0..4 {
            let mut raw3 = [0.0_f32; 3];
            for q in 0..3 {
                let row = 3 * h + q;
                let mut acc = self.b_cur[row];
                for f in 0..FEAT_DIM {
                    acc += self.w_cur[row][f] * feat_now[f];
                }
                raw3[q] = acc;
            }
            let d_med = raw3[1];
            let d_lo = d_med - softplus_f32(raw3[0]) - 1.0e-3_f32;
            let d_hi = d_med + softplus_f32(raw3[2]) + 1.0e-3_f32;
            let dsc = micro_c12_std::DELTA_SCALES[h];

            let q05 = clamp_f32(g_obs_now + d_lo * dsc, 20.0, 600.0);
            let q50 = clamp_f32(g_obs_now + d_med * dsc, 20.0, 600.0);
            let q95 = clamp_f32(g_obs_now + d_hi * dsc, 20.0, 600.0);
            qc_mgdl[h] = [q05, q50, q95];
            lo_c[h] = clamp_f32(q05 - self.cqr_lo[h], 20.0, q50);
            hi_c[h] = clamp_f32(q95 + self.cqr_hi[h], q50, 600.0);
        }

        let mut out = micro_c12_std::McuForecast::default();
        if diag.fault_branch_executed {
            let fc_fault = nano_c8_fault_kd::predict_standardized_window(&std_win);
            let gw = gate_now;
            let wc = 1.0_f32 - gw;
            for h in 0..4 {
                let q05 = wc * qc_mgdl[h][0] + gw * fc_fault.quantiles_mgdl[h][0];
                let q50 = wc * qc_mgdl[h][1] + gw * fc_fault.quantiles_mgdl[h][1];
                let q95 = wc * qc_mgdl[h][2] + gw * fc_fault.quantiles_mgdl[h][2];
                out.quantiles_mgdl[h] = [q05, q50, q95];
                out.median_mgdl[h] = q50;
                out.pi90_lower_mgdl[h] = wc * lo_c[h] + gw * fc_fault.pi90_lower_mgdl[h];
                out.pi90_upper_mgdl[h] = wc * hi_c[h] + gw * fc_fault.pi90_upper_mgdl[h];
                out.hypo_prob[h] = micro_c12_std::hypo_prob_from_3q(q05, q50, q95, 70.0);
            }
        } else {
            for h in 0..4 {
                out.quantiles_mgdl[h] = qc_mgdl[h];
                out.median_mgdl[h] = qc_mgdl[h][1];
                out.pi90_lower_mgdl[h] = lo_c[h];
                out.pi90_upper_mgdl[h] = hi_c[h];
                out.hypo_prob[h] = micro_c12_std::hypo_prob_from_3q(qc_mgdl[h][0], qc_mgdl[h][1], qc_mgdl[h][2], 70.0);
            }
        }

        // 3. Push current tick into the 20-slot circular maturation buffer
        let slot_i = (self.ring_write_idx as usize) % RING_CAP;
        self.ring[slot_i] = MaturationSlot {
            origin_sec: current_sec,
            g_origin: g_obs_now,
            gate_origin: gate_now,
            feat: feat_now,
            pred_lo: out.pi90_lower_mgdl,
            pred_hi: out.pi90_upper_mgdl,
            matured_mask: 0,
            occupied: 1,
            _pad: [0; 2],
        };
        self.ring_write_idx = self.ring_write_idx.wrapping_add(1);

        (out, diag, rho)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_baremetal_nan_inf_state_immunity_and_noncrossing() {
        let mut st = OnlineQuarantinedState::from_basal_prior(0.32, 22.0, 0.40, 10.0);
        let mut corrupt_win = [[0.0_f32; 7]; 12];
        for t in 0..12 {
            corrupt_win[t] = [125.0 + (t as f32), 0.8, 0.02, 5.0, 0.1, 0.5, 0.8];
        }
        // Inject IEEE-754 NaN and Infinity into CGM and exogenous channels at t=11
        corrupt_win[11][0] = f32::NAN;
        corrupt_win[11][1] = f32::INFINITY;
        corrupt_win[11][3] = f32::NAN;
        corrupt_win[11][5] = f32::NEG_INFINITY;

        let (fc_nan, _diag, rho1) = st.step_physical_window_bounded(0, &corrupt_win, 0.40, 10.0);
        for k in 0..4 {
            assert!(st.tdd.s2[k].is_finite() && st.tdd.s2[k] > 0.0);
            assert!(rho1[k].is_finite() && (0.40..=10.0).contains(&rho1[k]));
            assert!(fc_nan.median_mgdl[k].is_finite());
            assert!(fc_nan.pi90_lower_mgdl[k] <= fc_nan.median_mgdl[k]);
            assert!(fc_nan.median_mgdl[k] <= fc_nan.pi90_upper_mgdl[k]);
        }

        // Subsequent clean ticks must remain completely finite and quarantine the NaN-origin maturation!
        let mut clean_win = [[0.0_f32; 7]; 12];
        for t in 0..12 {
            clean_win[t] = [132.0, 0.9, 0.03, 0.0, 0.0, 0.5, 0.8];
        }
        let (fc_ok, _, rho2) = st.step_physical_window_bounded(1800, &clean_win, 0.40, 10.0);
        assert_eq!(st.fault_updates_quarantined, 1); // +15m (expired >90s) skipped, +30m (1800s) quarantined!
        for k in 0..4 {
            assert!(rho2[k].is_finite());
            assert!(fc_ok.quantiles_mgdl[k][0] <= fc_ok.quantiles_mgdl[k][1]);
            assert!(fc_ok.quantiles_mgdl[k][1] <= fc_ok.quantiles_mgdl[k][2]);
        }
    }
}
