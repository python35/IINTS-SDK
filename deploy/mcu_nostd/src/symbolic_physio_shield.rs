//! Zero-Float `#![no_std]` Pure-Integer Symbolic Microdynamics (`11p`, `61p`, `133p`) &
//! 2-Compartment `Q8/Q18` Physiological Safety Shield (`tau_PK = 55 min`).
//!
//! Bit-exact `0-LSB` parity with:
//! - Lean 4 kernel specification (`formal/lean_sdk_proofs/IintsSdkProofs/ScientificValidityAndPhysioShield.lean`),
//! - Freestanding ANSI C99 header (`deploy/mcu_nostd/c99/iints_symbolic_physio_shield_mcu.h`), and
//! - Python SDK (`iints.forecasting.models.symbolic_microdynamics`).

pub const CLINICAL_USE: bool = false;
pub const MEDICAL_DEVICE: bool = false;

pub const HORIZONS: usize = 12;
pub const Q8_SCALE: i32 = 256;
pub const Q12_SCALE: i32 = 4096;
pub const REF_GAIN_Q16: i32 = 52_265;
pub const LOW_Q8: i32 = 40 * 256;
pub const HIGH_Q8: i32 = 400 * 256;
pub const HINGE_90_Q8: i32 = 90 * 256;

pub const CTX_SCALE_CARB_Q14: i32 = 16_384;
pub const CTX_SCALE_INS_Q18: i32 = 262_144;
pub const CTX_MAX_BASAL_Q18: i32 = 655_360;
pub const CTX_MAX_BOLUS_Q18: i32 = 6_553_600;
pub const CTX_MAX_CARBS_Q14: i32 = 4_096_000;
pub const CTX_GUARD_BAND_Q8: i32 = 29;

pub const CAUSAL_MONO_W11_Q12: [[i32; 4]; 2] = [
    [0, 94_100, -4_731, 0],
    [0, -72_680, -5_319, 0],
];

pub const CAUSAL_MONO_W61_Q12: [[i32; 4]; 12] = [
    [0, 9_389, 52, 0],
    [0, 15_522, -102, 0],
    [0, 20_280, -646, 0],
    [0, 23_785, -1_464, 0],
    [0, 26_389, -2_515, 0],
    [0, 28_326, -3_765, 0],
    [0, 29_620, -5_132, 0],
    [0, 29_832, -6_405, 0],
    [0, 28_731, -7_384, 0],
    [0, 27_030, -8_123, 0],
    [0, 25_063, -8_646, 0],
    [0, 23_118, -8_994, 0],
];

pub const CAUSAL_MONO_W133_Q14: [[i32; 10]; 12] = [
    [0, 37_387, 157, 0, -571, -12_472, 7_635, 0, -52_962, 15_483],
    [0, 61_626, -433, 0, 0, -36_290, 16_907, 0, -122_896, 38_322],
    [0, 80_244, -2_413, 0, 0, -78_050, 26_336, 0, -192_599, 65_573],
    [0, 93_726, -5_257, 0, 0, -139_524, 33_815, 0, -251_105, 97_043],
    [0, 103_575, -8_840, 0, 0, -202_520, 34_460, 0, -285_510, 128_905],
    [0, 110_833, -13_165, 0, 0, -248_916, 26_978, 0, -293_389, 157_554],
    [0, 115_607, -18_000, 0, 0, -280_120, 15_223, 0, -283_966, 183_702],
    [0, 116_186, -22_638, 0, 0, -291_413, 2_778, 0, -265_429, 204_949],
    [0, 111_625, -26_299, 0, 0, -288_300, 0, 0, -245_145, 221_929],
    [0, 104_806, -29_220, 0, 0, -266_222, 0, 0, -224_940, 232_686],
    [0, 96_960, -31_421, 0, 0, -246_280, 0, 0, -211_309, 240_423],
    [0, 89_250, -33_037, 0, 0, -223_540, 0, 0, -195_361, 242_726],
];

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SymState3Q8 {
    pub last_q8: i32,
    pub filter_q8: i32,
    pub velocity_q8: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SymContextState9FP {
    pub cgm: SymState3Q8,
    pub fast_basal_q18: i32,
    pub fast_bolus_q18: i32,
    pub fast_carbs_q14: i32,
    pub slow_basal_q18: i32,
    pub slow_bolus_q18: i32,
    pub slow_carbs_q14: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysioSafeShield2CompQ18 {
    pub s1_q18: i32,
    pub s2_q18: i32,
    pub suspend_q8: i32,
    pub guard_band_q8: i32,
    pub u_max_q18: i32,
    pub iob_max_q18: i32,
}

impl Default for PhysioSafeShield2CompQ18 {
    fn default() -> Self {
        Self {
            s1_q18: 0,
            s2_q18: 0,
            suspend_q8: 70 * Q8_SCALE,
            guard_band_q8: CTX_GUARD_BAND_Q8,
            u_max_q18: CTX_MAX_BASAL_Q18,
            iob_max_q18: 10 * CTX_SCALE_INS_Q18,
        }
    }
}

#[inline(always)]
pub fn rounded_shift_i64(value: i64, bits: u32) -> i32 {
    let half = 1_i64 << (bits - 1);
    let denom = 1_i64 << bits;
    if value < 0 {
        -(((-value) + half) / denom) as i32
    } else {
        ((value + half) / denom) as i32
    }
}

#[inline(always)]
pub fn rounded_div144_i64(value: i64) -> i32 {
    if value < 0 {
        -(((-value) + 72) / 144) as i32
    } else {
        ((value + 72) / 144) as i32
    }
}

#[inline(always)]
pub fn rounded_div5_i32(value: i32) -> i32 {
    let v = value as i64;
    if v < 0 {
        -(((-v) + 2) / 5) as i32
    } else {
        ((v + 2) / 5) as i32
    }
}

#[inline(always)]
pub fn rounded_div25_i32(value: i32) -> i32 {
    let v = value as i64;
    if v < 0 {
        -(((-v) + 12) / 25) as i32
    } else {
        ((v + 12) / 25) as i32
    }
}

#[inline(always)]
pub fn clip_q8(v: i32) -> i32 {
    if v < LOW_Q8 {
        LOW_Q8
    } else if v > HIGH_Q8 {
        HIGH_Q8
    } else {
        v
    }
}

#[inline(always)]
fn clamp_i32(v: i32, lo: i32, hi: i32) -> i32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

pub fn sym_reset_q8(g0_q8: i32) -> SymState3Q8 {
    let g = clip_q8(g0_q8);
    SymState3Q8 {
        last_q8: g,
        filter_q8: g,
        velocity_q8: 0,
    }
}

pub fn sym_update_q8(st: SymState3Q8, g_q8: i32) -> SymState3Q8 {
    let g = clip_q8(g_q8);
    let diff = g - st.last_q8;
    let filt = st.filter_q8
        + rounded_shift_i64((REF_GAIN_Q16 as i64) * ((g - st.filter_q8) as i64), 16);
    let vel = st.velocity_q8 + rounded_shift_i64((diff - st.velocity_q8) as i64, 2);
    SymState3Q8 {
        last_q8: g,
        filter_q8: filt,
        velocity_q8: vel,
    }
}

pub fn sym_features4_q8(st: &SymState3Q8) -> [i32; 4] {
    let low = HINGE_90_Q8 - st.last_q8;
    [
        st.last_q8,
        st.last_q8 - st.filter_q8,
        st.velocity_q8,
        if low > 0 { low } else { 0 },
    ]
}

#[inline(always)]
fn linear_head4_q8(feat_q8: &[i32; 4], w_q12: &[i32; 4], bias_q8: i32) -> i32 {
    let acc_q20 = (feat_q8[0] as i64) * (w_q12[0] as i64)
        + (feat_q8[1] as i64) * (w_q12[1] as i64)
        + (feat_q8[2] as i64) * (w_q12[2] as i64)
        + (feat_q8[3] as i64) * (w_q12[3] as i64);
    bias_q8 + rounded_shift_i64(acc_q20, 12)
}

pub fn sym_forecast_11p_monotone_q8(st: &SymState3Q8) -> [i32; HORIZONS] {
    let feat = sym_features4_q8(st);
    let a_q8 = linear_head4_q8(&feat, &CAUSAL_MONO_W11_Q12[0], 0);
    let b_q8 = linear_head4_q8(&feat, &CAUSAL_MONO_W11_Q12[1], 0);
    let mut out = [0_i32; HORIZONS];
    for step in 1..=12 {
        let s = step as i64;
        let num = (a_q8 as i64) * (12 * s) + (b_q8 as i64) * (s * s);
        out[step - 1] = clip_q8(st.last_q8 + rounded_div144_i64(num));
    }
    out
}

pub fn sym_forecast_61p_monotone_q8(st: &SymState3Q8) -> [i32; HORIZONS] {
    let feat = sym_features4_q8(st);
    let mut out = [0_i32; HORIZONS];
    for h in 0..HORIZONS {
        out[h] = clip_q8(st.last_q8 + linear_head4_q8(&feat, &CAUSAL_MONO_W61_Q12[h], 0));
    }
    out
}

pub fn sym_ctx_reset_fp(
    g0_q8: i32,
    basal0_q18: i32,
    bolus0_q18: i32,
    carbs0_q14: i32,
) -> SymContextState9FP {
    let bas = clamp_i32(basal0_q18, 0, CTX_MAX_BASAL_Q18);
    let bol = clamp_i32(bolus0_q18, 0, CTX_MAX_BOLUS_Q18);
    let crb = clamp_i32(carbs0_q14, 0, CTX_MAX_CARBS_Q14);
    SymContextState9FP {
        cgm: sym_reset_q8(g0_q8),
        fast_basal_q18: rounded_div5_i32(bas),
        fast_bolus_q18: rounded_div5_i32(bol),
        fast_carbs_q14: rounded_div5_i32(crb),
        slow_basal_q18: rounded_div25_i32(bas),
        slow_bolus_q18: rounded_div25_i32(bol),
        slow_carbs_q14: rounded_div25_i32(crb),
    }
}

pub fn sym_ctx_update_fp(
    st: SymContextState9FP,
    g_q8: i32,
    basal_q18: i32,
    bolus_q18: i32,
    carbs_q14: i32,
) -> SymContextState9FP {
    let bas = clamp_i32(basal_q18, 0, CTX_MAX_BASAL_Q18);
    let bol = clamp_i32(bolus_q18, 0, CTX_MAX_BOLUS_Q18);
    let crb = clamp_i32(carbs_q14, 0, CTX_MAX_CARBS_Q14);
    SymContextState9FP {
        cgm: sym_update_q8(st.cgm, g_q8),
        fast_basal_q18: st.fast_basal_q18 + rounded_div5_i32(bas - st.fast_basal_q18),
        fast_bolus_q18: st.fast_bolus_q18 + rounded_div5_i32(bol - st.fast_bolus_q18),
        fast_carbs_q14: st.fast_carbs_q14 + rounded_div5_i32(crb - st.fast_carbs_q14),
        slow_basal_q18: st.slow_basal_q18 + rounded_div25_i32(bas - st.slow_basal_q18),
        slow_bolus_q18: st.slow_bolus_q18 + rounded_div25_i32(bol - st.slow_bolus_q18),
        slow_carbs_q14: st.slow_carbs_q14 + rounded_div25_i32(crb - st.slow_carbs_q14),
    }
}

pub fn sym_ctx_forecast_133p_causal_q8(st: &SymContextState9FP) -> [i32; HORIZONS] {
    let f4 = sym_features4_q8(&st.cgm);
    let mut out = [0_i32; HORIZONS];
    for h in 0..HORIZONS {
        let w = &CAUSAL_MONO_W133_Q14[h];
        let acc_q32 = ((f4[0] as i64) * (w[0] as i64)) * 1024
            + ((f4[1] as i64) * (w[1] as i64)) * 1024
            + ((f4[2] as i64) * (w[2] as i64)) * 1024
            + ((f4[3] as i64) * (w[3] as i64)) * 1024
            + ((st.fast_basal_q18 as i64) * (w[4] as i64))
            + ((st.fast_bolus_q18 as i64) * (w[5] as i64))
            + ((st.fast_carbs_q14 as i64) * (w[6] as i64)) * 16
            + ((st.slow_basal_q18 as i64) * (w[7] as i64))
            + ((st.slow_bolus_q18 as i64) * (w[8] as i64))
            + ((st.slow_carbs_q14 as i64) * (w[9] as i64)) * 16;
        out[h] = clip_q8(st.cgm.last_q8 + rounded_shift_i64(acc_q32, 24));
    }
    out
}

/// Pure-integer 2-compartment `Q8/Q18` physiological safety shield (`tau_PK = 55 min`).
/// Matches Lean 4 `c99PhysioSafeShieldStep` and ANSI C99 `iints_physio_safe_shield_step_q18` to `0 LSB`.
pub fn physio_safe_shield_step_q18(
    sh: &mut PhysioSafeShield2CompQ18,
    g_cur_q8: i32,
    vel_q8: i32,
    forecasts_12_q8: &[i32; HORIZONS],
    u_proposed_q18: i32,
) -> i32 {
    let mut y_min_q8 = forecasts_12_q8[0];
    for &fk in forecasts_12_q8.iter().skip(1) {
        if fk < y_min_q8 {
            y_min_q8 = fk;
        }
    }
    let neg_vel = if vel_q8 < 0 { vel_q8 } else { 0 };
    let g_kin30_q8 = ((g_cur_q8 as i64) + 4 * (neg_vel as i64)) as i32;
    let mut y_eff_min = y_min_q8;
    if g_cur_q8 < y_eff_min {
        y_eff_min = g_cur_q8;
    }
    if g_kin30_q8 < y_eff_min {
        y_eff_min = g_kin30_q8;
    }

    let d1 = sh.s1_q18 / 11;
    let d2 = sh.s2_q18 / 11;
    let s1_rem = sh.s1_q18 - d1;
    let s2_rem = sh.s2_q18 + d1 - d2;
    let iob_rem = s1_rem + s2_rem;
    let raw_avail = sh.iob_max_q18 - iob_rem;
    let iob_avail = if raw_avail < 0 { 0 } else { raw_avail };

    let u_cmd = if y_eff_min <= sh.suspend_q8 + sh.guard_band_q8 {
        0
    } else {
        let u_cap = if sh.u_max_q18 < iob_avail {
            sh.u_max_q18
        } else {
            iob_avail
        };
        if u_proposed_q18 <= 0 {
            0
        } else if u_cap < u_proposed_q18 {
            u_cap
        } else {
            u_proposed_q18
        }
    };

    sh.s1_q18 = s1_rem + u_cmd;
    sh.s2_q18 = s2_rem;
    u_cmd
}
