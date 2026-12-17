/* ============================================================================
 * IINTS Freestanding Zero-Float ANSI C99 Header:
 * Causally & Biophysically Hardened Symbolic Microdynamics (`11p`, `61p`, `133p`)
 * + 2-Compartment `Q8/Q18` Physiological Predictive Safety Shield (`tau = 55 min`).
 *
 * Formal Verification Certificate (`formal/lean_sdk_proofs`, Lean 4 v4.36.0):
 * - Zero `<math.h>`, zero floating-point instructions, zero dynamic allocation.
 * - Monotone low-glucose projection (`d(y_hat)/dG >= 0` across `[40, 400] mg/dL`,
 *   exact flat-glucose equilibrium `y_hat(G*, G*, 0) = G*`).
 * - Pearl `do`-calculus causal pharmacology projection on `133p` (`w_insulin <= 0`,
 *   `w_carbs >= 0`, `int64_t`/`int32_t` overflow-free `Q32` MAC `>> 24`).
 * - 2-Compartment `Q18` subcutaneous insulin PK (`d1 = s1 / 11`, `d2 = s2 / 11`,
 *   `0` first-step bolus loss, `4.516 U` retained at `+30 min` after `5.0 U` bolus)
 *   + triple hypoglycemia shutoff:
 *     `min(min_h fc[h], g_cur_q8, g_cur_q8 + 4 * min(0, vel_q8)) <= susp_q8 + 29`.
 *
 * Pre-clinical research firmware only:
 *   IINTS_SYM_PHYSIO_CLINICAL_USE = 0, IINTS_SYM_PHYSIO_MEDICAL_DEVICE = 0.
 * ============================================================================ */
#ifndef IINTS_MCU_SYMBOLIC_PHYSIO_SHIELD_H
#define IINTS_MCU_SYMBOLIC_PHYSIO_SHIELD_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IINTS_SYM_PHYSIO_CLINICAL_USE 0
#define IINTS_SYM_PHYSIO_MEDICAL_DEVICE 0

#define IINTS_SYM_HORIZONS 12
#define IINTS_SYM_Q8_SCALE 256
#define IINTS_SYM_Q12_SCALE 4096
#define IINTS_SYM_REF_GAIN_Q16 52265
#define IINTS_SYM_LOW_Q8 (40 * 256)
#define IINTS_SYM_HIGH_Q8 (400 * 256)
#define IINTS_SYM_HINGE_90_Q8 (90 * 256)

#define IINTS_CTX_SCALE_CARB_Q14 16384
#define IINTS_CTX_SCALE_INS_Q18 262144
#define IINTS_CTX_MAX_BASAL_Q18 655360    /* 2.50 U / 5 min */
#define IINTS_CTX_MAX_BOLUS_Q18 6553600   /* 25.0 U / 5 min */
#define IINTS_CTX_MAX_CARBS_Q14 4096000   /* 250.0 g / 5 min */
#define IINTS_CTX_GUARD_BAND_Q8 29        /* 0.11328125 mg/dL >= 0.11095 mg/dL */

/* 12-byte 3-state CGM microdynamics memory in Q8 (1/256 mg/dL LSB) */
typedef struct {
    int32_t last_q8;
    int32_t filter_q8;
    int32_t velocity_q8;
} iints_sym3_q8_t;

/* 36-byte multi-scale 9-state multimodal memory (Q8 CGM + Q18 insulin + Q14 carbs) */
typedef struct {
    iints_sym3_q8_t cgm;
    int32_t fast_basal_q18;
    int32_t fast_bolus_q18;
    int32_t fast_carbs_q14;
    int32_t slow_basal_q18;
    int32_t slow_bolus_q18;
    int32_t slow_carbs_q14;
} iints_sym_ctx9_fp_t;

/* 2-compartment Q18 subcutaneous PK + triple-guard safety shield state (24 bytes total, 8 B mutable PK) */
typedef struct {
    int32_t s1_q18;         /* Subcutaneous depot 1 in Q18 (1/262144 U) */
    int32_t s2_q18;         /* Subcutaneous depot 2 in Q18 (1/262144 U) */
    int32_t suspend_q8;     /* Hypo threshold in Q8 (default 70 * 256 = 17920) */
    int32_t guard_band_q8;  /* Quantization guard band in Q8 (default 29) */
    int32_t u_max_q18;      /* Per-step delivery cap in Q18 (default 2.50 U = 655360) */
    int32_t iob_max_q18;    /* Active IOB ceiling in Q18 (default 10.0 U = 2621440) */
} iints_physio_shield_2comp_q18_t;

/* Monotone-projected Symbolic 11p Q12 quadratic weights (2 x 4) */
static const int32_t IINTS_CAUSAL_MONO_W11_Q12[2][4] = {
    {0,  94100, -4731, 0},
    {0, -72680, -5319, 0}
};

/* Monotone-projected SymbolicSparse 61p Q12 direct horizon weights (12 x 4) */
static const int32_t IINTS_CAUSAL_MONO_W61_Q12[12][4] = {
    {0,  9389,    52, 0},
    {0, 15522,  -102, 0},
    {0, 20280,  -646, 0},
    {0, 23785, -1464, 0},
    {0, 26389, -2515, 0},
    {0, 28326, -3765, 0},
    {0, 29620, -5132, 0},
    {0, 29832, -6405, 0},
    {0, 28731, -7384, 0},
    {0, 27030, -8123, 0},
    {0, 25063, -8646, 0},
    {0, 23118, -8994, 0}
};

/* Causally & monotone-projected Symbolic_context 133p Q14 weights (12 x 10) */
static const int32_t IINTS_CAUSAL_MONO_W133_Q14[12][10] = {
    {0,  37387,    157, 0, -571,  -12472,  7635, 0,  -52962,  15483},
    {0,  61626,   -433, 0,    0,  -36290, 16907, 0, -122896,  38322},
    {0,  80244,  -2413, 0,    0,  -78050, 26336, 0, -192599,  65573},
    {0,  93726,  -5257, 0,    0, -139524, 33815, 0, -251105,  97043},
    {0, 103575,  -8840, 0,    0, -202520, 34460, 0, -285510, 128905},
    {0, 110833, -13165, 0,    0, -248916, 26978, 0, -293389, 157554},
    {0, 115607, -18000, 0,    0, -280120, 15223, 0, -283966, 183702},
    {0, 116186, -22638, 0,    0, -291413,  2778, 0, -265429, 204949},
    {0, 111625, -26299, 0,    0, -288300,     0, 0, -245145, 221929},
    {0, 104806, -29220, 0,    0, -266222,     0, 0, -224940, 232686},
    {0,  96960, -31421, 0,    0, -246280,     0, 0, -211309, 240423},
    {0,  89250, -33037, 0,    0, -223540,     0, 0, -195361, 242726}
};

static inline int32_t iints_rounded_shift_i64(int64_t value, unsigned int bits) {
    const int64_t half = ((int64_t)1) << (bits - 1u);
    const int64_t denom = ((int64_t)1) << bits;
    if (value < 0) {
        return (int32_t)(-(((-value) + half) / denom));
    }
    return (int32_t)((value + half) / denom);
}

static inline int32_t iints_rounded_div144_i64(int64_t value) {
    if (value < 0) {
        return (int32_t)(-(((-value) + 72) / 144));
    }
    return (int32_t)((value + 72) / 144);
}

static inline int32_t iints_rounded_div5_i32(int32_t value) {
    const int64_t v = (int64_t)value;
    if (v < 0) {
        return (int32_t)(-(((-v) + 2) / 5));
    }
    return (int32_t)((v + 2) / 5);
}

static inline int32_t iints_rounded_div25_i32(int32_t value) {
    const int64_t v = (int64_t)value;
    if (v < 0) {
        return (int32_t)(-(((-v) + 12) / 25));
    }
    return (int32_t)((v + 12) / 25);
}

static inline int32_t iints_clip_q8(int32_t value_q8) {
    if (value_q8 < IINTS_SYM_LOW_Q8) {
        return IINTS_SYM_LOW_Q8;
    }
    if (value_q8 > IINTS_SYM_HIGH_Q8) {
        return IINTS_SYM_HIGH_Q8;
    }
    return value_q8;
}

static inline int32_t iints_clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline void iints_sym_reset_q8(iints_sym3_q8_t *st, int32_t g0_q8) {
    const int32_t g = iints_clip_q8(g0_q8);
    st->last_q8 = g;
    st->filter_q8 = g;
    st->velocity_q8 = 0;
}

static inline void iints_sym_update_q8(iints_sym3_q8_t *st, int32_t g_q8) {
    const int32_t g = iints_clip_q8(g_q8);
    const int32_t diff = g - st->last_q8;
    const int32_t filt = st->filter_q8 + iints_rounded_shift_i64(
        ((int64_t)IINTS_SYM_REF_GAIN_Q16) * ((int64_t)(g - st->filter_q8)), 16u
    );
    const int32_t vel = st->velocity_q8 + iints_rounded_shift_i64(
        (int64_t)(diff - st->velocity_q8), 2u
    );
    st->last_q8 = g;
    st->filter_q8 = filt;
    st->velocity_q8 = vel;
}

static inline void iints_sym_features4_q8(const iints_sym3_q8_t *st, int32_t feat_out[4]) {
    const int32_t low = IINTS_SYM_HINGE_90_Q8 - st->last_q8;
    feat_out[0] = st->last_q8;
    feat_out[1] = st->last_q8 - st->filter_q8;
    feat_out[2] = st->velocity_q8;
    feat_out[3] = (low > 0) ? low : 0;
}

static inline int32_t iints_linear_head4_q8(
    const int32_t feat_q8[4],
    const int32_t w_q12[4],
    int32_t bias_q8
) {
    int64_t acc_q20 = 0;
    size_t j;
    for (j = 0u; j < 4u; ++j) {
        acc_q20 += ((int64_t)feat_q8[j]) * ((int64_t)w_q12[j]);
    }
    return bias_q8 + iints_rounded_shift_i64(acc_q20, 12u);
}

static inline void iints_sym_forecast_11p_monotone_q8(
    const iints_sym3_q8_t *st,
    int32_t out_12_q8[IINTS_SYM_HORIZONS]
) {
    int32_t feat[4];
    int32_t a_q8, b_q8;
    int32_t step;
    iints_sym_features4_q8(st, feat);
    a_q8 = iints_linear_head4_q8(feat, IINTS_CAUSAL_MONO_W11_Q12[0], 0);
    b_q8 = iints_linear_head4_q8(feat, IINTS_CAUSAL_MONO_W11_Q12[1], 0);
    for (step = 1; step <= 12; ++step) {
        const int64_t num = ((int64_t)a_q8) * ((int64_t)(12 * step))
                          + ((int64_t)b_q8) * ((int64_t)(step * step));
        out_12_q8[step - 1] = iints_clip_q8(st->last_q8 + iints_rounded_div144_i64(num));
    }
}

static inline void iints_sym_forecast_61p_monotone_q8(
    const iints_sym3_q8_t *st,
    int32_t out_12_q8[IINTS_SYM_HORIZONS]
) {
    int32_t feat[4];
    size_t h;
    iints_sym_features4_q8(st, feat);
    for (h = 0u; h < 12u; ++h) {
        out_12_q8[h] = iints_clip_q8(
            st->last_q8 + iints_linear_head4_q8(feat, IINTS_CAUSAL_MONO_W61_Q12[h], 0)
        );
    }
}

static inline void iints_sym_ctx_reset_fp(
    iints_sym_ctx9_fp_t *st,
    int32_t g0_q8,
    int32_t basal0_q18,
    int32_t bolus0_q18,
    int32_t carbs0_q14
) {
    const int32_t bas = iints_clamp_i32(basal0_q18, 0, IINTS_CTX_MAX_BASAL_Q18);
    const int32_t bol = iints_clamp_i32(bolus0_q18, 0, IINTS_CTX_MAX_BOLUS_Q18);
    const int32_t crb = iints_clamp_i32(carbs0_q14, 0, IINTS_CTX_MAX_CARBS_Q14);
    iints_sym_reset_q8(&st->cgm, g0_q8);
    st->fast_basal_q18 = iints_rounded_div5_i32(bas);
    st->fast_bolus_q18 = iints_rounded_div5_i32(bol);
    st->fast_carbs_q14 = iints_rounded_div5_i32(crb);
    st->slow_basal_q18 = iints_rounded_div25_i32(bas);
    st->slow_bolus_q18 = iints_rounded_div25_i32(bol);
    st->slow_carbs_q14 = iints_rounded_div25_i32(crb);
}

static inline void iints_sym_ctx_update_fp(
    iints_sym_ctx9_fp_t *st,
    int32_t g_q8,
    int32_t basal_q18,
    int32_t bolus_q18,
    int32_t carbs_q14
) {
    const int32_t bas = iints_clamp_i32(basal_q18, 0, IINTS_CTX_MAX_BASAL_Q18);
    const int32_t bol = iints_clamp_i32(bolus_q18, 0, IINTS_CTX_MAX_BOLUS_Q18);
    const int32_t crb = iints_clamp_i32(carbs_q14, 0, IINTS_CTX_MAX_CARBS_Q14);
    iints_sym_update_q8(&st->cgm, g_q8);
    st->fast_basal_q18 += iints_rounded_div5_i32(bas - st->fast_basal_q18);
    st->fast_bolus_q18 += iints_rounded_div5_i32(bol - st->fast_bolus_q18);
    st->fast_carbs_q14 += iints_rounded_div5_i32(crb - st->fast_carbs_q14);
    st->slow_basal_q18 += iints_rounded_div25_i32(bas - st->slow_basal_q18);
    st->slow_bolus_q18 += iints_rounded_div25_i32(bol - st->slow_bolus_q18);
    st->slow_carbs_q14 += iints_rounded_div25_i32(crb - st->slow_carbs_q14);
}

static inline void iints_sym_ctx_forecast_133p_causal_q8(
    const iints_sym_ctx9_fp_t *st,
    int32_t out_12_q8[IINTS_SYM_HORIZONS]
) {
    int32_t f4[4];
    size_t h;
    iints_sym_features4_q8(&st->cgm, f4);
    for (h = 0u; h < 12u; ++h) {
        const int32_t *w = IINTS_CAUSAL_MONO_W133_Q14[h];
        const int64_t acc_q32 =
              (((int64_t)f4[0]) * ((int64_t)w[0])) * 1024LL
            + (((int64_t)f4[1]) * ((int64_t)w[1])) * 1024LL
            + (((int64_t)f4[2]) * ((int64_t)w[2])) * 1024LL
            + (((int64_t)f4[3]) * ((int64_t)w[3])) * 1024LL
            + (((int64_t)st->fast_basal_q18) * ((int64_t)w[4]))
            + (((int64_t)st->fast_bolus_q18) * ((int64_t)w[5]))
            + (((int64_t)st->fast_carbs_q14) * ((int64_t)w[6])) * 16LL
            + (((int64_t)st->slow_basal_q18) * ((int64_t)w[7]))
            + (((int64_t)st->slow_bolus_q18) * ((int64_t)w[8]))
            + (((int64_t)st->slow_carbs_q14) * ((int64_t)w[9])) * 16LL;
        out_12_q8[h] = iints_clip_q8(st->cgm.last_q8 + iints_rounded_shift_i64(acc_q32, 24u));
    }
}

static inline void iints_physio_shield_init_default(iints_physio_shield_2comp_q18_t *sh) {
    sh->s1_q18 = 0;
    sh->s2_q18 = 0;
    sh->suspend_q8 = 70 * IINTS_SYM_Q8_SCALE;
    sh->guard_band_q8 = IINTS_CTX_GUARD_BAND_Q8;
    sh->u_max_q18 = IINTS_CTX_MAX_BASAL_Q18;
    sh->iob_max_q18 = 10 * IINTS_CTX_SCALE_INS_Q18;
}

/* Exact ISO C99 §6.5.5 2-compartment Q8/Q18 physiological safety shield (`tau_PK = 55 min`).
 * Matches Lean 4 `c99PhysioSafeShieldStep` and Python `c99_physio_safe_shield_step` to 0 LSB. */
static inline int32_t iints_physio_safe_shield_step_q18(
    iints_physio_shield_2comp_q18_t *sh,
    int32_t g_cur_q8,
    int32_t vel_q8,
    const int32_t forecasts_12_q8[IINTS_SYM_HORIZONS],
    int32_t u_proposed_q18
) {
    int32_t y_min_q8 = forecasts_12_q8[0];
    size_t k;
    for (k = 1u; k < 12u; ++k) {
        if (forecasts_12_q8[k] < y_min_q8) {
            y_min_q8 = forecasts_12_q8[k];
        }
    }
    const int32_t neg_vel = (vel_q8 < 0) ? vel_q8 : 0;
    const int32_t g_kin30_q8 = (int32_t)((int64_t)g_cur_q8 + 4LL * (int64_t)neg_vel);
    int32_t y_eff_min_q8 = y_min_q8;
    if (g_cur_q8 < y_eff_min_q8) {
        y_eff_min_q8 = g_cur_q8;
    }
    if (g_kin30_q8 < y_eff_min_q8) {
        y_eff_min_q8 = g_kin30_q8;
    }

    /* 2-compartment subcutaneous PK (`alpha = 1/11` per 5-min step -> `tau = 55 min`) */
    const int32_t d1 = sh->s1_q18 / 11;
    const int32_t d2 = sh->s2_q18 / 11;
    const int32_t s1_rem = sh->s1_q18 - d1;
    const int32_t s2_rem = sh->s2_q18 + d1 - d2;
    const int32_t iob_rem = s1_rem + s2_rem;
    const int32_t raw_avail = sh->iob_max_q18 - iob_rem;
    const int32_t iob_avail = (raw_avail < 0) ? 0 : raw_avail;

    int32_t u_cmd = 0;
    if (y_eff_min_q8 > sh->suspend_q8 + sh->guard_band_q8) {
        const int32_t u_cap = (sh->u_max_q18 < iob_avail) ? sh->u_max_q18 : iob_avail;
        if (u_proposed_q18 <= 0) {
            u_cmd = 0;
        } else if (u_cap < u_proposed_q18) {
            u_cmd = u_cap;
        } else {
            u_cmd = u_proposed_q18;
        }
    }

    sh->s1_q18 = s1_rem + u_cmd;
    sh->s2_q18 = s2_rem;
    return u_cmd;
}

#ifdef __cplusplus
}
#endif

#endif /* IINTS_MCU_SYMBOLIC_PHYSIO_SHIELD_H */
