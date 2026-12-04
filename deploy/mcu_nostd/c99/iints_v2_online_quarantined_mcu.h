/* ============================================================================
 * IINTS Generation v2 Freestanding ANSI C99 Header:
 * 16 B Causal TDD-Adaptive Scaler + 3,196 B Physics-Gated INT8 + Zero-Heap
 * Fault-Quarantined Online Readout/CQR Adapter (`1,232 B` mutable params,
 * `4,140 B` total static per-patient SRAM including 20-slot maturation ring).
 *
 * Safety Gate: IINTS_V2_ONLINE_CLINICAL_USE = 0, MEDICAL_DEVICE = 0.
 * ============================================================================ */
#ifndef IINTS_MCU_V2_ONLINE_QUARANTINED_H
#define IINTS_MCU_V2_ONLINE_QUARANTINED_H

#include <stdint.h>
#include <stddef.h>
#include <math.h>

#include "iints_micro_c12_std_int8_mcu.h"
#include "iints_nano_c8_fault_kd_int8_mcu.h"

#ifdef __cplusplus
extern "C" {
#endif

#define IINTS_V2_ONLINE_CLINICAL_USE 0
#define IINTS_V2_ONLINE_MEDICAL_DEVICE 0
#define IINTS_V2_ONLINE_FEAT_DIM 24
#define IINTS_V2_ONLINE_HEAD_ROWS 12
#define IINTS_V2_ONLINE_RING_CAP 20
#define IINTS_V2_DEFAULT_MIN_RHO 1.0f
#define IINTS_V2_PEDIATRIC_MIN_RHO 0.40f
#define IINTS_V2_DEFAULT_MAX_RHO 10.0f
#define IINTS_V2_EMA_ETA 0.0025f
#define IINTS_V2_REF_ADULT_BASAL_U_HR 0.85f
#define IINTS_V2_REF_ADULT_CARB_RATE_G_HR 8.5f

typedef struct {
    float s2[4]; /* 16-byte causal second-moment EMA [iob, ins_act, cob, carb_ra] */
} iints_v2_tdd_state_t;

typedef struct {
    float gate;
    float s_flat;
    float s_rough;
    float s_pisa;
    uint8_t fault_branch_executed;
} iints_v2_gate_diag_t;

typedef struct {
    uint32_t origin_sec;
    float g_origin;
    float gate_origin;
    float feat[IINTS_V2_ONLINE_FEAT_DIM];
    float pred_lo[4];
    float pred_hi[4];
    uint8_t matured_mask;
    uint8_t occupied;
    uint8_t _pad[2];
} iints_v2_maturation_slot_t;

typedef struct {
    iints_v2_tdd_state_t tdd;
    float w_cur[IINTS_V2_ONLINE_HEAD_ROWS][IINTS_V2_ONLINE_FEAT_DIM]; /* 1,152 B */
    float b_cur[IINTS_V2_ONLINE_HEAD_ROWS];                           /*    48 B */
    float cqr_lo[4];                                                  /*    16 B */
    float cqr_hi[4];                                                  /*    16 B */
    iints_v2_maturation_slot_t ring[IINTS_V2_ONLINE_RING_CAP];        /* 2,880 B */
    uint32_t ring_write_idx;
    uint32_t updates_applied;
    uint32_t fault_updates_quarantined;
} iints_v2_online_quarantined_state_t;

static inline float iints_v2_c1_knee(float z) {
    const float az = fabsf(z);
    if (az <= 3.0f) {
        return z;
    }
    const float sat = 3.0f + 1.5f * tanhf((az - 3.0f) / 1.5f);
    return (z >= 0.0f) ? sat : -sat;
}

static inline void iints_v2_online_init(iints_v2_online_quarantined_state_t *st) {
    for (int k = 0; k < 4; ++k) {
        const float mu = iints_micro_c12_std_exo_mean[k];
        const float sd = iints_micro_c12_std_exo_std[k];
        st->tdd.s2[k] = mu * mu + sd * sd;
        st->cqr_lo[k] = iints_micro_c12_std_cqr_lo[k];
        st->cqr_hi[k] = iints_micro_c12_std_cqr_hi[k];
    }
    for (int r = 0; r < IINTS_V2_ONLINE_HEAD_ROWS; ++r) {
        st->b_cur[r] = iints_micro_c12_std_head_b[r];
        for (int f = 0; f < IINTS_V2_ONLINE_FEAT_DIM; ++f) {
            st->w_cur[r][f] = (float)iints_micro_c12_std_head_w_q[r * IINTS_V2_ONLINE_FEAT_DIM + f]
                              * iints_micro_c12_std_head_s[r];
        }
    }
    for (int i = 0; i < IINTS_V2_ONLINE_RING_CAP; ++i) {
        st->ring[i].occupied = 0u;
        st->ring[i].matured_mask = 0u;
    }
    st->ring_write_idx = 0u;
    st->updates_applied = 0u;
    st->fault_updates_quarantined = 0u;
}

static inline void iints_v2_online_init_with_basal_prior(
    iints_v2_online_quarantined_state_t *st,
    float basal_u_hr,
    float icr_g_u,
    float min_rho,
    float max_rho
) {
    iints_v2_online_init(st);
    if (isfinite(basal_u_hr) && basal_u_hr > 0.0f) {
        const float rho_ins = iints_micro_c12_std_clampf(basal_u_hr / IINTS_V2_REF_ADULT_BASAL_U_HR, min_rho, max_rho);
        const float rho_carb = (isfinite(icr_g_u) && icr_g_u > 0.0f)
            ? iints_micro_c12_std_clampf((basal_u_hr * icr_g_u) / IINTS_V2_REF_ADULT_CARB_RATE_G_HR, min_rho, max_rho)
            : iints_micro_c12_std_clampf(sqrtf(rho_ins), min_rho, max_rho);
        const float rvec[4] = {rho_ins, rho_ins, rho_carb, rho_carb};
        for (int k = 0; k < 4; ++k) {
            st->tdd.s2[k] *= (rvec[k] * rvec[k]);
        }
    }
}

static inline void iints_v2_tdd_standardize_window_bounded(
    iints_v2_tdd_state_t *tdd,
    const float raw_window[12][7],
    float min_rho,
    float max_rho,
    float std_win[12][7],
    float out_rho[4]
) {
    const float lo_rho = (isfinite(min_rho) && min_rho >= 0.05f) ? min_rho : IINTS_V2_DEFAULT_MIN_RHO;
    const float hi_rho = (isfinite(max_rho) && max_rho >= lo_rho) ? max_rho : IINTS_V2_DEFAULT_MAX_RHO;
    const float beta = 1.0f - IINTS_V2_EMA_ETA;
    float rho[4];
    for (int k = 0; k < 4; ++k) {
        const float mu = iints_micro_c12_std_exo_mean[k];
        const float sd = iints_micro_c12_std_exo_std[k];
        const float ref_s2 = mu * mu + sd * sd;
        if (!isfinite(tdd->s2[k]) || tdd->s2[k] <= 0.0f) {
            tdd->s2[k] = ref_s2;
        }
        const float ratio = sqrtf((tdd->s2[k] > 1.0e-12f ? tdd->s2[k] : 1.0e-12f) / ref_s2);
        rho[k] = iints_micro_c12_std_clampf(ratio, lo_rho, hi_rho);
        out_rho[k] = rho[k];
    }
    float last_g = 120.0f;
    for (int t = 0; t < 12; ++t) {
        const float gv = raw_window[t][0];
        if (isfinite(gv) && gv >= 20.0f && gv <= 600.0f) {
            last_g = gv;
            break;
        }
    }
    float last_x_dose[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = 0; t < 12; ++t) {
        const float gv = raw_window[t][0];
        if (isfinite(gv) && gv >= 20.0f && gv <= 600.0f) {
            last_g = gv;
        }
        std_win[t][0] = last_g;
        for (int k = 0; k < 4; ++k) {
            const float xv_raw = raw_window[t][1 + k];
            const float xv = isfinite(xv_raw) ? iints_micro_c12_std_clampf(xv_raw, -50.0f, 5000.0f) : 0.0f;
            if (t == 11) last_x_dose[k] = xv;
            const float z_raw = (xv - iints_micro_c12_std_exo_mean[k] * rho[k])
                                / (iints_micro_c12_std_exo_std[k] * rho[k]);
            std_win[t][1 + k] = iints_v2_c1_knee(z_raw);
        }
        const float sin_v = isfinite(raw_window[t][5]) ? iints_micro_c12_std_clampf(raw_window[t][5], -1.0f, 1.0f) : 0.0f;
        const float cos_v = isfinite(raw_window[t][6]) ? iints_micro_c12_std_clampf(raw_window[t][6], -1.0f, 1.0f) : 1.0f;
        std_win[t][5] = (sin_v - iints_micro_c12_std_exo_mean[4]) / iints_micro_c12_std_exo_std[4];
        std_win[t][6] = (cos_v - iints_micro_c12_std_exo_mean[5]) / iints_micro_c12_std_exo_std[5];
    }
    for (int k = 0; k < 4; ++k) {
        const float x_cur = last_x_dose[k];
        tdd->s2[k] = beta * tdd->s2[k] + IINTS_V2_EMA_ETA * (x_cur * x_cur);
    }
}

static inline void iints_v2_tdd_standardize_window(
    iints_v2_tdd_state_t *tdd,
    const float raw_window[12][7],
    float std_win[12][7],
    float out_rho[4]
) {
    iints_v2_tdd_standardize_window_bounded(
        tdd,
        raw_window,
        IINTS_V2_DEFAULT_MIN_RHO,
        IINTS_V2_DEFAULT_MAX_RHO,
        std_win,
        out_rho
    );
}

static inline iints_v2_gate_diag_t iints_v2_compute_gate_standardized(const float std_win[12][7]) {
    int k_zero = 0;
    for (int t = 11; t >= 1; --t) {
        if (fabsf(std_win[t][0] - std_win[t - 1][0]) < 0.05f) {
            k_zero += 1;
        } else {
            break;
        }
    }
    float g_min = std_win[0][0], g_max = std_win[0][0];
    for (int t = 1; t < 10; ++t) {
        if (std_win[t][0] < g_min) g_min = std_win[t][0];
        if (std_win[t][0] > g_max) g_max = std_win[t][0];
    }
    const float s_flat = (k_zero >= 5 || (k_zero >= 3 && (g_max - g_min) >= 6.0f)) ? 1.0f : 0.0f;

    float sum_acc2 = 0.0f;
    for (int t = 2; t < 12; ++t) {
        const float acc = std_win[t][0] - 2.0f * std_win[t - 1][0] + std_win[t - 2][0];
        sum_acc2 += acc * acc;
    }
    const float rms_acc = sqrtf(sum_acc2 * 0.1f);
    const float s_rough = iints_micro_c12_std_clampf((rms_acc - 17.343587f) / 4.5f, 0.0f, 1.0f);

    const float drop_recent = std_win[11][0] - std_win[7][0];
    const float slope_prior = std_win[7][0] - std_win[3][0];
    const float pos_iact = (std_win[11][2] > 0.0f) ? std_win[11][2] : 0.0f;
    float pisa_raw = 0.0f;
    if (drop_recent < -12.0f) {
        const float cand = -drop_recent + 0.60f * slope_prior - 5.5f * pos_iact;
        pisa_raw = (cand > 0.0f) ? cand : 0.0f;
    }
    const float s_pisa = iints_micro_c12_std_clampf((pisa_raw - 19.5f) / 6.0f, 0.0f, 1.0f);

    float gate = s_flat;
    if (s_rough > gate) gate = s_rough;
    if (s_pisa > gate) gate = s_pisa;

    iints_v2_gate_diag_t d;
    d.gate = gate;
    d.s_flat = s_flat;
    d.s_rough = s_rough;
    d.s_pisa = s_pisa;
    d.fault_branch_executed = (gate > 1.0e-5f) ? 1u : 0u;
    return d;
}

static inline void iints_v2_extract_micro_c12_std_features(
    const float std_win[12][7],
    float feat[IINTS_V2_ONLINE_FEAT_DIM]
) {
    float z[11 * 12], h0[12 * 12], uA[12 * 12], uB[12 * 12], h1[12 * 12], h2[12 * 12];
    const float mean_g = 1.57495598e+02f, std_g = 6.01484770e+01f, s_step = 5.69534318e+00f;

    for (int t = 0; t < 12; ++t) {
        const float gt = std_win[t][0];
        const float gc = iints_micro_c12_std_clampf(gt, 20.0f, 600.0f);
        z[0 * 12 + t] = (gt - mean_g) / std_g;
        z[1 * 12 + t] = (t >= 1) ? ((gt - std_win[t - 1][0]) / s_step) : 0.0f;
        z[2 * 12 + t] = (t >= 3) ? ((gt - std_win[t - 3][0]) / (3.0f * s_step)) : 0.0f;
        z[3 * 12 + t] = (t >= 2) ? ((gt - 2.0f * std_win[t - 1][0] + std_win[t - 2][0]) / s_step) : 0.0f;
        z[4 * 12 + t] = 0.5f * 1.50900000e+00f * (powf(logf(gc), 1.08400000e+00f) - 5.38100000e+00f);
        for (int e = 0; e < 6; ++e) {
            z[(5 + e) * 12 + t] = std_win[t][1 + e];
        }
    }

    iints_micro_c12_std_pw_conv1d_int8(z, 11, 12, iints_micro_c12_std_stem_w_q, iints_micro_c12_std_stem_s, iints_micro_c12_std_stem_b, 1, h0);
    iints_micro_c12_std_dw_causal_conv1d_int8(h0, iints_micro_c12_std_b1_dw1_w_q, iints_micro_c12_std_b1_dw1_s, iints_micro_c12_std_b1_dw1_b, 1, uA);
    iints_micro_c12_std_pw_conv1d_int8(uA, 12, 12, iints_micro_c12_std_b1_pw1_w_q, iints_micro_c12_std_b1_pw1_s, iints_micro_c12_std_b1_pw1_b, 1, uB);
    iints_micro_c12_std_dw_causal_conv1d_int8(uB, iints_micro_c12_std_b1_dw2_w_q, iints_micro_c12_std_b1_dw2_s, iints_micro_c12_std_b1_dw2_b, 1, uA);
    iints_micro_c12_std_pw_conv1d_int8(uA, 12, 12, iints_micro_c12_std_b1_pw2_w_q, iints_micro_c12_std_b1_pw2_s, iints_micro_c12_std_b1_pw2_b, 0, uB);
    for (int i = 0; i < 144; ++i) uA[i] = iints_micro_c12_std_reluf(uB[i] + h0[i]);
    iints_micro_c12_std_se_gate_int8(uA, iints_micro_c12_std_se1_1_w_q, iints_micro_c12_std_se1_1_s, iints_micro_c12_std_se1_1_b, iints_micro_c12_std_se1_2_w_q, iints_micro_c12_std_se1_2_s, iints_micro_c12_std_se1_2_b, h1);

    iints_micro_c12_std_dw_causal_conv1d_int8(h1, iints_micro_c12_std_b2_dw1_w_q, iints_micro_c12_std_b2_dw1_s, iints_micro_c12_std_b2_dw1_b, 3, uA);
    iints_micro_c12_std_pw_conv1d_int8(uA, 12, 12, iints_micro_c12_std_b2_pw1_w_q, iints_micro_c12_std_b2_pw1_s, iints_micro_c12_std_b2_pw1_b, 1, uB);
    iints_micro_c12_std_dw_causal_conv1d_int8(uB, iints_micro_c12_std_b2_dw2_w_q, iints_micro_c12_std_b2_dw2_s, iints_micro_c12_std_b2_dw2_b, 3, uA);
    iints_micro_c12_std_pw_conv1d_int8(uA, 12, 12, iints_micro_c12_std_b2_pw2_w_q, iints_micro_c12_std_b2_pw2_s, iints_micro_c12_std_b2_pw2_b, 0, uB);
    for (int i = 0; i < 144; ++i) uA[i] = iints_micro_c12_std_reluf(uB[i] + h1[i]);
    iints_micro_c12_std_se_gate_int8(uA, iints_micro_c12_std_se2_1_w_q, iints_micro_c12_std_se2_1_s, iints_micro_c12_std_se2_1_b, iints_micro_c12_std_se2_2_w_q, iints_micro_c12_std_se2_2_s, iints_micro_c12_std_se2_2_b, h2);

    for (int c = 0; c < 12; ++c) {
        feat[c] = h1[c * 12 + 11];
        feat[12 + c] = h2[c * 12 + 11];
    }
}

/* Complete single-tick causal maturation + prediction step with configurable [min_rho, max_rho]. */
static inline void iints_v2_online_step_physical_window_bounded(
    iints_v2_online_quarantined_state_t *st,
    uint32_t current_sec,
    const float raw_window[12][7],
    float min_rho,
    float max_rho,
    iints_micro_c12_std_forecast_t *out,
    iints_v2_gate_diag_t *out_diag,
    float out_rho[4]
) {
    static const uint32_t h_secs[4] = {900u, 1800u, 3600u, 5400u};
    static const float taus[3] = {0.05f, 0.50f, 0.95f};
    static const float level_w_div3[3] = {0.35064936f, 0.38961040f, 0.25974026f};

    float std_win[12][7];
    iints_v2_tdd_standardize_window_bounded(&st->tdd, raw_window, min_rho, max_rho, std_win, out_rho);
    const iints_v2_gate_diag_t diag = iints_v2_compute_gate_standardized(std_win);
    if (out_diag != NULL) *out_diag = diag;

    const float g_obs_now = std_win[11][0];
    const uint8_t raw_g_obs_valid = (isfinite(raw_window[11][0]) && raw_window[11][0] >= 20.0f && raw_window[11][0] <= 600.0f) ? 1u : 0u;
    const float gate_now = raw_g_obs_valid ? diag.gate : 1.0f;

    /* 1. Strictly causal maturation across 20-slot ring buffer */
    for (int h_i = 0; h_i < 4; ++h_i) {
        const uint32_t h_sec = h_secs[h_i];
        const uint8_t bit = (uint8_t)(1u << h_i);
        const float dsc = iints_micro_c12_std_delta_scales[h_i];

        for (int off = 0; off < IINTS_V2_ONLINE_RING_CAP; ++off) {
            const int s_idx = (int)((st->ring_write_idx + (uint32_t)off) % IINTS_V2_ONLINE_RING_CAP);
            if (!st->ring[s_idx].occupied || (st->ring[s_idx].matured_mask & bit) != 0u) continue;
            const uint32_t tgt_sec = st->ring[s_idx].origin_sec + h_sec;
            if (tgt_sec > current_sec) continue;
            st->ring[s_idx].matured_mask |= bit;
            if ((current_sec - tgt_sec) > 90u) continue;

            if (st->ring[s_idx].gate_origin >= 0.25f || gate_now >= 0.25f) {
                st->fault_updates_quarantined += 1u;
                continue;
            }

            const float miss_lo = (g_obs_now < st->ring[s_idx].pred_lo[h_i]) ? 1.0f : 0.0f;
            const float miss_hi = (g_obs_now > st->ring[s_idx].pred_hi[h_i]) ? 1.0f : 0.0f;
            st->cqr_lo[h_i] = iints_micro_c12_std_clampf(st->cqr_lo[h_i] + 0.40f * (miss_lo - 0.025f), -10.0f, 55.0f);
            st->cqr_hi[h_i] = iints_micro_c12_std_clampf(st->cqr_hi[h_i] + 0.40f * (miss_hi - 0.075f), -10.0f, 75.0f);

            const float *f_old = st->ring[s_idx].feat;
            const int r_base = 3 * h_i;
            float raw3[3];
            for (int q = 0; q < 3; ++q) {
                float acc = st->b_cur[r_base + q];
                for (int f = 0; f < IINTS_V2_ONLINE_FEAT_DIM; ++f) {
                    acc += st->w_cur[r_base + q][f] * f_old[f];
                }
                raw3[q] = acc;
            }
            const float sp0 = iints_micro_c12_std_softplusf(raw3[0]);
            const float sp2 = iints_micro_c12_std_softplusf(raw3[2]);
            const float sig0 = iints_micro_c12_std_sigmoidf(raw3[0]);
            const float sig2 = iints_micro_c12_std_sigmoidf(raw3[2]);

            const float d_pred[3] = {raw3[1] - sp0 - 1.0e-3f, raw3[1], raw3[1] + sp2 + 1.0e-3f};
            const float d_true = (g_obs_now - st->ring[s_idx].g_origin) / dsc;
            float grad_d[3];
            for (int q = 0; q < 3; ++q) {
                const float err = d_true - d_pred[q];
                float rg;
                if (err >= 0.0f) {
                    const float m = (err / 0.02f < 1.0f) ? (err / 0.02f) : 1.0f;
                    rg = -taus[q] * m;
                } else {
                    const float m = (-err / 0.02f < 1.0f) ? (-err / 0.02f) : 1.0f;
                    rg = (1.0f - taus[q]) * m;
                }
                grad_d[q] = rg * level_w_div3[q];
            }
            const float grad_u[3] = {
                iints_micro_c12_std_clampf(-grad_d[0] * sig0, -1.0f, 1.0f),
                iints_micro_c12_std_clampf(grad_d[0] + grad_d[1] + grad_d[2], -1.0f, 1.0f),
                iints_micro_c12_std_clampf(grad_d[2] * sig2, -1.0f, 1.0f)
            };

            float norm_sq = 0.0f;
            for (int f = 0; f < IINTS_V2_ONLINE_FEAT_DIM; ++f) norm_sq += f_old[f] * f_old[f];
            const float lr_w = 0.0035f / (1.0f + norm_sq);
            const float lr_b = 0.60f * 0.0035f;
            const float dw = lr_w * 0.08f;
            const float db = lr_b * 0.25f * 0.08f;

            for (int q = 0; q < 3; ++q) {
                const int row = r_base + q;
                for (int f = 0; f < IINTS_V2_ONLINE_FEAT_DIM; ++f) {
                    const float w0 = (float)iints_micro_c12_std_head_w_q[row * IINTS_V2_ONLINE_FEAT_DIM + f]
                                     * iints_micro_c12_std_head_s[row];
                    st->w_cur[row][f] = (1.0f - dw) * st->w_cur[row][f] + dw * w0 - lr_w * grad_u[q] * f_old[f];
                }
                st->b_cur[row] = (1.0f - db) * st->b_cur[row] + db * iints_micro_c12_std_head_b[row] - lr_b * grad_u[q];
            }
            st->updates_applied += 1u;
        }
    }

    /* 2. Causal forecast using adapted head + lazy fault specialist */
    float feat_now[IINTS_V2_ONLINE_FEAT_DIM];
    iints_v2_extract_micro_c12_std_features(std_win, feat_now);
    float qc_mgdl[4][3], lo_c[4], hi_c[4];

    for (int h = 0; h < 4; ++h) {
        float raw3[3];
        for (int q = 0; q < 3; ++q) {
            const int row = 3 * h + q;
            float acc = st->b_cur[row];
            for (int f = 0; f < IINTS_V2_ONLINE_FEAT_DIM; ++f) acc += st->w_cur[row][f] * feat_now[f];
            raw3[q] = acc;
        }
        const float d_med = raw3[1];
        const float d_lo = d_med - iints_micro_c12_std_softplusf(raw3[0]) - 1.0e-3f;
        const float d_hi = d_med + iints_micro_c12_std_softplusf(raw3[2]) + 1.0e-3f;
        const float dsc = iints_micro_c12_std_delta_scales[h];

        qc_mgdl[h][0] = iints_micro_c12_std_clampf(g_obs_now + d_lo * dsc, 20.0f, 600.0f);
        qc_mgdl[h][1] = iints_micro_c12_std_clampf(g_obs_now + d_med * dsc, 20.0f, 600.0f);
        qc_mgdl[h][2] = iints_micro_c12_std_clampf(g_obs_now + d_hi * dsc, 20.0f, 600.0f);
        lo_c[h] = iints_micro_c12_std_clampf(qc_mgdl[h][0] - st->cqr_lo[h], 20.0f, qc_mgdl[h][1]);
        hi_c[h] = iints_micro_c12_std_clampf(qc_mgdl[h][2] + st->cqr_hi[h], qc_mgdl[h][1], 600.0f);
    }

    if (diag.fault_branch_executed) {
        iints_nano_c8_fault_kd_forecast_t fc_f;
        iints_nano_c8_fault_kd_predict_standardized_window(std_win, &fc_f);
        const float gw = gate_now;
        const float wc = 1.0f - gw;
        for (int h = 0; h < 4; ++h) {
            const float q05 = wc * qc_mgdl[h][0] + gw * fc_f.quantiles_mgdl[h][0];
            const float q50 = wc * qc_mgdl[h][1] + gw * fc_f.quantiles_mgdl[h][1];
            const float q95 = wc * qc_mgdl[h][2] + gw * fc_f.quantiles_mgdl[h][2];
            out->quantiles_mgdl[h][0] = q05;
            out->quantiles_mgdl[h][1] = q50;
            out->quantiles_mgdl[h][2] = q95;
            out->median_mgdl[h] = q50;
            out->pi90_lower_mgdl[h] = wc * lo_c[h] + gw * fc_f.pi90_lower_mgdl[h];
            out->pi90_upper_mgdl[h] = wc * hi_c[h] + gw * fc_f.pi90_upper_mgdl[h];
            out->hypo_prob[h] = iints_micro_c12_std_hypo_prob_3q(q05, q50, q95, 70.0f);
        }
    } else {
        for (int h = 0; h < 4; ++h) {
            out->quantiles_mgdl[h][0] = qc_mgdl[h][0];
            out->quantiles_mgdl[h][1] = qc_mgdl[h][1];
            out->quantiles_mgdl[h][2] = qc_mgdl[h][2];
            out->median_mgdl[h] = qc_mgdl[h][1];
            out->pi90_lower_mgdl[h] = lo_c[h];
            out->pi90_upper_mgdl[h] = hi_c[h];
            out->hypo_prob[h] = iints_micro_c12_std_hypo_prob_3q(qc_mgdl[h][0], qc_mgdl[h][1], qc_mgdl[h][2], 70.0f);
        }
    }

    /* 3. Enqueue current tick into 20-slot circular buffer */
    const int slot_i = (int)(st->ring_write_idx % IINTS_V2_ONLINE_RING_CAP);
    st->ring[slot_i].origin_sec = current_sec;
    st->ring[slot_i].g_origin = g_obs_now;
    st->ring[slot_i].gate_origin = gate_now;
    for (int f = 0; f < IINTS_V2_ONLINE_FEAT_DIM; ++f) st->ring[slot_i].feat[f] = feat_now[f];
    for (int h = 0; h < 4; ++h) {
        st->ring[slot_i].pred_lo[h] = out->pi90_lower_mgdl[h];
        st->ring[slot_i].pred_hi[h] = out->pi90_upper_mgdl[h];
    }
    st->ring[slot_i].matured_mask = 0u;
    st->ring[slot_i].occupied = 1u;
    st->ring_write_idx += 1u;
}

/* Complete single-tick causal maturation + prediction step (adult default min_rho = 1.0f). */
static inline void iints_v2_online_step_physical_window(
    iints_v2_online_quarantined_state_t *st,
    uint32_t current_sec,
    const float raw_window[12][7],
    iints_micro_c12_std_forecast_t *out,
    iints_v2_gate_diag_t *out_diag,
    float out_rho[4]
) {
    iints_v2_online_step_physical_window_bounded(
        st,
        current_sec,
        raw_window,
        IINTS_V2_DEFAULT_MIN_RHO,
        IINTS_V2_DEFAULT_MAX_RHO,
        out,
        out_diag,
        out_rho
    );
}

#ifdef __cplusplus
}
#endif

#endif /* IINTS_MCU_V2_ONLINE_QUARANTINED_H */
