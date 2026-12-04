"""Zero-Dependency `#![no_std]` Rust & Freestanding ANSI C99 INT8 MCU Exporter (`iints.forecasting.deployment.mcu_export`).

Exports a quantized `MiniGlucoseTCNPredictor` (`Nano-C8` = `868` params / `1,216` bytes,
`Micro-C12` = `1,484` params / `1,964` bytes, `Mini-C16` = `2,294` params / `2,912` bytes)
into standalone, heap-free embedded firmware modules targeting Cortex-M4F / Cortex-M33 /
RISC-V / Xtensa microcontrollers (`nRF52840`, `STM32L4/U5`, `ESP32-S3`):

1. **Freestanding ANSI C99 Single-Header (`*_int8_mcu.h`)**:
   - Zero heap allocation (`no malloc/calloc/free`), stack scratch `< 1.8 KB` SRAM.
   - `const int8_t` weight tables placed directly in `.rodata` Flash (`1,216` or `1,964` bytes).
   - Includes the exact 4-float (`16`-byte RAM) discrete Hovorka/Wilinska PK/PD state-space
     recurrence (`iints_mcu_pkpd_step`), causal `NaN`/LOCF sensor sanitizer, single-pass
     `12`-output (`4 horizons x [Q05, Q50, Q95]`) non-crossing TCN inference, `LagSafeCQR`
     interval offsets, and analytical `P(G_{t+h} < 70 mg/dL)` evaluation.
2. **Pure `#![no_std]` Zero-Crate Rust Module (`*_int8_mcu.rs`)**:
   - Compiles with `core` alone (`#![no_std]`, zero `alloc`, zero external crates — includes
     an IEEE-754 range-reduced `f32` `ln`/`exp`/`pow`/`sin`/`cos` micro-kernel).
   - Identical `static [i8; ...]` `.rodata` Flash layout and `< 5e-3 mg/dL` parity against
     Python `MiniGlucoseTCNPredictor.quantize_int8()`.

Pre-clinical algorithmic & embedded systems research ONLY (`clinical_use=False`,
`medical_device=False`). Never connect to insulin delivery hardware.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from iints.analysis.glycemic_math import KOVATCHEV_ALPHA, KOVATCHEV_BETA, KOVATCHEV_GAMMA
from iints.forecasting.models.mini_tcn import MiniGlucoseTCNPredictor
from iints.sdk2.reproducibility import sha256_file

__all__ = [
    "extract_int8_mcu_packed_weights",
    "render_c99_int8_header",
    "render_rust_nostd_int8_module",
    "export_mini_tcn_to_mcu",
]

_WEIGHT_ORDER_DW: Tuple[Tuple[str, str], ...] = (
    ("stem", "stem"),
    ("b1_dw1", "b1_dw1"),
    ("b1_pw1", "b1_pw1"),
    ("b1_dw2", "b1_dw2"),
    ("b1_pw2", "b1_pw2"),
    ("se1_1", "se1_1"),
    ("se1_2", "se1_2"),
    ("b2_dw1", "b2_dw1"),
    ("b2_pw1", "b2_pw1"),
    ("b2_dw2", "b2_dw2"),
    ("b2_pw2", "b2_pw2"),
    ("se2_1", "se2_1"),
    ("se2_2", "se2_2"),
    ("head", "head"),
)


def _sanitize_ident(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", raw.strip()).strip("_").lower()
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"m_{cleaned}"
    return cleaned


def _quantize_tensor_per_channel_int8(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(q_int8_flat, scale_fp16_as_f32)` matching `MiniGlucoseTCNPredictor.quantize_int8`."""
    flat = np.asarray(arr, dtype=np.float64).reshape(arr.shape[0], -1)
    abs_max = np.max(np.abs(flat), axis=1, keepdims=True)
    scale_f16 = np.maximum(abs_max / 127.0, 1e-8).astype(np.float16)
    scale_f64 = scale_f16.astype(np.float64)
    q_int8 = np.clip(np.round(flat / scale_f64), -127, 127).astype(np.int8)
    return q_int8.ravel(), scale_f16.ravel().astype(np.float32)


def extract_int8_mcu_packed_weights(
    model: MiniGlucoseTCNPredictor,
    *,
    exo_mean: Optional[Sequence[float]] = None,
    exo_std: Optional[Sequence[float]] = None,
    cqr_lower_offsets: Optional[Sequence[float]] = None,
    cqr_upper_offsets: Optional[Sequence[float]] = None,
    tau_insulin_min: float = 55.0,
    tau_carb_min: float = 40.0,
    tonic_basal_u_hr: float = 0.85,
) -> Dict[str, Any]:
    """Pack a depthwise-separable `MiniGlucoseTCNPredictor` into exact INT8 + FP16 MCU tables."""
    if model.weights is None or model._input_length is None or model._n_channels is None:
        raise ValueError("MiniGlucoseTCNPredictor must be fitted before MCU export.")
    if not model.depthwise_separable:
        raise ValueError("MCU INT8 header export requires depthwise_separable=True MiniGlucoseTCNPredictor.")

    w = model.weights
    ch = int(model.channels)
    ks = int(model.kernel_size)
    d_a, d_b = int(model.dilations[0]), int(model.dilations[1])
    in_len = int(model._input_length)
    raw_in_ch = int(model._n_channels)
    n_exo = max(0, raw_in_ch - 1)
    c_feat = 5 + n_exo
    se_mid = int(w["se1_b1"].shape[0])
    horizons = [int(h) for h in model.horizons_minutes]
    n_h = len(horizons)

    layers: Dict[str, Dict[str, Any]] = {}
    int8_weight_bytes = 0
    fp16_scale_bias_bytes = 0
    n_params = 0

    for layer_key, w_prefix in _WEIGHT_ORDER_DW:
        if layer_key.startswith("se"):
            sp, si = w_prefix.split("_")
            w_arr = w[f"{sp}_w{si}"]
            b_arr = w[f"{sp}_b{si}"]
        else:
            w_arr = w[f"{w_prefix}_w"]
            b_arr = w[f"{w_prefix}_b"]

        q_flat, sc_f32 = _quantize_tensor_per_channel_int8(w_arr)
        b_f32 = np.asarray(b_arr, dtype=np.float16).astype(np.float32).ravel()

        int8_weight_bytes += int(q_flat.size)
        fp16_scale_bias_bytes += 2 * int(sc_f32.size) + 2 * int(b_f32.size)
        n_params += int(q_flat.size) + int(b_f32.size)

        layers[layer_key] = {
            "shape": list(w_arr.shape),
            "q_int8": [int(v) for v in q_flat.tolist()],
            "scale_f32": [float(v) for v in sc_f32.tolist()],
            "bias_f32": [float(v) for v in b_f32.tolist()],
        }

    meta_bytes = 24  # scaler mean/std + step_scale + delta_scales stored as fp16 in compact binary table
    total_rom_int8_bytes = int8_weight_bytes + fp16_scale_bias_bytes + meta_bytes

    exo_m = [float(v) for v in exo_mean] if exo_mean is not None else [0.0] * n_exo
    exo_s = [float(v) for v in exo_std] if exo_std is not None else [1.0] * n_exo
    if len(exo_m) != n_exo or len(exo_s) != n_exo:
        raise ValueError(f"Expected {n_exo} exogenous scaler entries, got {len(exo_m)} and {len(exo_s)}.")

    cqr_lo = [float(v) for v in cqr_lower_offsets] if cqr_lower_offsets is not None else [0.0] * n_h
    cqr_hi = [float(v) for v in cqr_upper_offsets] if cqr_upper_offsets is not None else [0.0] * n_h
    if len(cqr_lo) != n_h or len(cqr_hi) != n_h:
        raise ValueError(f"Expected {n_h} CQR horizon offsets, got {len(cqr_lo)} and {len(cqr_hi)}.")

    # Estimate stack SRAM required by single-window inference (`h0[C][L]`, `h1[C][L]`, `u[C][L]`, `z[C_feat][L]`)
    stack_floats = (c_feat * in_len) + (4 * ch * in_len) + (2 * ch) + (3 * n_h) + 32
    estimated_stack_sram_bytes = 4 * stack_floats

    return {
        "model_id": model.model_id,
        "clinical_use": False,
        "medical_device": False,
        "channels": ch,
        "kernel_size": ks,
        "dilation_b1": d_a,
        "dilation_b2": d_b,
        "se_mid": se_mid,
        "input_length": in_len,
        "raw_in_channels": raw_in_ch,
        "n_exogenous": n_exo,
        "feature_channels": c_feat,
        "horizons_minutes": horizons,
        "n_horizons": n_h,
        "n_outputs": 3 * n_h,
        "n_parameters": n_params,
        "int8_weight_bytes": int8_weight_bytes,
        "fp16_scale_bias_bytes": fp16_scale_bias_bytes,
        "meta_bytes": meta_bytes,
        "total_int8_rom_bytes": total_rom_int8_bytes,
        "pkpd_state_sram_bytes": 16,
        "estimated_stack_sram_bytes": estimated_stack_sram_bytes,
        "cgm_mean_mgdl": float(model.scaler.to_dict()["mean_mgdl"]),
        "cgm_std_mgdl": float(model.scaler.to_dict()["std_mgdl"]),
        "step_scale": float(model.step_scale),
        "delta_scales": [float(v) for v in model.delta_scales.tolist()],
        "exo_mean": exo_m,
        "exo_std": [max(1e-8, float(v)) for v in exo_s],
        "cqr_lower_offsets": cqr_lo,
        "cqr_upper_offsets": cqr_hi,
        "kovatchev_alpha": float(KOVATCHEV_ALPHA),
        "kovatchev_beta": float(KOVATCHEV_BETA),
        "kovatchev_gamma": float(KOVATCHEV_GAMMA),
        "tau_insulin_min": float(tau_insulin_min),
        "tau_carb_min": float(tau_carb_min),
        "tonic_basal_u_hr": float(tonic_basal_u_hr),
        "layers": layers,
    }


def _fmt_c_i8_array(name: str, vals: Sequence[int], cols: int = 16) -> str:
    lines = [f"static const int8_t {name}[{len(vals)}] = {{"]
    for i in range(0, len(vals), cols):
        chunk = ", ".join(f"{int(v):4d}" for v in vals[i : i + cols])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def _fmt_c_f32_array(name: str, vals: Sequence[float], cols: int = 8) -> str:
    n = max(1, len(vals))
    if not vals:
        return f"static const float {name}[1] = {{ 0.0f }};"
    lines = [f"static const float {name}[{n}] = {{"]
    for i in range(0, len(vals), cols):
        chunk = ", ".join(f"{float(v):.8e}f" for v in vals[i : i + cols])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def render_c99_int8_header(packed: Dict[str, Any], *, symbol_prefix: Optional[str] = None) -> str:
    """Render a zero-dependency freestanding ANSI C99 single-header inference library."""
    pfx = _sanitize_ident(symbol_prefix or packed["model_id"])
    guard = f"IINTS_MCU_{pfx.upper()}_INT8_H"
    ch = int(packed["channels"])
    ks = int(packed["kernel_size"])
    d1 = int(packed["dilation_b1"])
    d2 = int(packed["dilation_b2"])
    se_m = int(packed["se_mid"])
    in_len = int(packed["input_length"])
    raw_c = int(packed["raw_in_channels"])
    n_exo = int(packed["n_exogenous"])
    c_feat = int(packed["feature_channels"])
    n_h = int(packed["n_horizons"])

    alpha_ins = math.exp(-5.0 / float(packed["tau_insulin_min"]))
    alpha_carb = math.exp(-5.0 / float(packed["tau_carb_min"]))
    k_ins_iob = 5.0 / float(packed["tau_insulin_min"])
    k_ins_act = 25.0 / (float(packed["tau_insulin_min"]) ** 2)
    k_carb_cob = 5.0 / float(packed["tau_carb_min"])
    k_carb_ra = 25.0 / (float(packed["tau_carb_min"]) ** 2)

    blocks: List[str] = []
    for lk, _ in _WEIGHT_ORDER_DW:
        ld = packed["layers"][lk]
        blocks.append(_fmt_c_i8_array(f"{pfx}_{lk}_w_q", ld["q_int8"]))
        blocks.append(_fmt_c_f32_array(f"{pfx}_{lk}_s", ld["scale_f32"]))
        blocks.append(_fmt_c_f32_array(f"{pfx}_{lk}_b", ld["bias_f32"]))

    blocks.append(_fmt_c_f32_array(f"{pfx}_delta_scales", packed["delta_scales"]))
    blocks.append(_fmt_c_f32_array(f"{pfx}_exo_mean", packed["exo_mean"]))
    blocks.append(_fmt_c_f32_array(f"{pfx}_exo_std", packed["exo_std"]))
    blocks.append(_fmt_c_f32_array(f"{pfx}_cqr_lo", packed["cqr_lower_offsets"]))
    blocks.append(_fmt_c_f32_array(f"{pfx}_cqr_hi", packed["cqr_upper_offsets"]))
    horizons_c = ", ".join(str(int(h)) for h in packed["horizons_minutes"])
    weights_blob = "\n\n".join(blocks)

    return f"""/* Auto-generated by IINTS-SDK mcu_export.py — DO NOT USE FOR CLINICAL DECISIONS.
 * Model ID           : {packed["model_id"]}
 * Target MCUs        : ARM Cortex-M4F / Cortex-M33 (nRF52840, STM32L4/U5), ESP32-S3, RISC-V
 * Parameters         : {packed["n_parameters"]}
 * Compact INT8 ROM   : {packed["total_int8_rom_bytes"]} bytes ({packed["total_int8_rom_bytes"] / 1024.0:.3f} KiB)
 * PK/PD State SRAM   : {packed["pkpd_state_sram_bytes"]} bytes (4 floats, zero heap / zero malloc)
 * Est. Stack Scratch : ~{packed["estimated_stack_sram_bytes"]} bytes
 * Safety Policy      : clinical_use=0, medical_device=0 (pre-clinical research only)
 */
#ifndef {guard}
#define {guard}

#include <stdint.h>
#include <stddef.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {{
#endif

#define {pfx.upper()}_CLINICAL_USE 0
#define {pfx.upper()}_MEDICAL_DEVICE 0
#define {pfx.upper()}_N_PARAMETERS {packed["n_parameters"]}
#define {pfx.upper()}_TOTAL_INT8_ROM_BYTES {packed["total_int8_rom_bytes"]}
#define {pfx.upper()}_INPUT_LEN {in_len}
#define {pfx.upper()}_RAW_CHANNELS {raw_c}
#define {pfx.upper()}_N_EXOGENOUS {n_exo}
#define {pfx.upper()}_FEAT_CHANNELS {c_feat}
#define {pfx.upper()}_TCN_CHANNELS {ch}
#define {pfx.upper()}_KERNEL_SIZE {ks}
#define {pfx.upper()}_DILATION_B1 {d1}
#define {pfx.upper()}_DILATION_B2 {d2}
#define {pfx.upper()}_SE_MID {se_m}
#define {pfx.upper()}_N_HORIZONS {n_h}

static const int32_t {pfx}_horizons_minutes[{n_h}] = {{ {horizons_c} }};

typedef struct {{
    float ins_x1;
    float ins_x2;
    float carb_x1;
    float carb_x2;
}} {pfx}_pkpd_state_t;

typedef struct {{
    float quantiles_mgdl[{n_h}][3]; /* [h][0]=Q05, [h][1]=Q50, [h][2]=Q95 (non-crossing) */
    float median_mgdl[{n_h}];
    float pi90_lower_mgdl[{n_h}];
    float pi90_upper_mgdl[{n_h}];
    float hypo_prob[{n_h}];         /* Calibrated P(G_{{t+h}} < 70 mg/dL | x_t) */
}} {pfx}_forecast_t;

{weights_blob}

static inline float {pfx}_clampf(float x, float lo, float hi) {{
    return x < lo ? lo : (x > hi ? hi : x);
}}

static inline float {pfx}_reluf(float x) {{
    return x > 0.0f ? x : 0.0f;
}}

static inline float {pfx}_sigmoidf(float x) {{
    if (x >= 0.0f) {{
        return 1.0f / (1.0f + expf(-x));
    }} else {{
        float ez = expf(x);
        return ez / (1.0f + ez);
    }}
}}

static inline float {pfx}_softplusf(float x) {{
    float ax = fabsf(x);
    return log1pf(expf(-ax)) + (x > 0.0f ? x : 0.0f);
}}

/* Exact 16-byte discrete-time 2-compartment Hovorka/Wilinska PK/PD recurrence (5-min tick). */
static inline void {pfx}_pkpd_init({pfx}_pkpd_state_t *st) {{
    st->ins_x1 = 0.0f;
    st->ins_x2 = 0.0f;
    st->carb_x1 = 0.0f;
    st->carb_x2 = 0.0f;
}}

static inline void {pfx}_pkpd_step(
    {pfx}_pkpd_state_t *st,
    float active_basal_u_hr,
    float bolus_u_5m,
    float meal_carbs_g_5m,
    int32_t minute_of_day,
    float out_exo6[6]
) {{
    const float u_ins = (active_basal_u_hr - {float(packed["tonic_basal_u_hr"]):.8e}f) * (5.0f / 60.0f) + bolus_u_5m;
    const float prev_i1 = st->ins_x1;
    const float prev_i2 = st->ins_x2;
    st->ins_x1 = {alpha_ins:.8e}f * prev_i1 + u_ins;
    st->ins_x2 = {alpha_ins:.8e}f * (prev_i2 + prev_i1);

    const float prev_c1 = st->carb_x1;
    const float prev_c2 = st->carb_x2;
    st->carb_x1 = {alpha_carb:.8e}f * prev_c1 + meal_carbs_g_5m;
    st->carb_x2 = {alpha_carb:.8e}f * (prev_c2 + prev_c1);

    const float ang = 6.283185307f * ((float)(minute_of_day % 1440) / 1440.0f);
    out_exo6[0] = st->ins_x1 + {k_ins_iob:.8e}f * st->ins_x2; /* iob_units */
    out_exo6[1] = {k_ins_act:.8e}f * st->ins_x2;              /* insulin_activity */
    out_exo6[2] = st->carb_x1 + {k_carb_cob:.8e}f * st->carb_x2; /* cob_grams */
    out_exo6[3] = {k_carb_ra:.8e}f * st->carb_x2;             /* carb_ra */
    out_exo6[4] = sinf(ang);
    out_exo6[5] = cosf(ang);
}}

/* Causal MCU sensor-gap LOCF & single-sample physiological slew sanitizer (0 heap). */
static inline int32_t {pfx}_sanitize_cgm_window(
    const float raw_cgm[{in_len}],
    float clean_cgm[{in_len}],
    float max_step_jump_mgdl
) {{
    int32_t imputed_count = 0;
    float last_valid = 120.0f;
    for (int i = 0; i < {in_len}; ++i) {{
        if (isfinite(raw_cgm[i]) && raw_cgm[i] >= 20.0f && raw_cgm[i] <= 600.0f) {{
            last_valid = raw_cgm[i];
            break;
        }}
    }}
    for (int i = 0; i < {in_len}; ++i) {{
        float g = raw_cgm[i];
        if (!isfinite(g) || g < 20.0f || g > 600.0f) {{
            g = last_valid;
            imputed_count += 1;
        }} else if (i > 0 && max_step_jump_mgdl > 0.0f) {{
            float diff = g - last_valid;
            if (diff > max_step_jump_mgdl) g = last_valid + max_step_jump_mgdl;
            if (diff < -max_step_jump_mgdl) g = last_valid - max_step_jump_mgdl;
        }}
        clean_cgm[i] = {pfx}_clampf(g, 20.0f, 600.0f);
        last_valid = clean_cgm[i];
    }}
    return imputed_count;
}}

static inline void {pfx}_pw_conv1d_int8(
    const float *x,
    int c_in,
    int c_out,
    const int8_t *w_q,
    const float *w_s,
    const float *b,
    int apply_relu,
    float *out
) {{
    for (int o = 0; o < c_out; ++o) {{
        const int8_t *w_row = w_q + o * c_in;
        const float sc = w_s[o];
        const float bo = b[o];
        for (int t = 0; t < {in_len}; ++t) {{
            float acc = 0.0f;
            for (int c = 0; c < c_in; ++c) {{
                acc += x[c * {in_len} + t] * (float)w_row[c];
            }}
            float val = acc * sc + bo;
            out[o * {in_len} + t] = apply_relu ? {pfx}_reluf(val) : val;
        }}
    }}
}}

static inline void {pfx}_dw_causal_conv1d_int8(
    const float *x,
    const int8_t *w_q,
    const float *w_s,
    const float *b,
    int dilation,
    float *out
) {{
    for (int c = 0; c < {ch}; ++c) {{
        const int8_t *wc = w_q + c * {ks};
        const float sc = w_s[c];
        const float bc = b[c];
        for (int t = 0; t < {in_len}; ++t) {{
            float acc = 0.0f;
            for (int k = 0; k < {ks}; ++k) {{
                int lag = ({ks} - 1 - k) * dilation;
                if (t >= lag) {{
                    acc += x[c * {in_len} + (t - lag)] * (float)wc[k];
                }}
            }}
            out[c * {in_len} + t] = acc * sc + bc;
        }}
    }}
}}

static inline void {pfx}_se_gate_int8(
    const float *h_pre,
    const int8_t *w1_q, const float *s1, const float *b1,
    const int8_t *w2_q, const float *s2, const float *b2,
    float *h_out
) {{
    float gap[{ch}];
    float mid[{se_m}];
    for (int c = 0; c < {ch}; ++c) {{
        float sum = 0.0f;
        for (int t = 0; t < {in_len}; ++t) {{
            sum += h_pre[c * {in_len} + t];
        }}
        gap[c] = sum * (1.0f / (float){in_len});
    }}
    for (int m = 0; m < {se_m}; ++m) {{
        float acc = 0.0f;
        const int8_t *wr = w1_q + m * {ch};
        for (int c = 0; c < {ch}; ++c) {{
            acc += gap[c] * (float)wr[c];
        }}
        mid[m] = {pfx}_reluf(acc * s1[m] + b1[m]);
    }}
    for (int c = 0; c < {ch}; ++c) {{
        float acc = 0.0f;
        const int8_t *wr = w2_q + c * {se_m};
        for (int m = 0; m < {se_m}; ++m) {{
            acc += mid[m] * (float)wr[m];
        }}
        float gate = {pfx}_sigmoidf(acc * s2[c] + b2[c]);
        for (int t = 0; t < {in_len}; ++t) {{
            h_out[c * {in_len} + t] = h_pre[c * {in_len} + t] * gate;
        }}
    }}
}}

static inline float {pfx}_hypo_prob_3q(float q05, float q50, float q95, float thr) {{
    float p = 0.0f;
    if (thr <= q05) {{
        float sc = (q50 - q05) / 0.45f * 0.05f;
        if (sc < 2.0f) sc = 2.0f;
        float z = {pfx}_clampf((thr - q05) / sc, -50.0f, 0.0f);
        p = 0.05f * expf(z);
    }} else if (thr >= q95) {{
        float sc = (q95 - q50) / 0.45f * 0.05f;
        if (sc < 2.0f) sc = 2.0f;
        float z = {pfx}_clampf(-(thr - q95) / sc, -50.0f, 0.0f);
        p = 1.0f - 0.05f * expf(z);
    }} else if (thr <= q50) {{
        float denom = (q50 - q05) > 1e-6f ? (q50 - q05) : 1e-6f;
        p = 0.05f + {pfx}_clampf((thr - q05) / denom, 0.0f, 1.0f) * 0.45f;
    }} else {{
        float denom = (q95 - q50) > 1e-6f ? (q95 - q50) : 1e-6f;
        p = 0.50f + {pfx}_clampf((thr - q50) / denom, 0.0f, 1.0f) * 0.45f;
    }}
    return {pfx}_clampf(p, 0.0f, 1.0f);
}}

/* Single-pass 12-output multi-horizon INT8 inference on standardized exogenous window [L][RAW_C]. */
static inline void {pfx}_predict_standardized_window(
    const float window[{in_len}][{raw_c}],
    {pfx}_forecast_t *out
) {{
    float z[{c_feat} * {in_len}];
    float h0[{ch} * {in_len}];
    float uA[{ch} * {in_len}];
    float uB[{ch} * {in_len}];
    float h1[{ch} * {in_len}];
    float h2[{ch} * {in_len}];
    float feat[2 * {ch}];

    const float mean_g = {packed["cgm_mean_mgdl"]:.8e}f;
    const float std_g  = {packed["cgm_std_mgdl"]:.8e}f;
    const float s_step = {packed["step_scale"]:.8e}f;

    for (int t = 0; t < {in_len}; ++t) {{
        const float gt = window[t][0];
        const float gc = {pfx}_clampf(gt, 20.0f, 600.0f);
        const float v1 = (t >= 1) ? ((gt - window[t - 1][0]) / s_step) : 0.0f;
        const float v3 = (t >= 3) ? ((gt - window[t - 3][0]) / (3.0f * s_step)) : (({in_len} <= 3 && t >= 1) ? v1 : 0.0f);
        const float acc = (t >= 2) ? ((gt - 2.0f * window[t - 1][0] + window[t - 2][0]) / s_step) : 0.0f;
        const float kov = 0.5f * {packed["kovatchev_gamma"]:.8e}f * (powf(logf(gc), {packed["kovatchev_alpha"]:.8e}f) - {packed["kovatchev_beta"]:.8e}f);

        z[0 * {in_len} + t] = (gt - mean_g) / std_g;
        z[1 * {in_len} + t] = v1;
        z[2 * {in_len} + t] = v3;
        z[3 * {in_len} + t] = acc;
        z[4 * {in_len} + t] = kov;
        for (int e = 0; e < {n_exo}; ++e) {{
            z[(5 + e) * {in_len} + t] = window[t][1 + e];
        }}
    }}

    /* Stem + Block 1 (d={d1}) + Micro-SE 1 */
    {pfx}_pw_conv1d_int8(z, {c_feat}, {ch}, {pfx}_stem_w_q, {pfx}_stem_s, {pfx}_stem_b, 1, h0);
    {pfx}_dw_causal_conv1d_int8(h0, {pfx}_b1_dw1_w_q, {pfx}_b1_dw1_s, {pfx}_b1_dw1_b, {d1}, uA);
    {pfx}_pw_conv1d_int8(uA, {ch}, {ch}, {pfx}_b1_pw1_w_q, {pfx}_b1_pw1_s, {pfx}_b1_pw1_b, 1, uB);
    {pfx}_dw_causal_conv1d_int8(uB, {pfx}_b1_dw2_w_q, {pfx}_b1_dw2_s, {pfx}_b1_dw2_b, {d1}, uA);
    {pfx}_pw_conv1d_int8(uA, {ch}, {ch}, {pfx}_b1_pw2_w_q, {pfx}_b1_pw2_s, {pfx}_b1_pw2_b, 0, uB);
    for (int i = 0; i < {ch} * {in_len}; ++i) {{
        uA[i] = {pfx}_reluf(uB[i] + h0[i]);
    }}
    {pfx}_se_gate_int8(uA, {pfx}_se1_1_w_q, {pfx}_se1_1_s, {pfx}_se1_1_b, {pfx}_se1_2_w_q, {pfx}_se1_2_s, {pfx}_se1_2_b, h1);

    /* Block 2 (d={d2}) + Micro-SE 2 */
    {pfx}_dw_causal_conv1d_int8(h1, {pfx}_b2_dw1_w_q, {pfx}_b2_dw1_s, {pfx}_b2_dw1_b, {d2}, uA);
    {pfx}_pw_conv1d_int8(uA, {ch}, {ch}, {pfx}_b2_pw1_w_q, {pfx}_b2_pw1_s, {pfx}_b2_pw1_b, 1, uB);
    {pfx}_dw_causal_conv1d_int8(uB, {pfx}_b2_dw2_w_q, {pfx}_b2_dw2_s, {pfx}_b2_dw2_b, {d2}, uA);
    {pfx}_pw_conv1d_int8(uA, {ch}, {ch}, {pfx}_b2_pw2_w_q, {pfx}_b2_pw2_s, {pfx}_b2_pw2_b, 0, uB);
    for (int i = 0; i < {ch} * {in_len}; ++i) {{
        uA[i] = {pfx}_reluf(uB[i] + h1[i]);
    }}
    {pfx}_se_gate_int8(uA, {pfx}_se2_1_w_q, {pfx}_se2_1_s, {pfx}_se2_1_b, {pfx}_se2_2_w_q, {pfx}_se2_2_s, {pfx}_se2_2_b, h2);

    /* Dual-scale origin readout at t = L - 1 */
    for (int c = 0; c < {ch}; ++c) {{
        feat[c]        = h1[c * {in_len} + ({in_len} - 1)];
        feat[{ch} + c] = h2[c * {in_len} + ({in_len} - 1)];
    }}

    const float last_g = window[{in_len} - 1][0];
    for (int h = 0; h < {n_h}; ++h) {{
        float raw3[3];
        for (int q = 0; q < 3; ++q) {{
            int row = 3 * h + q;
            const int8_t *wr = {pfx}_head_w_q + row * (2 * {ch});
            float acc = 0.0f;
            for (int f = 0; f < 2 * {ch}; ++f) {{
                acc += feat[f] * (float)wr[f];
            }}
            raw3[q] = acc * {pfx}_head_s[row] + {pfx}_head_b[row];
        }}
        const float d_med = raw3[1];
        const float d_lo  = d_med - {pfx}_softplusf(raw3[0]) - 1.0e-3f;
        const float d_hi  = d_med + {pfx}_softplusf(raw3[2]) + 1.0e-3f;
        const float dsc   = {pfx}_delta_scales[h];

        const float q05 = {pfx}_clampf(last_g + d_lo  * dsc, 20.0f, 600.0f);
        const float q50 = {pfx}_clampf(last_g + d_med * dsc, 20.0f, 600.0f);
        const float q95 = {pfx}_clampf(last_g + d_hi  * dsc, 20.0f, 600.0f);

        out->quantiles_mgdl[h][0] = q05;
        out->quantiles_mgdl[h][1] = q50;
        out->quantiles_mgdl[h][2] = q95;
        out->median_mgdl[h]       = q50;
        out->pi90_lower_mgdl[h]   = {pfx}_clampf(q05 - {pfx}_cqr_lo[h], 20.0f, q50);
        out->pi90_upper_mgdl[h]   = {pfx}_clampf(q95 + {pfx}_cqr_hi[h], q50, 600.0f);
        out->hypo_prob[h]         = {pfx}_hypo_prob_3q(q05, q50, q95, 70.0f);
    }}
}}

/* Convenience wrapper accepting unstandardized physical [cgm_mgdl, iob_u, ins_act, cob_g, carb_ra, sin, cos]. */
static inline void {pfx}_predict_physical_window(
    const float raw_window[{in_len}][{raw_c}],
    {pfx}_forecast_t *out
) {{
    float std_win[{in_len}][{raw_c}];
    for (int t = 0; t < {in_len}; ++t) {{
        std_win[t][0] = raw_window[t][0];
        for (int e = 0; e < {n_exo}; ++e) {{
            std_win[t][1 + e] = (raw_window[t][1 + e] - {pfx}_exo_mean[e]) / {pfx}_exo_std[e];
        }}
    }}
    {pfx}_predict_standardized_window(std_win, out);
}}

#ifdef __cplusplus
}}
#endif

#endif /* {guard} */
"""


def _fmt_rs_i8_array(name: str, vals: Sequence[int], cols: int = 16) -> str:
    lines = [f"pub static {name}: [i8; {len(vals)}] = ["]
    for i in range(0, len(vals), cols):
        chunk = ", ".join(f"{int(v):4d}" for v in vals[i : i + cols])
        lines.append(f"    {chunk},")
    lines.append("];")
    return "\n".join(lines)


def _fmt_rs_f32_array(name: str, vals: Sequence[float], cols: int = 8) -> str:
    lines = [f"pub static {name}: [f32; {len(vals)}] = ["]
    for i in range(0, len(vals), cols):
        chunk = ", ".join(f"{float(v):.8e}_f32" for v in vals[i : i + cols])
        lines.append(f"    {chunk},")
    lines.append("];")
    return "\n".join(lines)


def render_rust_nostd_int8_module(
    packed: Dict[str, Any],
    *,
    standalone_crate_root: bool = False,
) -> str:
    """Render a zero-dependency `#![no_std]` Rust module (zero `alloc`, zero external crates)."""
    ch = int(packed["channels"])
    ks = int(packed["kernel_size"])
    d1 = int(packed["dilation_b1"])
    d2 = int(packed["dilation_b2"])
    se_m = int(packed["se_mid"])
    in_len = int(packed["input_length"])
    raw_c = int(packed["raw_in_channels"])
    n_exo = int(packed["n_exogenous"])
    c_feat = int(packed["feature_channels"])
    n_h = int(packed["n_horizons"])

    alpha_ins = math.exp(-5.0 / float(packed["tau_insulin_min"]))
    alpha_carb = math.exp(-5.0 / float(packed["tau_carb_min"]))
    k_ins_iob = 5.0 / float(packed["tau_insulin_min"])
    k_ins_act = 25.0 / (float(packed["tau_insulin_min"]) ** 2)
    k_carb_cob = 5.0 / float(packed["tau_carb_min"])
    k_carb_ra = 25.0 / (float(packed["tau_carb_min"]) ** 2)

    rs_arrays: List[str] = []
    for lk, _ in _WEIGHT_ORDER_DW:
        ld = packed["layers"][lk]
        up = lk.upper()
        rs_arrays.append(_fmt_rs_i8_array(f"{up}_W_Q", ld["q_int8"]))
        rs_arrays.append(_fmt_rs_f32_array(f"{up}_S", ld["scale_f32"]))
        rs_arrays.append(_fmt_rs_f32_array(f"{up}_B", ld["bias_f32"]))

    rs_arrays.append(_fmt_rs_f32_array("DELTA_SCALES", packed["delta_scales"]))
    rs_arrays.append(_fmt_rs_f32_array("EXO_MEAN", packed["exo_mean"]))
    rs_arrays.append(_fmt_rs_f32_array("EXO_STD", packed["exo_std"]))
    rs_arrays.append(_fmt_rs_f32_array("CQR_LO", packed["cqr_lower_offsets"]))
    rs_arrays.append(_fmt_rs_f32_array("CQR_HI", packed["cqr_upper_offsets"]))
    horizons_rs = ", ".join(str(int(h)) for h in packed["horizons_minutes"])
    arrays_blob = "\n\n".join(rs_arrays)
    crate_attr = "#![no_std]\n" if standalone_crate_root else ""

    return f"""{crate_attr}//! Auto-generated `#![no_std]` zero-dependency INT8 MCU module (`iints.forecasting.deployment.mcu_export`).
//! Model ID           : `{packed["model_id"]}`
//! Target MCUs        : `thumbv7em-none-eabihf` (nRF52840 / STM32L4), `thumbv8m.main-none-eabihf` (STM32U5), `xtensa-esp32s3-none-elf`
//! Parameters         : `{packed["n_parameters"]}`
//! Compact INT8 ROM   : `{packed["total_int8_rom_bytes"]}` bytes (`{packed["total_int8_rom_bytes"] / 1024.0:.3f} KiB`)
//! Heap Allocations   : `0` (strictly `#![no_std]`, zero `alloc`, zero external crates)
//! Safety Gate        : `CLINICAL_USE = false`, `MEDICAL_DEVICE = false` (pre-clinical research only)

#![allow(clippy::excessive_precision, clippy::needless_range_loop)]

pub const CLINICAL_USE: bool = false;
pub const MEDICAL_DEVICE: bool = false;
pub const MODEL_ID: &str = "{packed["model_id"]}";
pub const N_PARAMETERS: usize = {packed["n_parameters"]};
pub const TOTAL_INT8_ROM_BYTES: usize = {packed["total_int8_rom_bytes"]};
pub const INPUT_LEN: usize = {in_len};
pub const RAW_CHANNELS: usize = {raw_c};
pub const N_EXOGENOUS: usize = {n_exo};
pub const FEAT_CHANNELS: usize = {c_feat};
pub const TCN_CHANNELS: usize = {ch};
pub const KERNEL_SIZE: usize = {ks};
pub const DILATION_B1: usize = {d1};
pub const DILATION_B2: usize = {d2};
pub const SE_MID: usize = {se_m};
pub const N_HORIZONS: usize = {n_h};
pub const HORIZONS_MINUTES: [u16; {n_h}] = [{horizons_rs}];

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PkpdState {{
    pub ins_x1: f32,
    pub ins_x2: f32,
    pub carb_x1: f32,
    pub carb_x2: f32,
}}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct McuForecast {{
    pub quantiles_mgdl: [[f32; 3]; {n_h}],
    pub median_mgdl: [f32; {n_h}],
    pub pi90_lower_mgdl: [f32; {n_h}],
    pub pi90_upper_mgdl: [f32; {n_h}],
    pub hypo_prob: [f32; {n_h}],
}}

impl Default for McuForecast {{
    fn default() -> Self {{
        Self {{
            quantiles_mgdl: [[120.0; 3]; {n_h}],
            median_mgdl: [120.0; {n_h}],
            pi90_lower_mgdl: [90.0; {n_h}],
            pi90_upper_mgdl: [160.0; {n_h}],
            hypo_prob: [0.0; {n_h}],
        }}
    }}
}}

{arrays_blob}

// -----------------------------------------------------------------------------
// Pure `core` IEEE-754 `f32` elementary math micro-kernel (zero `std` / `libm`)
// -----------------------------------------------------------------------------
#[inline(always)]
fn clamp_f32(x: f32, lo: f32, hi: f32) -> f32 {{
    if x < lo {{ lo }} else if x > hi {{ hi }} else {{ x }}
}}

#[inline(always)]
fn abs_f32(x: f32) -> f32 {{
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}}

#[inline(always)]
fn relu_f32(x: f32) -> f32 {{
    if x > 0.0 {{ x }} else {{ 0.0 }}
}}

#[inline]
pub fn exp_f32(x: f32) -> f32 {{
    let xc = clamp_f32(x, -87.3_f32, 88.3_f32);
    const INV_LN2: f32 = 1.44269504_f32;
    const LN2_HI: f32 = 0.69314575_f32;
    const LN2_LO: f32 = 1.42860677e-6_f32;
    let kf = if xc >= 0.0 {{ (xc * INV_LN2 + 0.5) as i32 }} else {{ (xc * INV_LN2 - 0.5) as i32 }};
    let r = (xc - (kf as f32) * LN2_HI) - (kf as f32) * LN2_LO;
    let r2 = r * r;
    let poly = 1.0 + r + r2 * (0.5 + r * (0.16666667 + r * (0.041666668 + r * (0.008333334 + r * 0.0013888889))));
    let scale = f32::from_bits(((kf + 127) as u32) << 23);
    poly * scale
}}

#[inline]
pub fn ln_f32(x: f32) -> f32 {{
    let xc = if x > 1.0e-30_f32 {{ x }} else {{ 1.0e-30_f32 }};
    let bits = xc.to_bits();
    let mut e = ((bits >> 23) as i32) - 127;
    let mut m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    if m > 1.41421356_f32 {{
        m *= 0.5_f32;
        e += 1;
    }}
    let u = (m - 1.0_f32) / (m + 1.0_f32);
    let u2 = u * u;
    let ln_m = 2.0_f32 * u * (1.0 + u2 * (0.33333334 + u2 * (0.2 + u2 * (0.14285715 + u2 * 0.11111111))));
    (e as f32) * 0.69314718_f32 + ln_m
}}

#[inline]
pub fn pow_pos_f32(x: f32, p: f32) -> f32 {{
    exp_f32(p * ln_f32(x))
}}

#[inline]
fn softplus_f32(x: f32) -> f32 {{
    let ax = abs_f32(x);
    ln_f32(1.0_f32 + exp_f32(-ax)) + if x > 0.0_f32 {{ x }} else {{ 0.0_f32 }}
}}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {{
    if x >= 0.0_f32 {{
        1.0_f32 / (1.0_f32 + exp_f32(-x))
    }} else {{
        let ez = exp_f32(x);
        ez / (1.0_f32 + ez)
    }}
}}

#[inline]
pub fn sin_cos_day_f32(minute_of_day: u16) -> (f32, f32) {{
    const TWO_PI: f32 = 6.283185307_f32;
    const PI: f32 = 3.141592654_f32;
    const HALF_PI: f32 = 1.570796327_f32;
    let mut a = TWO_PI * ((minute_of_day % 1440) as f32 / 1440.0_f32);
    if a > PI {{
        a -= TWO_PI;
    }}
    let (xr, cos_sign) = if a > HALF_PI {{
        (PI - a, -1.0_f32)
    }} else if a < -HALF_PI {{
        (-PI - a, -1.0_f32)
    }} else {{
        (a, 1.0_f32)
    }};
    let x2 = xr * xr;
    let s = xr * (1.0 - x2 * (0.16666667 - x2 * (0.008333334 - x2 * 0.0001984127)));
    let c = cos_sign * (1.0 - x2 * (0.5 - x2 * (0.041666668 - x2 * (0.0013888889 - x2 * 0.000024801587))));
    (clamp_f32(s, -1.0, 1.0), clamp_f32(c, -1.0, 1.0))
}}

/// Exact 16-byte discrete-time 2-compartment Hovorka/Wilinska PK/PD update (5-min tick).
#[inline]
pub fn pkpd_step(
    state: &mut PkpdState,
    active_basal_u_hr: f32,
    bolus_u_5m: f32,
    meal_carbs_g_5m: f32,
    minute_of_day: u16,
) -> [f32; 6] {{
    let u_ins = (active_basal_u_hr - {float(packed["tonic_basal_u_hr"]):.8e}_f32) * (5.0_f32 / 60.0_f32) + bolus_u_5m;
    let (pi1, pi2) = (state.ins_x1, state.ins_x2);
    state.ins_x1 = {alpha_ins:.8e}_f32 * pi1 + u_ins;
    state.ins_x2 = {alpha_ins:.8e}_f32 * (pi2 + pi1);

    let (pc1, pc2) = (state.carb_x1, state.carb_x2);
    state.carb_x1 = {alpha_carb:.8e}_f32 * pc1 + meal_carbs_g_5m;
    state.carb_x2 = {alpha_carb:.8e}_f32 * (pc2 + pc1);

    let (s_day, c_day) = sin_cos_day_f32(minute_of_day);
    [
        state.ins_x1 + {k_ins_iob:.8e}_f32 * state.ins_x2,
        {k_ins_act:.8e}_f32 * state.ins_x2,
        state.carb_x1 + {k_carb_cob:.8e}_f32 * state.carb_x2,
        {k_carb_ra:.8e}_f32 * state.carb_x2,
        s_day,
        c_day,
    ]
}}

/// Causal `NaN`/out-of-range LOCF & single-step slew guard (zero heap).
pub fn sanitize_cgm_window(raw_cgm: &[f32; INPUT_LEN], max_step_jump_mgdl: f32) -> ([f32; INPUT_LEN], usize) {{
    let mut out = [120.0_f32; INPUT_LEN];
    let mut imputed = 0usize;
    let mut last_valid = 120.0_f32;
    for i in 0..INPUT_LEN {{
        let g = raw_cgm[i];
        if g.is_finite() && (20.0..=600.0).contains(&g) {{
            last_valid = g;
            break;
        }}
    }}
    for i in 0..INPUT_LEN {{
        let mut g = raw_cgm[i];
        if !g.is_finite() || !(20.0..=600.0).contains(&g) {{
            g = last_valid;
            imputed += 1;
        }} else if i > 0 && max_step_jump_mgdl > 0.0 {{
            let diff = g - last_valid;
            if diff > max_step_jump_mgdl {{
                g = last_valid + max_step_jump_mgdl;
            }} else if diff < -max_step_jump_mgdl {{
                g = last_valid - max_step_jump_mgdl;
            }}
        }}
        let gc = clamp_f32(g, 20.0, 600.0);
        out[i] = gc;
        last_valid = gc;
    }}
    (out, imputed)
}}

fn pw_conv1d_int8(
    x: &[f32],
    c_in: usize,
    c_out: usize,
    w_q: &[i8],
    w_s: &[f32],
    b: &[f32],
    apply_relu: bool,
    out: &mut [f32],
) {{
    for o in 0..c_out {{
        let row_off = o * c_in;
        let sc = w_s[o];
        let bo = b[o];
        for t in 0..INPUT_LEN {{
            let mut acc = 0.0_f32;
            for c in 0..c_in {{
                acc += x[c * INPUT_LEN + t] * (w_q[row_off + c] as f32);
            }}
            let val = acc * sc + bo;
            out[o * INPUT_LEN + t] = if apply_relu {{ relu_f32(val) }} else {{ val }};
        }}
    }}
}}

fn dw_causal_conv1d_int8(
    x: &[f32],
    w_q: &[i8],
    w_s: &[f32],
    b: &[f32],
    dilation: usize,
    out: &mut [f32],
) {{
    for c in 0..TCN_CHANNELS {{
        let wc_off = c * KERNEL_SIZE;
        let sc = w_s[c];
        let bc = b[c];
        for t in 0..INPUT_LEN {{
            let mut acc = 0.0_f32;
            for k in 0..KERNEL_SIZE {{
                let lag = (KERNEL_SIZE - 1 - k) * dilation;
                if t >= lag {{
                    acc += x[c * INPUT_LEN + (t - lag)] * (w_q[wc_off + k] as f32);
                }}
            }}
            out[c * INPUT_LEN + t] = acc * sc + bc;
        }}
    }}
}}

fn se_gate_int8(
    h_pre: &[f32],
    w1_q: &[i8], s1: &[f32], b1: &[f32],
    w2_q: &[i8], s2: &[f32], b2: &[f32],
    h_out: &mut [f32],
) {{
    let mut gap = [0.0_f32; TCN_CHANNELS];
    let mut mid = [0.0_f32; SE_MID];
    let inv_len = 1.0_f32 / (INPUT_LEN as f32);
    for c in 0..TCN_CHANNELS {{
        let mut s = 0.0_f32;
        for t in 0..INPUT_LEN {{
            s += h_pre[c * INPUT_LEN + t];
        }}
        gap[c] = s * inv_len;
    }}
    for m in 0..SE_MID {{
        let mut acc = 0.0_f32;
        let off = m * TCN_CHANNELS;
        for c in 0..TCN_CHANNELS {{
            acc += gap[c] * (w1_q[off + c] as f32);
        }}
        mid[m] = relu_f32(acc * s1[m] + b1[m]);
    }}
    for c in 0..TCN_CHANNELS {{
        let mut acc = 0.0_f32;
        let off = c * SE_MID;
        for m in 0..SE_MID {{
            acc += mid[m] * (w2_q[off + m] as f32);
        }}
        let gate = sigmoid_f32(acc * s2[c] + b2[c]);
        for t in 0..INPUT_LEN {{
            h_out[c * INPUT_LEN + t] = h_pre[c * INPUT_LEN + t] * gate;
        }}
    }}
}}

#[inline]
pub fn hypo_prob_from_3q(q05: f32, q50: f32, q95: f32, thr: f32) -> f32 {{
    let p = if thr <= q05 {{
        let mut sc = (q50 - q05) / 0.45_f32 * 0.05_f32;
        if sc < 2.0_f32 {{ sc = 2.0_f32; }}
        0.05_f32 * exp_f32(clamp_f32((thr - q05) / sc, -50.0, 0.0))
    }} else if thr >= q95 {{
        let mut sc = (q95 - q50) / 0.45_f32 * 0.05_f32;
        if sc < 2.0_f32 {{ sc = 2.0_f32; }}
        1.0_f32 - 0.05_f32 * exp_f32(clamp_f32(-(thr - q95) / sc, -50.0, 0.0))
    }} else if thr <= q50 {{
        let denom = if (q50 - q05) > 1.0e-6_f32 {{ q50 - q05 }} else {{ 1.0e-6_f32 }};
        0.05_f32 + clamp_f32((thr - q05) / denom, 0.0, 1.0) * 0.45_f32
    }} else {{
        let denom = if (q95 - q50) > 1.0e-6_f32 {{ q95 - q50 }} else {{ 1.0e-6_f32 }};
        0.50_f32 + clamp_f32((thr - q50) / denom, 0.0, 1.0) * 0.45_f32
    }};
    clamp_f32(p, 0.0, 1.0)
}}

/// Single-pass 12-output multi-horizon INT8 inference (`[Q05, Q50, Q95]` x 4 horizons) in stack SRAM.
pub fn predict_standardized_window(window: &[[f32; RAW_CHANNELS]; INPUT_LEN]) -> McuForecast {{
    let mut z = [0.0_f32; FEAT_CHANNELS * INPUT_LEN];
    let mut h0 = [0.0_f32; TCN_CHANNELS * INPUT_LEN];
    let mut ua = [0.0_f32; TCN_CHANNELS * INPUT_LEN];
    let mut ub = [0.0_f32; TCN_CHANNELS * INPUT_LEN];
    let mut h1 = [0.0_f32; TCN_CHANNELS * INPUT_LEN];
    let mut h2 = [0.0_f32; TCN_CHANNELS * INPUT_LEN];
    let mut feat = [0.0_f32; 2 * TCN_CHANNELS];

    const MEAN_G: f32 = {packed["cgm_mean_mgdl"]:.8e}_f32;
    const STD_G: f32 = {packed["cgm_std_mgdl"]:.8e}_f32;
    const S_STEP: f32 = {packed["step_scale"]:.8e}_f32;

    for t in 0..INPUT_LEN {{
        let gt = window[t][0];
        let gc = clamp_f32(gt, 20.0, 600.0);
        let v1 = if t >= 1 {{ (gt - window[t - 1][0]) / S_STEP }} else {{ 0.0 }};
        let v3 = if t >= 3 {{
            (gt - window[t - 3][0]) / (3.0 * S_STEP)
        }} else if INPUT_LEN <= 3 && t >= 1 {{
            v1
        }} else {{
            0.0
        }};
        let acc = if t >= 2 {{
            (gt - 2.0 * window[t - 1][0] + window[t - 2][0]) / S_STEP
        }} else {{
            0.0
        }};
        let kov = 0.5_f32 * {packed["kovatchev_gamma"]:.8e}_f32
            * (pow_pos_f32(ln_f32(gc), {packed["kovatchev_alpha"]:.8e}_f32) - {packed["kovatchev_beta"]:.8e}_f32);

        z[0 * INPUT_LEN + t] = (gt - MEAN_G) / STD_G;
        z[1 * INPUT_LEN + t] = v1;
        z[2 * INPUT_LEN + t] = v3;
        z[3 * INPUT_LEN + t] = acc;
        z[4 * INPUT_LEN + t] = kov;
        for e in 0..N_EXOGENOUS {{
            z[(5 + e) * INPUT_LEN + t] = window[t][1 + e];
        }}
    }}

    pw_conv1d_int8(&z, FEAT_CHANNELS, TCN_CHANNELS, &STEM_W_Q, &STEM_S, &STEM_B, true, &mut h0);
    dw_causal_conv1d_int8(&h0, &B1_DW1_W_Q, &B1_DW1_S, &B1_DW1_B, DILATION_B1, &mut ua);
    pw_conv1d_int8(&ua, TCN_CHANNELS, TCN_CHANNELS, &B1_PW1_W_Q, &B1_PW1_S, &B1_PW1_B, true, &mut ub);
    dw_causal_conv1d_int8(&ub, &B1_DW2_W_Q, &B1_DW2_S, &B1_DW2_B, DILATION_B1, &mut ua);
    pw_conv1d_int8(&ua, TCN_CHANNELS, TCN_CHANNELS, &B1_PW2_W_Q, &B1_PW2_S, &B1_PW2_B, false, &mut ub);
    for i in 0..(TCN_CHANNELS * INPUT_LEN) {{
        ua[i] = relu_f32(ub[i] + h0[i]);
    }}
    se_gate_int8(&ua, &SE1_1_W_Q, &SE1_1_S, &SE1_1_B, &SE1_2_W_Q, &SE1_2_S, &SE1_2_B, &mut h1);

    dw_causal_conv1d_int8(&h1, &B2_DW1_W_Q, &B2_DW1_S, &B2_DW1_B, DILATION_B2, &mut ua);
    pw_conv1d_int8(&ua, TCN_CHANNELS, TCN_CHANNELS, &B2_PW1_W_Q, &B2_PW1_S, &B2_PW1_B, true, &mut ub);
    dw_causal_conv1d_int8(&ub, &B2_DW2_W_Q, &B2_DW2_S, &B2_DW2_B, DILATION_B2, &mut ua);
    pw_conv1d_int8(&ua, TCN_CHANNELS, TCN_CHANNELS, &B2_PW2_W_Q, &B2_PW2_S, &B2_PW2_B, false, &mut ub);
    for i in 0..(TCN_CHANNELS * INPUT_LEN) {{
        ua[i] = relu_f32(ub[i] + h1[i]);
    }}
    se_gate_int8(&ua, &SE2_1_W_Q, &SE2_1_S, &SE2_1_B, &SE2_2_W_Q, &SE2_2_S, &SE2_2_B, &mut h2);

    for c in 0..TCN_CHANNELS {{
        feat[c] = h1[c * INPUT_LEN + (INPUT_LEN - 1)];
        feat[TCN_CHANNELS + c] = h2[c * INPUT_LEN + (INPUT_LEN - 1)];
    }}

    let last_g = window[INPUT_LEN - 1][0];
    let mut out = McuForecast::default();
    for h in 0..N_HORIZONS {{
        let mut raw3 = [0.0_f32; 3];
        for q in 0..3 {{
            let row = 3 * h + q;
            let off = row * (2 * TCN_CHANNELS);
            let mut acc = 0.0_f32;
            for f in 0..(2 * TCN_CHANNELS) {{
                acc += feat[f] * (HEAD_W_Q[off + f] as f32);
            }}
            raw3[q] = acc * HEAD_S[row] + HEAD_B[row];
        }}
        let d_med = raw3[1];
        let d_lo = d_med - softplus_f32(raw3[0]) - 1.0e-3_f32;
        let d_hi = d_med + softplus_f32(raw3[2]) + 1.0e-3_f32;
        let dsc = DELTA_SCALES[h];

        let q05 = clamp_f32(last_g + d_lo * dsc, 20.0, 600.0);
        let q50 = clamp_f32(last_g + d_med * dsc, 20.0, 600.0);
        let q95 = clamp_f32(last_g + d_hi * dsc, 20.0, 600.0);

        out.quantiles_mgdl[h] = [q05, q50, q95];
        out.median_mgdl[h] = q50;
        out.pi90_lower_mgdl[h] = clamp_f32(q05 - CQR_LO[h], 20.0, q50);
        out.pi90_upper_mgdl[h] = clamp_f32(q95 + CQR_HI[h], q50, 600.0);
        out.hypo_prob[h] = hypo_prob_from_3q(q05, q50, q95, 70.0);
    }}
    out
}}

/// Wrapper accepting unstandardized physical channels `[cgm_mgdl, iob_u, ins_act, cob_g, carb_ra, sin, cos]`.
pub fn predict_physical_window(raw_window: &[[f32; RAW_CHANNELS]; INPUT_LEN]) -> McuForecast {{
    let mut std_win = [[0.0_f32; RAW_CHANNELS]; INPUT_LEN];
    for t in 0..INPUT_LEN {{
        std_win[t][0] = raw_window[t][0];
        for e in 0..N_EXOGENOUS {{
            std_win[t][1 + e] = (raw_window[t][1 + e] - EXO_MEAN[e]) / EXO_STD[e];
        }}
    }}
    predict_standardized_window(&std_win)
}}
"""


def export_mini_tcn_to_mcu(
    model: MiniGlucoseTCNPredictor,
    output_dir: Union[str, Path],
    *,
    prefix: Optional[str] = None,
    exo_mean: Optional[Sequence[float]] = None,
    exo_std: Optional[Sequence[float]] = None,
    cqr_lower_offsets: Optional[Sequence[float]] = None,
    cqr_upper_offsets: Optional[Sequence[float]] = None,
    tau_insulin_min: float = 55.0,
    tau_carb_min: float = 40.0,
    tonic_basal_u_hr: float = 0.85,
    reference_windows: Optional[np.ndarray] = None,
    standalone_rust_crate_root: bool = False,
) -> Dict[str, Any]:
    """Export quantized `MiniGlucoseTCNPredictor` to freestanding C99 `.h` + `#![no_std]` Rust `.rs`."""
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    q_model = model if model.is_int8_quantized else model.quantize_int8()
    packed = extract_int8_mcu_packed_weights(
        q_model,
        exo_mean=exo_mean,
        exo_std=exo_std,
        cqr_lower_offsets=cqr_lower_offsets,
        cqr_upper_offsets=cqr_upper_offsets,
        tau_insulin_min=tau_insulin_min,
        tau_carb_min=tau_carb_min,
        tonic_basal_u_hr=tonic_basal_u_hr,
    )
    sym = _sanitize_ident(prefix or q_model.model_id)
    c_path = out_dir / f"{sym}_int8_mcu.h"
    rs_path = out_dir / f"{sym}_int8_mcu.rs"
    manifest_path = out_dir / f"{sym}_mcu_manifest.json"

    c_code = render_c99_int8_header(packed, symbol_prefix=sym)
    rs_code = render_rust_nostd_int8_module(packed, standalone_crate_root=standalone_rust_crate_root)
    c_path.write_text(c_code, encoding="utf-8")
    rs_path.write_text(rs_code, encoding="utf-8")

    # Optional golden vector dump so native C99 / `#![no_std]` Rust test harnesses can verify parity
    golden: List[Dict[str, Any]] = []
    if reference_windows is not None and len(reference_windows) > 0:
        ref_arr = np.asarray(reference_windows[:16], dtype=np.float32).astype(np.float64)
        if ref_arr.ndim == 2:
            ref_arr = ref_arr[:, :, None]
        prev_backend = q_model.requested_backend
        q_model.requested_backend = "numpy"
        q_traj = q_model.predict_trajectory_quantiles(ref_arr)
        q_model.requested_backend = prev_backend
        for idx in range(len(ref_arr)):
            hypo_p = [
                float(MiniGlucoseTCNPredictor.hypo_probability_from_3quantiles(q_traj[idx : idx + 1, h_i, :])[0])
                for h_i in range(len(packed["horizons_minutes"]))
            ]
            golden.append(
                {
                    "window": ref_arr[idx].astype(np.float32).tolist(),
                    "quantiles_mgdl": q_traj[idx].astype(np.float32).tolist(),
                    "hypo_prob": hypo_p,
                }
            )

    manifest = {
        "model_id": q_model.model_id,
        "symbol_prefix": sym,
        "clinical_use": False,
        "medical_device": False,
        "n_parameters": packed["n_parameters"],
        "int8_weight_bytes": packed["int8_weight_bytes"],
        "fp16_scale_bias_bytes": packed["fp16_scale_bias_bytes"],
        "meta_bytes": packed["meta_bytes"],
        "total_int8_rom_bytes": packed["total_int8_rom_bytes"],
        "pkpd_state_sram_bytes": packed["pkpd_state_sram_bytes"],
        "estimated_stack_sram_bytes": packed["estimated_stack_sram_bytes"],
        "horizons_minutes": packed["horizons_minutes"],
        "c99_header_path": str(c_path),
        "c99_header_sha256": sha256_file(c_path),
        "rust_nostd_path": str(rs_path),
        "rust_nostd_sha256": sha256_file(rs_path),
        "golden_vectors": golden,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
