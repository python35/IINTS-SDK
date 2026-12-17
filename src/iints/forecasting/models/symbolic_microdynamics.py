"""Ultra-Compact Symbolic CGM Microdynamics (`11p` & `61p`) and 25-Feature Causal Ridge (`A_niveau_CGM`).

Couples the validated CGM-only microdynamics forecasting family into `IINTS-SDK` under a
strict clean-room boundary (pure mathematical recurrences and frozen dyadic / `Q8`/`Q12`
coefficients only; zero personal identifiers or raw patient recordings):

1. **`Symbolic11pPredictor`** (`11` total scalar parameters: `1` filter gain `319/400 = 0.7975`,
   `8` latent quadratic-basis weights `W_11[2, 4]`, `2` latent biases `b_11[2]`; `12` bytes of
   streaming C99 state `(last, filter, velocity)`):
   - Evaluates `delta_h = A(s) * u + B(s) * u^2` with `u = h / 12` across `h = 1..12`
     (`+5 .. +60 min` in `5`-minute steps).
   - Supports both IEEE-754 `float64` (initialized from exact lossless dyadic rationals) and
     bit-exact `C99 Q8/Q12/Q16` integer arithmetic (`REF_GAIN = 52265`, `/144` rounded quadratic
     basis, guaranteed `< 0.1068 mg/dL` quantization discrepancy vs `binary64`).

2. **`SymbolicSparse61pPredictor`** (`61` total scalar parameters: `1` filter gain `319/400`,
   `48` direct horizon weights `W_61[12, 4]`, `12` biases `b_61[12]`; `12` bytes streaming state):
   - Evaluates `12` direct affine readouts over `phi(s) = [G, G - f, v, max(90 - G, 0)]` across
     `+5 .. +60 min` in `float64`, exact `fractions.Fraction`, or bit-exact `C99 Q8/Q12/Q16`
     (guaranteed `< 0.1354 mg/dL` quantization discrepancy vs `binary64`).

3. **`ANiveauCGM25Predictor`** (`25`-feature causal multi-scale slope-ratio + glucose-level
   standardized Ridge forecaster, `alpha = 200.0`, `324` readouts across `12` horizons):
   - Extracts `6` multi-scale slopes (`15..120 min`), `2` accelerations, `5` stabilized slope
     ratios (`eps = 0.35 mg/dL/min`), `3` rolling standard deviations, `2` amplitude/phase terms,
     `4` nonlinear slope-ratio deceleration gates, and `3` explicit glucose-level/hinge features.

Pre-clinical research and in-silico simulation software only (`clinical_use = False`,
`medical_device = False`). Validated native horizon range for `11p`/`61p`: `+5 .. +60 min`.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from iints.forecasting.models.base import WindowForecaster

__all__ = [
    "CLINICAL_USE",
    "MEDICAL_DEVICE",
    "SYMBOLIC_HORIZONS_MINUTES",
    "SYMBOLIC_GAIN_FILTER_RAT",
    "SYMBOLIC_GAIN_VELOCITY_RAT",
    "SYMBOLIC_GAIN_FILTER_FP64",
    "SYMBOLIC_GAIN_VELOCITY_FP64",
    "C99_Q8_SCALE",
    "C99_Q12_SCALE",
    "C99_REF_GAIN_Q16",
    "C99_LOW_Q8",
    "C99_HIGH_Q8",
    "C99_HINGE_90_Q8",
    "FROZEN_W11_FP64",
    "FROZEN_B11_FP64",
    "FROZEN_W11_Q12",
    "FROZEN_B11_Q8",
    "FROZEN_W61_FP64",
    "FROZEN_B61_FP64",
    "FROZEN_W61_Q12",
    "FROZEN_B61_Q8",
    "SymbolicState3FP64",
    "SymbolicState3Q8",
    "SymbolicState3Rat",
    "c99_rounded_shift",
    "c99_rounded_divide_144",
    "c99_clip_q8",
    "glucose_mgdl_to_q8",
    "symbolic_reset_fp64",
    "symbolic_update_fp64",
    "symbolic_features4_fp64",
    "symbolic_forecast_11p_fp64",
    "symbolic_forecast_61p_fp64",
    "symbolic_reset_q8",
    "symbolic_update_q8",
    "symbolic_features4_q8",
    "symbolic_forecast_11p_q8",
    "symbolic_forecast_61p_q8",
    "symbolic_reset_rat",
    "symbolic_update_rat",
    "symbolic_features4_rat",
    "symbolic_forecast_11p_rat",
    "symbolic_forecast_61p_rat",
    "symbolic_stream_series",
    "extract_causal_a_niveau_features25",
    "extract_causal_a_niveau_timeline25",
    "Symbolic11pPredictor",
    "SymbolicSparse61pPredictor",
    "ANiveauCGM25Predictor",
    "SYMBOLIC_GAIN_CTX_FAST_RAT",
    "SYMBOLIC_GAIN_CTX_SLOW_RAT",
    "SYMBOLIC_GAIN_CTX_FAST_FP64",
    "SYMBOLIC_GAIN_CTX_SLOW_FP64",
    "C99_CTX_SCALE_CARB_Q14",
    "C99_CTX_SCALE_INS_Q18",
    "C99_CTX_MAX_BASAL_Q18",
    "C99_CTX_MAX_BOLUS_Q18",
    "C99_CTX_MAX_CARBS_Q14",
    "C99_CTX_GUARD_BAND_Q8",
    "FROZEN_W133_FP64",
    "FROZEN_B133_FP64",
    "FROZEN_W133_Q14",
    "FROZEN_B133_Q8",
    "CAUSAL_MONO_W11_Q12",
    "CAUSAL_MONO_B11_Q8",
    "CAUSAL_MONO_W61_Q12",
    "CAUSAL_MONO_B61_Q8",
    "CAUSAL_MONO_W133_Q14",
    "CAUSAL_MONO_B133_Q8",
    "SymbolicContextState9FP64",
    "SymbolicContextState9FP",
    "SymbolicContextState9Rat",
    "c99_rounded_div5",
    "c99_rounded_div25",
    "c99_trunc_div25",
    "basal_u_to_q18",
    "bolus_u_to_q18",
    "carbs_g_to_q14",
    "symbolic_context_reset_fp64",
    "symbolic_context_update_fp64",
    "symbolic_context_features10_fp64",
    "symbolic_forecast_133p_fp64",
    "symbolic_context_reset_fp",
    "symbolic_context_update_fp",
    "symbolic_forecast_133p_q8",
    "symbolic_context_reset_rat",
    "symbolic_context_update_rat",
    "symbolic_context_features10_rat",
    "symbolic_forecast_133p_rat",
    "symbolic_context_stream_series",
    "c99_predictive_safety_shield_step",
    "c99_trunc_div11",
    "c99_physio_safe_shield_step",
    "project_symbolic_weights_monotone",
    "project_context_weights_causal",
    "audit_symbolic_scientific_validity",
    "SymbolicContext133pPredictor",
    "PredictiveSafetyShieldQ18",
    "PhysioSafePredictiveShieldQ18",
]

CLINICAL_USE: bool = False
MEDICAL_DEVICE: bool = False

SYMBOLIC_HORIZONS_MINUTES: Tuple[int, ...] = (5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60)
SYMBOLIC_GAIN_FILTER_RAT: Fraction = Fraction(319, 400)  # 0.7975
SYMBOLIC_GAIN_VELOCITY_RAT: Fraction = Fraction(1, 4)    # 0.25
SYMBOLIC_GAIN_FILTER_FP64: float = 0.7975
SYMBOLIC_GAIN_VELOCITY_FP64: float = 0.25
SYMBOLIC_CLIP_LOW_MGDL: float = 40.0
SYMBOLIC_CLIP_HIGH_MGDL: float = 400.0
SYMBOLIC_HINGE_MGDL: float = 90.0

C99_Q8_SCALE: int = 256
C99_Q12_SCALE: int = 4096
C99_REF_GAIN_Q16: int = 52265  # round(0.7975 * 65536)
C99_LOW_Q8: int = 40 * C99_Q8_SCALE   # 10240
C99_HIGH_Q8: int = 400 * C99_Q8_SCALE  # 102400
C99_HINGE_90_Q8: int = 90 * C99_Q8_SCALE  # 23040

# Exact lossless IEEE-754 binary64 dyadic rationals (numerator, denominator)
_FROZEN_W11_DYADIC: Tuple[Tuple[Tuple[int, int], ...], ...] = (
    (
        (-1762497263386851, 4503599627370496),
        (6466470402472617, 281474976710656),
        (-5202167168723755, 4503599627370496),
        (554656815934575, 140737488355328),
    ),
    (
        (1880140211652013, 72057594037927936),
        (-2497281182572063, 140737488355328),
        (-1461963536289377, 1125899906842624),
        (-3187899285690913, 2251799813685248),
    ),
)

_FROZEN_B11_DYADIC: Tuple[Tuple[int, int], ...] = (
    (991403879586193, 17592186044416),
    (-7861955578204607, 2251799813685248),
)

_FROZEN_W61_DYADIC: Tuple[Tuple[Tuple[int, int], ...], ...] = (
    (
        (-6121383292498177, 288230376151711744),
        (5161689771570963, 2251799813685248),
        (7365406748728783, 576460752303423488),
        (657871675998041, 4503599627370496),
    ),
    (
        (-3746615405222037, 72057594037927936),
        (4266584795873901, 1125899906842624),
        (-1791766826617129, 72057594037927936),
        (3131036908161041, 9007199254740992),
    ),
    (
        (-12156236101191, 140737488355328),
        (5574514685416445, 1125899906842624),
        (-5678693918143491, 36028797018963968),
        (2887379381708165, 4503599627370496),
    ),
    (
        (-8821316777883959, 72057594037927936),
        (3269001381414301, 562949953421312),
        (-3219606506859701, 9007199254740992),
        (277182090294997, 281474976710656),
    ),
    (
        (-2850219788008109, 18014398509481984),
        (7253660410505897, 1125899906842624),
        (-5530044422527195, 9007199254740992),
        (1525545001314737, 1125899906842624),
    ),
    (
        (-108535351512165, 562949953421312),
        (973282593056319, 140737488355328),
        (-1034781331003915, 1125899906842624),
        (7688914378696711, 4503599627370496),
    ),
    (
        (-2030863250290683, 9007199254740992),
        (8141969940107759, 1125899906842624),
        (-5642705991990859, 4503599627370496),
        (8993030457218007, 4503599627370496),
    ),
    (
        (-2310166394222403, 9007199254740992),
        (8200239817336701, 1125899906842624),
        (-3521062045590327, 2251799813685248),
        (4949367926390879, 2251799813685248),
    ),
    (
        (-2572633028229363, 9007199254740992),
        (7897451142968573, 1125899906842624),
        (-8119267002438589, 4503599627370496),
        (1307305154664145, 562949953421312),
    ),
    (
        (-5617986313324285, 18014398509481984),
        (7430032155929261, 1125899906842624),
        (-4465863769812431, 2251799813685248),
        (667805283276491, 281474976710656),
    ),
    (
        (-6036247017576681, 18014398509481984),
        (6889286305511587, 1125899906842624),
        (-4752960165198059, 2251799813685248),
        (1331895624426713, 562949953421312),
    ),
    (
        (-1602075237619261, 4503599627370496),
        (6354739338552381, 1125899906842624),
        (-2472273771520187, 1125899906842624),
        (5202909989167591, 2251799813685248),
    ),
)

_FROZEN_B61_DYADIC: Tuple[Tuple[int, int], ...] = (
    (216736327613603, 70368744177664),
    (8488421868686039, 1125899906842624),
    (7038491545903893, 562949953421312),
    (2490562833587203, 140737488355328),
    (6430868039802059, 281474976710656),
    (7829361902567367, 281474976710656),
    (4576849794495899, 140737488355328),
    (5208334884862511, 140737488355328),
    (2902227598340481, 70368744177664),
    (3172224009763997, 70368744177664),
    (853068047381681, 17592186044416),
    (3626113528051537, 70368744177664),
)

FROZEN_W11_RAT: Tuple[Tuple[Fraction, ...], ...] = tuple(
    tuple(Fraction(n, d) for n, d in row) for row in _FROZEN_W11_DYADIC
)
FROZEN_B11_RAT: Tuple[Fraction, ...] = tuple(Fraction(n, d) for n, d in _FROZEN_B11_DYADIC)

FROZEN_W61_RAT: Tuple[Tuple[Fraction, ...], ...] = tuple(
    tuple(Fraction(n, d) for n, d in row) for row in _FROZEN_W61_DYADIC
)
FROZEN_B61_RAT: Tuple[Fraction, ...] = tuple(Fraction(n, d) for n, d in _FROZEN_B61_DYADIC)

FROZEN_W11_FP64: np.ndarray = np.array(
    [[n / d for n, d in row] for row in _FROZEN_W11_DYADIC],
    dtype=np.float64,
)
FROZEN_B11_FP64: np.ndarray = np.array(
    [n / d for n, d in _FROZEN_B11_DYADIC],
    dtype=np.float64,
)

FROZEN_W61_FP64: np.ndarray = np.array(
    [[n / d for n, d in row] for row in _FROZEN_W61_DYADIC],
    dtype=np.float64,
)
FROZEN_B61_FP64: np.ndarray = np.array(
    [n / d for n, d in _FROZEN_B61_DYADIC],
    dtype=np.float64,
)

# Exact C99 Q12 / Q8 integer tables (`microdynamics_refinement_{11,61}_q8_q12.h`)
FROZEN_W11_Q12: Tuple[Tuple[int, int, int, int], ...] = (
    (-1603, 94100, -4731, 16143),
    (107, -72680, -5319, -5799),
)
FROZEN_B11_Q8: Tuple[int, int] = (14427, -894)

FROZEN_W61_Q12: Tuple[Tuple[int, int, int, int], ...] = (
    (-87, 9389, 52, 598),
    (-213, 15522, -102, 1424),
    (-354, 20280, -646, 2626),
    (-501, 23785, -1464, 4034),
    (-648, 26389, -2515, 5550),
    (-790, 28326, -3765, 6993),
    (-924, 29620, -5132, 8179),
    (-1051, 29832, -6405, 9003),
    (-1170, 28731, -7384, 9512),
    (-1277, 27030, -8123, 9718),
    (-1372, 25063, -8646, 9691),
    (-1457, 23118, -8994, 9464),
)
FROZEN_B61_Q8: Tuple[int, ...] = (
    788,
    1930,
    3201,
    4530,
    5849,
    7121,
    8325,
    9474,
    10558,
    11540,
    12414,
    13192,
)

_U12_BASIS_FP64: np.ndarray = np.arange(1, 13, dtype=np.float64) / 12.0
_QUAD_BASIS_FP64: np.ndarray = np.vstack([_U12_BASIS_FP64, np.square(_U12_BASIS_FP64)])  # (2, 12)


@dataclass(frozen=True)
class SymbolicState3FP64:
    """3-scalar streaming microdynamics state `(last, filter, velocity)` in `float64`."""

    last: float
    filter: float
    velocity: float


@dataclass(frozen=True)
class SymbolicState3Q8:
    """12-byte C99 `int32_t` Q8 streaming microdynamics state `(last, filter, velocity)`."""

    last: int
    filter: int
    velocity: int


@dataclass(frozen=True)
class SymbolicState3Rat:
    """Exact rational 3-state microdynamics state `(last, filter, velocity)` for formal parity."""

    last: Fraction
    filter: Fraction
    velocity: Fraction


def c99_rounded_shift(value: int, bits: int) -> int:
    """Bit-exact C99 symmetric-half-away-from-zero `rounded_shift(value, bits)` (`bits >= 1`)."""
    iv = int(value)
    b = int(bits)
    half = 1 << (b - 1)
    if iv < 0:
        return -(((-iv) + half) >> b)
    return (iv + half) >> b


def c99_rounded_divide_144(value: int) -> int:
    """Bit-exact C99 symmetric-half-away-from-zero integer division by `144` (`12^2`)."""
    iv = int(value)
    if iv < 0:
        return -(((-iv) + 72) // 144)
    return (iv + 72) // 144


def c99_clip_q8(value: int) -> int:
    """Bit-exact C99 output clamp to `[10240, 102400]` (`[40.0, 400.0] mg/dL` in Q8)."""
    iv = int(value)
    if iv < C99_LOW_Q8:
        return C99_LOW_Q8
    if iv > C99_HIGH_Q8:
        return C99_HIGH_Q8
    return iv


def glucose_mgdl_to_q8(glucose_mgdl: float) -> int:
    """Quantize a physical glucose measurement in `mg/dL` to clamped Q8 `[10240, 102400]`."""
    g_clamped = min(SYMBOLIC_CLIP_HIGH_MGDL, max(SYMBOLIC_CLIP_LOW_MGDL, float(glucose_mgdl)))
    return c99_clip_q8(int(np.rint(g_clamped * C99_Q8_SCALE)))


def symbolic_reset_fp64(glucose_mgdl: float) -> SymbolicState3FP64:
    g = float(glucose_mgdl)
    return SymbolicState3FP64(last=g, filter=g, velocity=0.0)


def symbolic_update_fp64(state: SymbolicState3FP64, glucose_mgdl: float) -> SymbolicState3FP64:
    g = float(glucose_mgdl)
    filt = state.filter + SYMBOLIC_GAIN_FILTER_FP64 * (g - state.filter)
    vel = state.velocity + SYMBOLIC_GAIN_VELOCITY_FP64 * ((g - state.last) - state.velocity)
    return SymbolicState3FP64(last=g, filter=filt, velocity=vel)


def symbolic_features4_fp64(state: SymbolicState3FP64) -> np.ndarray:
    low = SYMBOLIC_HINGE_MGDL - state.last
    return np.array(
        [state.last, state.last - state.filter, state.velocity, low if low > 0.0 else 0.0],
        dtype=np.float64,
    )


def symbolic_forecast_11p_fp64(
    state: SymbolicState3FP64,
    w11: np.ndarray = FROZEN_W11_FP64,
    b11: np.ndarray = FROZEN_B11_FP64,
) -> np.ndarray:
    """Return 12-horizon `+5..+60 min` clipped forecasts in `mg/dL` using `Symbolic 11p`."""
    phi = symbolic_features4_fp64(state)
    ab = phi @ w11.T + b11  # (2,)
    offsets = ab @ _QUAD_BASIS_FP64  # (12,)
    return np.clip(state.last + offsets, SYMBOLIC_CLIP_LOW_MGDL, SYMBOLIC_CLIP_HIGH_MGDL)


def symbolic_forecast_61p_fp64(
    state: SymbolicState3FP64,
    w61: np.ndarray = FROZEN_W61_FP64,
    b61: np.ndarray = FROZEN_B61_FP64,
) -> np.ndarray:
    """Return 12-horizon `+5..+60 min` clipped forecasts in `mg/dL` using `SymbolicSparse 61p`."""
    phi = symbolic_features4_fp64(state)
    offsets = phi @ w61.T + b61  # (12,)
    return np.clip(state.last + offsets, SYMBOLIC_CLIP_LOW_MGDL, SYMBOLIC_CLIP_HIGH_MGDL)


def symbolic_reset_q8(glucose_q8: int) -> SymbolicState3Q8:
    gq = int(glucose_q8)
    return SymbolicState3Q8(last=gq, filter=gq, velocity=0)


def symbolic_update_q8(state: SymbolicState3Q8, glucose_q8: int) -> SymbolicState3Q8:
    gq = int(glucose_q8)
    filt = state.filter + c99_rounded_shift(C99_REF_GAIN_Q16 * (gq - state.filter), 16)
    vel = state.velocity + c99_rounded_shift(gq - state.last - state.velocity, 2)
    return SymbolicState3Q8(last=gq, filter=filt, velocity=vel)


def symbolic_features4_q8(state: SymbolicState3Q8) -> Tuple[int, int, int, int]:
    low = C99_HINGE_90_Q8 - state.last
    return (state.last, state.last - state.filter, state.velocity, low if low > 0 else 0)


def _c99_linear_head_q8(
    feat_q8: Tuple[int, int, int, int],
    weights_q12_row: Sequence[int],
    bias_q8: int,
) -> int:
    acc_q20 = (
        feat_q8[0] * int(weights_q12_row[0])
        + feat_q8[1] * int(weights_q12_row[1])
        + feat_q8[2] * int(weights_q12_row[2])
        + feat_q8[3] * int(weights_q12_row[3])
    )
    return int(bias_q8) + c99_rounded_shift(acc_q20, 12)


def symbolic_forecast_11p_q8(
    state: SymbolicState3Q8,
    w11_q12: Sequence[Sequence[int]] = FROZEN_W11_Q12,
    b11_q8: Sequence[int] = FROZEN_B11_Q8,
) -> Tuple[int, ...]:
    """Return 12-horizon `+5..+60 min` bit-exact C99 Q8 integer forecasts for `Symbolic 11p`."""
    feat = symbolic_features4_q8(state)
    a_q8 = _c99_linear_head_q8(feat, w11_q12[0], b11_q8[0])
    b_q8 = _c99_linear_head_q8(feat, w11_q12[1], b11_q8[1])
    out: List[int] = []
    for step in range(1, 13):
        numerator = (12 * step) * a_q8 + (step * step) * b_q8
        offset_q8 = c99_rounded_divide_144(numerator)
        out.append(c99_clip_q8(state.last + offset_q8))
    return tuple(out)


def symbolic_forecast_61p_q8(
    state: SymbolicState3Q8,
    w61_q12: Sequence[Sequence[int]] = FROZEN_W61_Q12,
    b61_q8: Sequence[int] = FROZEN_B61_Q8,
) -> Tuple[int, ...]:
    """Return 12-horizon `+5..+60 min` bit-exact C99 Q8 integer forecasts for `SymbolicSparse 61p`."""
    feat = symbolic_features4_q8(state)
    return tuple(
        c99_clip_q8(state.last + _c99_linear_head_q8(feat, w61_q12[h], b61_q8[h]))
        for h in range(12)
    )


def symbolic_reset_rat(glucose: Fraction) -> SymbolicState3Rat:
    g = Fraction(glucose)
    return SymbolicState3Rat(last=g, filter=g, velocity=Fraction(0, 1))


def symbolic_update_rat(state: SymbolicState3Rat, glucose: Fraction) -> SymbolicState3Rat:
    g = Fraction(glucose)
    filt = state.filter + SYMBOLIC_GAIN_FILTER_RAT * (g - state.filter)
    vel = state.velocity + SYMBOLIC_GAIN_VELOCITY_RAT * ((g - state.last) - state.velocity)
    return SymbolicState3Rat(last=g, filter=filt, velocity=vel)


def symbolic_features4_rat(state: SymbolicState3Rat) -> Tuple[Fraction, Fraction, Fraction, Fraction]:
    low = Fraction(90, 1) - state.last
    hinge = low if low > 0 else Fraction(0, 1)
    return (state.last, state.last - state.filter, state.velocity, hinge)


def _clip_rat(val: Fraction) -> Fraction:
    if val < Fraction(40, 1):
        return Fraction(40, 1)
    if val > Fraction(400, 1):
        return Fraction(400, 1)
    return val


def symbolic_forecast_11p_rat(state: SymbolicState3Rat) -> Tuple[Fraction, ...]:
    """Exact rational 12-horizon forecast matching Lean 4 `symForecast11Rat`."""
    feat = symbolic_features4_rat(state)
    a_lat = FROZEN_B11_RAT[0] + sum((feat[j] * FROZEN_W11_RAT[0][j] for j in range(4)), Fraction(0, 1))
    b_lat = FROZEN_B11_RAT[1] + sum((feat[j] * FROZEN_W11_RAT[1][j] for j in range(4)), Fraction(0, 1))
    out: List[Fraction] = []
    for step in range(1, 13):
        u = Fraction(step, 12)
        out.append(_clip_rat(state.last + a_lat * u + b_lat * u * u))
    return tuple(out)


def symbolic_forecast_61p_rat(state: SymbolicState3Rat) -> Tuple[Fraction, ...]:
    """Exact rational 12-horizon forecast matching Lean 4 `symForecast61Rat`."""
    feat = symbolic_features4_rat(state)
    out: List[Fraction] = []
    for h in range(12):
        delta = FROZEN_B61_RAT[h] + sum((feat[j] * FROZEN_W61_RAT[h][j] for j in range(4)), Fraction(0, 1))
        out.append(_clip_rat(state.last + delta))
    return tuple(out)


def symbolic_stream_series(
    glucose_mgdl: Sequence[float] | np.ndarray,
    *,
    variant: Literal["11p", "61p"] = "11p",
    fixed_point_q8: bool = False,
    time_minutes: Optional[Sequence[float] | np.ndarray] = None,
    max_step_gap_minutes: float = 7.5,
    w_override_fp64: Optional[np.ndarray] = None,
    b_override_fp64: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causally stream a 1-D CGM series with automatic segment-gap resets.

    Parameters
    ----------
    glucose_mgdl : array-like of shape `(N,)`
        Observed CGM values in `mg/dL` (`NaN` entries denote missing sensor ticks).
    variant : `{"11p", "61p"}`
        Selects the `11`-parameter quadratic-basis model or `61`-parameter 12-head model.
    fixed_point_q8 : bool, default `False`
        When `True`, executes bit-exact `C99 Q8/Q12/Q16` integer arithmetic (`1 / 256 mg/dL` LSB).
    time_minutes : optional array-like of shape `(N,)`
        Monotonic timestamps in minutes; resets state whenever `dt > max_step_gap_minutes` or `dt <= 0`.
    max_step_gap_minutes : float, default `7.5`
        Maximum contiguous 5-minute interval before triggering a clean `refined_reset`.

    Returns
    -------
    features : `np.ndarray` of shape `(N, 4)`
        Causal 4-feature state vector `[last, last - filter, velocity, max(90 - last, 0)]` in `mg/dL`.
    forecasts_12h : `np.ndarray` of shape `(N, 12)`
        Causal `+5 .. +60 min` predictions in `mg/dL` at every index (`NaN` before first finite reading).
    stale_steps : `np.ndarray` of shape `(N,)` (`int64`)
        Number of missing sensor steps elapsed since the last valid observation.
    """
    g_arr = np.asarray(glucose_mgdl, dtype=np.float64).ravel()
    n = int(g_arr.size)
    t_arr = None if time_minutes is None else np.asarray(time_minutes, dtype=np.float64).ravel()
    if t_arr is not None and len(t_arr) != n:
        raise ValueError("time_minutes must have the same length as glucose_mgdl.")
    if variant not in ("11p", "61p"):
        raise ValueError(f"Unsupported symbolic variant '{variant}'; choose '11p' or '61p'.")

    feats = np.full((n, 4), np.nan, dtype=np.float64)
    preds = np.full((n, 12), np.nan, dtype=np.float64)
    stale = np.zeros(n, dtype=np.int64)

    w11 = FROZEN_W11_FP64 if w_override_fp64 is None else np.asarray(w_override_fp64, dtype=np.float64)
    b11 = FROZEN_B11_FP64 if b_override_fp64 is None else np.asarray(b_override_fp64, dtype=np.float64)
    w61 = FROZEN_W61_FP64 if w_override_fp64 is None else np.asarray(w_override_fp64, dtype=np.float64)
    b61 = FROZEN_B61_FP64 if b_override_fp64 is None else np.asarray(b_override_fp64, dtype=np.float64)

    w11_q12 = tuple(tuple(int(x) for x in row) for row in np.rint(w11 * C99_Q12_SCALE).astype(np.int64))
    b11_q8 = tuple(int(x) for x in np.rint(b11 * C99_Q8_SCALE).astype(np.int64))
    w61_q12 = tuple(tuple(int(x) for x in row) for row in np.rint(w61 * C99_Q12_SCALE).astype(np.int64))
    b61_q8 = tuple(int(x) for x in np.rint(b61 * C99_Q8_SCALE).astype(np.int64))

    last_valid_t: Optional[float] = None
    misses = 0

    if not fixed_point_q8:
        st_fp: Optional[SymbolicState3FP64] = None
        last_fc_fp: Optional[np.ndarray] = None
        last_feat_fp: Optional[np.ndarray] = None
        for i in range(n):
            gi = float(g_arr[i])
            ti = float(t_arr[i]) if t_arr is not None else float(i * 5.0)
            if np.isfinite(gi):
                need_reset = (
                    st_fp is None
                    or misses > 0
                    or (
                        last_valid_t is not None
                        and (not np.isfinite(ti) or (ti - last_valid_t) > max_step_gap_minutes or (ti - last_valid_t) <= 0.0)
                    )
                )
                st_fp = symbolic_reset_fp64(gi) if need_reset else symbolic_update_fp64(st_fp, gi)  # type: ignore[arg-type]
                last_feat_fp = symbolic_features4_fp64(st_fp)
                last_fc_fp = (
                    symbolic_forecast_11p_fp64(st_fp, w11=w11, b11=b11)
                    if variant == "11p"
                    else symbolic_forecast_61p_fp64(st_fp, w61=w61, b61=b61)
                )
                last_valid_t = ti
                misses = 0
            else:
                misses += 1

            stale[i] = misses
            if last_feat_fp is not None and last_fc_fp is not None:
                feats[i] = last_feat_fp
                preds[i] = last_fc_fp
    else:
        st_q8: Optional[SymbolicState3Q8] = None
        last_fc_q8: Optional[np.ndarray] = None
        last_feat_q8: Optional[np.ndarray] = None
        inv_q8 = 1.0 / float(C99_Q8_SCALE)
        for i in range(n):
            gi = float(g_arr[i])
            ti = float(t_arr[i]) if t_arr is not None else float(i * 5.0)
            if np.isfinite(gi):
                gq = glucose_mgdl_to_q8(gi)
                need_reset = (
                    st_q8 is None
                    or misses > 0
                    or (
                        last_valid_t is not None
                        and (not np.isfinite(ti) or (ti - last_valid_t) > max_step_gap_minutes or (ti - last_valid_t) <= 0.0)
                    )
                )
                st_q8 = symbolic_reset_q8(gq) if need_reset else symbolic_update_q8(st_q8, gq)  # type: ignore[arg-type]
                f_q8 = symbolic_features4_q8(st_q8)
                last_feat_q8 = np.array(f_q8, dtype=np.float64) * inv_q8
                fc_q8 = (
                    symbolic_forecast_11p_q8(st_q8, w11_q12=w11_q12, b11_q8=b11_q8)
                    if variant == "11p"
                    else symbolic_forecast_61p_q8(st_q8, w61_q12=w61_q12, b61_q8=b61_q8)
                )
                last_fc_q8 = np.array(fc_q8, dtype=np.float64) * inv_q8
                last_valid_t = ti
                misses = 0
            else:
                misses += 1

            stale[i] = misses
            if last_feat_q8 is not None and last_fc_q8 is not None:
                feats[i] = last_feat_q8
                preds[i] = last_fc_q8

    return feats, preds, stale


def _extract_glucose_2d(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 2:
        g = arr
    elif arr.ndim == 3 and arr.shape[2] >= 1:
        g = arr[:, :, 0]
    else:
        raise ValueError(f"Expected 2-D [N, L] or 3-D [N, L, C] CGM windows, got {arr.shape}.")
    if g.shape[0] == 0 or g.shape[1] < 1:
        raise ValueError("Input window array X must be non-empty with L >= 1.")
    return g


def _stream_windows_multi_horizon(
    X: np.ndarray,
    *,
    variant: Literal["11p", "61p"],
    fixed_point_q8: bool,
    w_fp64: np.ndarray,
    b_fp64: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate causal 3-state microdynamics at the right endpoint of each window row in `X`."""
    g_mat = _extract_glucose_2d(X)
    n_rows, length = g_mat.shape

    if not fixed_point_q8:
        # Vectorized O(L) recurrence across all N windows when finite; per-row fallback on internal NaNs
        if np.all(np.isfinite(g_mat)):
            last = g_mat[:, 0].copy()
            filt = g_mat[:, 0].copy()
            vel = np.zeros(n_rows, dtype=np.float64)
            for t in range(1, length):
                gt = g_mat[:, t]
                filt = filt + SYMBOLIC_GAIN_FILTER_FP64 * (gt - filt)
                vel = vel + SYMBOLIC_GAIN_VELOCITY_FP64 * ((gt - last) - vel)
                last = gt
            hinge = np.maximum(SYMBOLIC_HINGE_MGDL - last, 0.0)
            phi = np.column_stack([last, last - filt, vel, hinge])
            if variant == "11p":
                ab = phi @ w_fp64.T + b_fp64[None, :]
                offsets = ab @ _QUAD_BASIS_FP64
            else:
                offsets = phi @ w_fp64.T + b_fp64[None, :]
            preds = np.clip(last[:, None] + offsets, SYMBOLIC_CLIP_LOW_MGDL, SYMBOLIC_CLIP_HIGH_MGDL)
            return phi, preds

    feats_out = np.empty((n_rows, 4), dtype=np.float64)
    preds_out = np.empty((n_rows, 12), dtype=np.float64)
    for r in range(n_rows):
        f_r, p_r, _ = symbolic_stream_series(
            g_mat[r],
            variant=variant,
            fixed_point_q8=fixed_point_q8,
            w_override_fp64=w_fp64,
            b_override_fp64=b_fp64,
        )
        if np.isfinite(f_r[-1, 0]):
            feats_out[r] = f_r[-1]
            preds_out[r] = p_r[-1]
        else:
            feats_out[r] = np.array([120.0, 0.0, 0.0, 0.0], dtype=np.float64)
            preds_out[r] = np.full(12, 120.0, dtype=np.float64)
    return feats_out, preds_out


def _fit_standardized_ridge_folded(
    phi_train: np.ndarray,
    delta_train: np.ndarray,
    alpha: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit standardized Ridge (`alpha >= 0`, unpenalized intercept) and fold back to raw `(W, b)`."""
    x_tr = np.asarray(phi_train, dtype=np.float64)
    y_tr = np.asarray(delta_train, dtype=np.float64)
    if y_tr.ndim == 1:
        y_tr = y_tr[:, None]
    mu = np.mean(x_tr, axis=0)
    sd = np.std(x_tr, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    z = (x_tr - mu[None, :]) / sd[None, :]
    z_aug = np.hstack([z, np.ones((len(z), 1), dtype=np.float64)])
    reg = float(alpha) * np.eye(z_aug.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    theta = np.linalg.solve(z_aug.T @ z_aug + reg, z_aug.T @ y_tr)  # (D+1, H)
    w_raw = (theta[:-1] / sd[:, None]).T  # (H, D)
    b_raw = theta[-1] - (mu @ (theta[:-1] / sd[:, None]))  # (H,)
    return w_raw.astype(np.float64), b_raw.astype(np.float64)


class _BaseSymbolicPredictor(WindowForecaster):
    """Shared `WindowForecaster` implementation for `Symbolic 11p` and `SymbolicSparse 61p`."""

    architecture: Literal["ridge"] = "ridge"
    variant: Literal["11p", "61p"] = "11p"
    clinical_use: bool = False
    medical_device: bool = False
    validated_max_horizon_minutes: int = 60

    def __init__(
        self,
        *,
        target_horizon_minutes: int = 30,
        fixed_point_q8: bool = False,
        allow_personal_refit: bool = False,
        refit_ridge_alpha: float = 10.0,
        enforce_monotone_low_glucose: bool = True,
        model_id: Optional[str] = None,
    ) -> None:
        if int(target_horizon_minutes) not in SYMBOLIC_HORIZONS_MINUTES:
            raise ValueError(
                f"target_horizon_minutes must be one of {SYMBOLIC_HORIZONS_MINUTES}, got {target_horizon_minutes}."
            )
        self.target_horizon_minutes = int(target_horizon_minutes)
        self.fixed_point_q8 = bool(fixed_point_q8)
        self.allow_personal_refit = bool(allow_personal_refit)
        self.refit_ridge_alpha = float(refit_ridge_alpha)
        self.enforce_monotone_low_glucose = bool(enforce_monotone_low_glucose)
        if model_id is not None:
            self.model_id = str(model_id)
        if self.variant == "11p":
            self.weights_fp64 = FROZEN_W11_FP64.copy()
            self.bias_fp64 = FROZEN_B11_FP64.copy()
        else:
            self.weights_fp64 = FROZEN_W61_FP64.copy()
            self.bias_fp64 = FROZEN_B61_FP64.copy()
        if self.enforce_monotone_low_glucose:
            w_proj, b_proj = project_symbolic_weights_monotone(
                self.weights_fp64,
                self.bias_fp64,
                zero_rescue_rebound=True,
                is_quadratic_11p=(self.variant == "11p"),
            )
            self.weights_fp64 = w_proj
            if b_proj is not None:
                self.bias_fp64 = b_proj
        self._conformal_state = None

    @property
    def parameter_count(self) -> int:
        return 11 if self.variant == "11p" else 61

    @property
    def state_bytes_c99(self) -> int:
        return 12

    def _horizon_col(self, horizon_minutes: Optional[int] = None) -> int:
        h = self.target_horizon_minutes if horizon_minutes is None else int(horizon_minutes)
        if h not in SYMBOLIC_HORIZONS_MINUTES:
            raise ValueError(f"Horizon {h} min outside native symbolic grid {SYMBOLIC_HORIZONS_MINUTES}.")
        return h // 5 - 1

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "_BaseSymbolicPredictor":
        """Preserve frozen universal coefficients by default (or refit when `allow_personal_refit=True`)
        and calibrate split-conformal intervals on `X_val, y_val` when supplied."""
        g_tr = _extract_glucose_2d(X_train)
        y_tr = np.asarray(y_train, dtype=np.float64).ravel()
        if len(g_tr) != len(y_tr):
            raise ValueError("X_train and y_train must have identical row counts.")

        if self.allow_personal_refit and len(g_tr) >= 16:
            phi_tr, _ = _stream_windows_multi_horizon(
                g_tr,
                variant=self.variant,
                fixed_point_q8=False,
                w_fp64=self.weights_fp64,
                b_fp64=self.bias_fp64,
            )
            col = self._horizon_col()
            if y_train.ndim == 2 and y_train.shape[1] == 12:
                deltas = np.asarray(y_train, dtype=np.float64) - phi_tr[:, 0:1]
                w12, b12 = _fit_standardized_ridge_folded(phi_tr, deltas, self.refit_ridge_alpha)
                if self.variant == "61p":
                    self.weights_fp64 = w12
                    self.bias_fp64 = b12
                else:
                    # Project 12-horizon weights onto quadratic basis [u, u^2]
                    pinv_q = np.linalg.pinv(_QUAD_BASIS_FP64)  # (12, 2)
                    self.weights_fp64 = (pinv_q.T @ w12).astype(np.float64)
                    self.bias_fp64 = (pinv_q.T @ b12).astype(np.float64)
            elif self.variant == "61p":
                deltas_1 = y_tr - phi_tr[:, 0]
                w_row, b_row = _fit_standardized_ridge_folded(phi_tr, deltas_1, self.refit_ridge_alpha)
                self.weights_fp64 = self.weights_fp64.copy()
                self.bias_fp64 = self.bias_fp64.copy()
                self.weights_fp64[col] = w_row[0]
                self.bias_fp64[col] = b_row[0]
            if self.enforce_monotone_low_glucose:
                w_proj, b_proj = project_symbolic_weights_monotone(
                    self.weights_fp64,
                    self.bias_fp64,
                    zero_rescue_rebound=False,
                    is_quadratic_11p=(self.variant == "11p"),
                )
                self.weights_fp64 = w_proj
                if b_proj is not None:
                    self.bias_fp64 = b_proj

        if X_val is not None and y_val is not None and len(X_val) > 0:
            self.calibrate_conformal(X_val, np.asarray(y_val, dtype=np.float64).ravel())
        return self

    def scientific_validity_report(self) -> Dict[str, Any]:
        """Return causal and biophysical monotonicity diagnostics for the active readout weights."""
        return audit_symbolic_scientific_validity(
            self.weights_fp64,
            is_quadratic_11p=(self.variant == "11p"),
        )

    def predict_multi_horizon(self, X: np.ndarray) -> np.ndarray:
        """Predict all `12` horizons (`+5 .. +60 min`) of shape `(N, 12)` in `mg/dL`."""
        _, preds_12 = _stream_windows_multi_horizon(
            X,
            variant=self.variant,
            fixed_point_q8=self.fixed_point_q8,
            w_fp64=self.weights_fp64,
            b_fp64=self.bias_fp64,
        )
        return preds_12

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict future glucose at `target_horizon_minutes` (`(N,)` in `mg/dL`)."""
        return self.predict_multi_horizon(X)[:, self._horizon_col()]

    def to_checkpoint_dict(self) -> Dict[str, Any]:
        return {
            "schema": "iints-symbolic-microdynamics-v1",
            "model_id": self.model_id,
            "variant": self.variant,
            "parameter_count": self.parameter_count,
            "state_bytes_c99": self.state_bytes_c99,
            "target_horizon_minutes": self.target_horizon_minutes,
            "fixed_point_q8": self.fixed_point_q8,
            "allow_personal_refit": self.allow_personal_refit,
            "refit_ridge_alpha": self.refit_ridge_alpha,
            "enforce_monotone_low_glucose": self.enforce_monotone_low_glucose,
            "weights_fp64": self.weights_fp64.tolist(),
            "bias_fp64": self.bias_fp64.tolist(),
            "conformal_state": self._serialize_conformal(),
            "clinical_use": False,
            "medical_device": False,
        }

    @classmethod
    def from_checkpoint_dict(cls, payload: Dict[str, Any]) -> "_BaseSymbolicPredictor":
        inst = cls(
            target_horizon_minutes=int(payload.get("target_horizon_minutes", 30)),
            fixed_point_q8=bool(payload.get("fixed_point_q8", False)),
            allow_personal_refit=bool(payload.get("allow_personal_refit", False)),
            refit_ridge_alpha=float(payload.get("refit_ridge_alpha", 10.0)),
            enforce_monotone_low_glucose=bool(payload.get("enforce_monotone_low_glucose", True)),
            model_id=str(payload.get("model_id", cls.model_id)),
        )
        if "weights_fp64" in payload:
            inst.weights_fp64 = np.asarray(payload["weights_fp64"], dtype=np.float64)
        if "bias_fp64" in payload:
            inst.bias_fp64 = np.asarray(payload["bias_fp64"], dtype=np.float64)
        inst._restore_conformal(payload)
        return inst


class Symbolic11pPredictor(_BaseSymbolicPredictor):
    """11-parameter 3-state quadratic-basis CGM microdynamics forecaster (`12 B` C99 state).

    Defaults to `enforce_monotone_low_glucose=True` (eliminating observational closed-loop rescue-carb
    rebound bias so flat glucose is an exact equilibrium fixed point and `d(y_hat)/dG >= 0` globally).
    Pass `enforce_monotone_low_glucose=False` only to reproduce raw passive 780G observational logs.
    """

    model_id = "iints-symbolic-11p-v1"
    variant: Literal["11p", "61p"] = "11p"

    def __init__(
        self,
        *,
        target_horizon_minutes: int = 30,
        fixed_point_q8: bool = False,
        allow_personal_refit: bool = False,
        refit_ridge_alpha: float = 10.0,
        enforce_monotone_low_glucose: bool = True,
        model_id: Optional[str] = None,
    ) -> None:
        default_id = "iints-symbolic-11p-q8-v1" if fixed_point_q8 else "iints-symbolic-11p-v1"
        super().__init__(
            target_horizon_minutes=target_horizon_minutes,
            fixed_point_q8=fixed_point_q8,
            allow_personal_refit=allow_personal_refit,
            refit_ridge_alpha=refit_ridge_alpha,
            enforce_monotone_low_glucose=enforce_monotone_low_glucose,
            model_id=default_id if model_id is None else model_id,
        )


class SymbolicSparse61pPredictor(_BaseSymbolicPredictor):
    """61-parameter 3-state 12-head direct CGM microdynamics forecaster (`12 B` C99 state).

    Defaults to `enforce_monotone_low_glucose=True` (eliminating observational closed-loop rescue-carb
    rebound bias so flat glucose is an exact equilibrium fixed point and `d(y_hat)/dG >= 0` globally).
    Pass `enforce_monotone_low_glucose=False` only to reproduce raw passive 780G observational logs.
    """

    model_id = "iints-symbolic-sparse-61p-v1"
    variant: Literal["11p", "61p"] = "61p"

    def __init__(
        self,
        *,
        target_horizon_minutes: int = 30,
        fixed_point_q8: bool = False,
        allow_personal_refit: bool = False,
        refit_ridge_alpha: float = 10.0,
        enforce_monotone_low_glucose: bool = True,
        model_id: Optional[str] = None,
    ) -> None:
        default_id = "iints-symbolic-sparse-61p-q8-v1" if fixed_point_q8 else "iints-symbolic-sparse-61p-v1"
        super().__init__(
            target_horizon_minutes=target_horizon_minutes,
            fixed_point_q8=fixed_point_q8,
            allow_personal_refit=allow_personal_refit,
            refit_ridge_alpha=refit_ridge_alpha,
            enforce_monotone_low_glucose=enforce_monotone_low_glucose,
            model_id=default_id if model_id is None else model_id,
        )


# ---------------------------------------------------------------------------
# 25-Feature Causal Multi-Scale Slope-Ratio + Glucose-Level Ridge (A_niveau_CGM)
# ---------------------------------------------------------------------------


def extract_causal_a_niveau_features25(windows_2d: np.ndarray) -> np.ndarray:
    """Compute the exact `25` causal `A_niveau_CGM` features on shape `(N, L)` 5-min CGM windows.

    When `L >= 25` (`120 min` history `[t - 120m .. t]`), uses the exact trailing `25` samples.
    When `1 <= L < 25`, left-pads causally with the oldest observed value `windows_2d[:, 0]`
    (zero lookahead into the future).
    """
    g_raw = _extract_glucose_2d(windows_2d)
    n_rows, length = g_raw.shape
    # Causal forward-only fill across any internal missing values within a window
    w = g_raw.copy()
    for col in range(length):
        if col == 0:
            bad = ~np.isfinite(w[:, 0])
            if np.any(bad):
                w[bad, 0] = 120.0
        else:
            bad = ~np.isfinite(w[:, col])
            if np.any(bad):
                w[bad, col] = w[bad, col - 1]

    if length >= 25:
        w25 = w[:, -25:]
    else:
        pad = np.repeat(w[:, 0:1], 25 - length, axis=1)
        w25 = np.hstack([pad, w])

    g0 = w25[:, 24]
    g3 = w25[:, 21]
    g6 = w25[:, 18]
    g9 = w25[:, 15]
    g12 = w25[:, 12]
    g18 = w25[:, 6]
    g24 = w25[:, 0]

    s15 = (g0 - g3) / 15.0
    s30 = (g0 - g6) / 30.0
    s45 = (g0 - g9) / 45.0
    s60 = (g0 - g12) / 60.0
    s90 = (g0 - g18) / 90.0
    s120 = (g0 - g24) / 120.0

    s15_prev = (g3 - g6) / 15.0
    s30_prev = (g6 - g12) / 30.0
    a15 = (s15 - s15_prev) / 15.0
    a30 = (s30 - s30_prev) / 30.0

    eps = 0.35

    def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        sgn = np.where(den >= 0.0, 1.0, -1.0)
        return (num * sgn) / (np.abs(den) + eps)

    r15_30 = _ratio(s15, s30)
    r15_60 = _ratio(s15, s60)
    r30_60 = _ratio(s30, s60)
    r30_120 = _ratio(s30, s120)
    r60_120 = _ratio(s60, s120)

    std30 = np.std(w25[:, 18:], axis=1) / 20.0
    std60 = np.std(w25[:, 12:], axis=1) / 25.0
    std120 = np.std(w25, axis=1) / 30.0

    max120 = np.max(w25, axis=1)
    min120 = np.min(w25, axis=1)
    rng120 = max120 - min120
    pos120 = (g0 - min120) / (rng120 + 10.0)

    decel_15_60 = s15 * np.abs(r15_60)
    decel_flag = s15 * (r15_60 < 0.5).astype(np.float64)
    decel_30_120 = s30 * np.abs(r30_120)
    turn_sign = s60 * (r15_60 < 0.0).astype(np.float64)

    lvl_norm = (g0 - 140.0) / 45.0
    low_hinge = np.maximum(90.0 - g0, 0.0) / 25.0
    high_hinge = np.maximum(g0 - 180.0, 0.0) / 50.0

    return np.column_stack(
        [
            s15,
            s30,
            s45,
            s60,
            s90,
            s120,
            a15,
            a30,
            r15_30,
            r15_60,
            r30_60,
            r30_120,
            r60_120,
            std30,
            std60,
            std120,
            rng120 / 60.0,
            pos120,
            decel_15_60,
            decel_flag,
            decel_30_120,
            turn_sign,
            lvl_norm,
            low_hinge,
            high_hinge,
        ]
    ).astype(np.float64)


def extract_causal_a_niveau_timeline25(
    glucose_mgdl: Sequence[float] | np.ndarray,
    *,
    time_minutes: Optional[Sequence[float] | np.ndarray] = None,
    max_step_gap_minutes: float = 7.5,
    require_full_25: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract segment-respecting 25-feature `A_niveau_CGM` vectors along a 1-D timeline.

    Returns `(features, valid_mask)` where `features` has shape `(N, 25)` and `valid_mask`
    marks indices with at least `25` contiguous 5-minute samples (`120 min`) in the current
    unbroken sensor segment when `require_full_25=True` (zero cross-gap sliding windows).
    """
    g_arr = np.asarray(glucose_mgdl, dtype=np.float64).ravel()
    n = int(g_arr.size)
    t_arr = None if time_minutes is None else np.asarray(time_minutes, dtype=np.float64).ravel()
    if t_arr is not None and len(t_arr) != n:
        raise ValueError("time_minutes must have the same length as glucose_mgdl.")

    seg_run = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if not np.isfinite(g_arr[i]):
            seg_run[i] = 0
        elif i == 0 or seg_run[i - 1] == 0:
            seg_run[i] = 1
        else:
            if t_arr is not None:
                dt = float(t_arr[i] - t_arr[i - 1])
                if not np.isfinite(dt) or dt <= 0.0 or dt > max_step_gap_minutes:
                    seg_run[i] = 1
                    continue
            seg_run[i] = seg_run[i - 1] + 1

    min_run = 25 if require_full_25 else 2
    valid_idx = np.flatnonzero(seg_run >= min_run)
    feats = np.full((n, 25), np.nan, dtype=np.float64)
    valid_mask = np.zeros(n, dtype=bool)
    if valid_idx.size == 0:
        return feats, valid_mask

    windows = np.empty((len(valid_idx), 25), dtype=np.float64)
    for out_r, idx in enumerate(valid_idx):
        run_len = int(min(25, seg_run[idx]))
        seg_slice = g_arr[idx - run_len + 1 : idx + 1]
        if run_len == 25:
            windows[out_r] = seg_slice
        else:
            windows[out_r, : 25 - run_len] = seg_slice[0]
            windows[out_r, 25 - run_len :] = seg_slice

    feats[valid_idx] = extract_causal_a_niveau_features25(windows)
    valid_mask[valid_idx] = True
    return feats, valid_mask


class ANiveauCGM25Predictor(WindowForecaster):
    """25-feature causal multi-scale slope-ratio + glucose-level Ridge forecaster (`alpha = 200.0`)."""

    model_id = "iints-a-niveau-cgm-25f-v1"
    architecture: Literal["ridge"] = "ridge"
    clinical_use: bool = False
    medical_device: bool = False

    def __init__(
        self,
        *,
        alpha: float = 200.0,
        target_horizon_minutes: int = 30,
        model_id: str = "iints-a-niveau-cgm-25f-v1",
    ) -> None:
        if float(alpha) < 0.0:
            raise ValueError("alpha must be non-negative.")
        self.alpha = float(alpha)
        self.target_horizon_minutes = int(target_horizon_minutes)
        self.model_id = str(model_id)
        self.weights_fp64: Optional[np.ndarray] = None  # (1, 25) or (12, 25)
        self.bias_fp64: Optional[np.ndarray] = None     # (1,) or (12,)
        self.fitted_horizons_minutes: Tuple[int, ...] = (self.target_horizon_minutes,)
        self._conformal_state = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "ANiveauCGM25Predictor":
        g_tr = _extract_glucose_2d(X_train)
        y_tr = np.asarray(y_train, dtype=np.float64)
        if len(g_tr) != len(y_tr) or len(g_tr) == 0:
            raise ValueError("X_train and y_train must be non-empty arrays with identical row counts.")
        if not (np.all(np.isfinite(g_tr)) and np.all(np.isfinite(y_tr))):
            raise ValueError("ANiveauCGM25Predictor.fit requires finite X_train and y_train.")

        feats = extract_causal_a_niveau_features25(g_tr)
        g_cur = g_tr[:, -1]
        if y_tr.ndim == 2 and y_tr.shape[1] == 12:
            deltas = y_tr - g_cur[:, None]
            self.weights_fp64, self.bias_fp64 = _fit_standardized_ridge_folded(feats, deltas, self.alpha)
            self.fitted_horizons_minutes = SYMBOLIC_HORIZONS_MINUTES
        else:
            deltas_1 = y_tr.ravel() - g_cur
            self.weights_fp64, self.bias_fp64 = _fit_standardized_ridge_folded(feats, deltas_1, self.alpha)
            self.fitted_horizons_minutes = (self.target_horizon_minutes,)

        if X_val is not None and y_val is not None and len(X_val) > 0:
            y_v = np.asarray(y_val, dtype=np.float64)
            if y_v.ndim == 2 and y_v.shape[1] == 12 and self.target_horizon_minutes in SYMBOLIC_HORIZONS_MINUTES:
                col = self.target_horizon_minutes // 5 - 1
                self.calibrate_conformal(X_val, y_v[:, col])
            else:
                self.calibrate_conformal(X_val, y_v.ravel())
        return self

    def predict_multi_horizon(self, X: np.ndarray) -> np.ndarray:
        """Predict all fitted horizons `(N, H)` in `mg/dL` clipped to `[40, 400]`."""
        if self.weights_fp64 is None or self.bias_fp64 is None:
            raise RuntimeError("ANiveauCGM25Predictor must be fitted before calling predict.")
        g_mat = _extract_glucose_2d(X)
        feats = extract_causal_a_niveau_features25(g_mat)
        # Last finite glucose per row
        g_cur = g_mat[:, -1].copy()
        bad = ~np.isfinite(g_cur)
        if np.any(bad):
            for idx in np.flatnonzero(bad):
                fin = np.flatnonzero(np.isfinite(g_mat[idx]))
                g_cur[idx] = float(g_mat[idx, fin[-1]]) if fin.size > 0 else 120.0
        offsets = feats @ self.weights_fp64.T + self.bias_fp64[None, :]
        return np.clip(g_cur[:, None] + offsets, SYMBOLIC_CLIP_LOW_MGDL, SYMBOLIC_CLIP_HIGH_MGDL)

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = self.predict_multi_horizon(X)
        if preds.shape[1] == 1:
            return preds[:, 0]
        if self.target_horizon_minutes in self.fitted_horizons_minutes:
            idx = self.fitted_horizons_minutes.index(self.target_horizon_minutes)
            return preds[:, idx]
        return preds[:, 0]

    def to_checkpoint_dict(self) -> Dict[str, Any]:
        if self.weights_fp64 is None or self.bias_fp64 is None:
            raise RuntimeError("Cannot serialize unfitted ANiveauCGM25Predictor.")
        return {
            "schema": "iints-a-niveau-cgm-25f-v1",
            "model_id": self.model_id,
            "alpha": self.alpha,
            "target_horizon_minutes": self.target_horizon_minutes,
            "fitted_horizons_minutes": list(self.fitted_horizons_minutes),
            "weights_fp64": self.weights_fp64.tolist(),
            "bias_fp64": self.bias_fp64.tolist(),
            "conformal_state": self._serialize_conformal(),
            "clinical_use": False,
            "medical_device": False,
        }

    @classmethod
    def from_checkpoint_dict(cls, payload: Dict[str, Any]) -> "ANiveauCGM25Predictor":
        inst = cls(
            alpha=float(payload.get("alpha", 200.0)),
            target_horizon_minutes=int(payload.get("target_horizon_minutes", 30)),
            model_id=str(payload.get("model_id", cls.model_id)),
        )
        inst.weights_fp64 = np.asarray(payload["weights_fp64"], dtype=np.float64)
        inst.bias_fp64 = np.asarray(payload["bias_fp64"], dtype=np.float64)
        inst.fitted_horizons_minutes = tuple(int(h) for h in payload.get("fitted_horizons_minutes", [inst.target_horizon_minutes]))
        inst._restore_conformal(payload)
        return inst


# ---------------------------------------------------------------------------
# 9-State Multi-Scale Exogenous Context Model (`Symbolic_context 133p`)
# and `Q8 / Q18 / Q14` Predictive Safety Shield (`29-LSB` Guard-Band)
# ---------------------------------------------------------------------------

SYMBOLIC_GAIN_CTX_FAST_RAT: Fraction = Fraction(1, 5)   # 0.20
SYMBOLIC_GAIN_CTX_SLOW_RAT: Fraction = Fraction(1, 25)  # 0.04
SYMBOLIC_GAIN_CTX_FAST_FP64: float = 0.20
SYMBOLIC_GAIN_CTX_SLOW_FP64: float = 0.04

SYMBOLIC_CTX_MAX_BASAL_U_5M: float = 2.50
SYMBOLIC_CTX_MAX_BOLUS_U_5M: float = 25.0
SYMBOLIC_CTX_MAX_CARBS_G_5M: float = 250.0

C99_CTX_SCALE_CARB_Q14: int = 16384
C99_CTX_SCALE_INS_Q18: int = 262144
C99_CTX_MAX_BASAL_Q18: int = 655360   # 2.50 U * 262144
C99_CTX_MAX_BOLUS_Q18: int = 6553600  # 25.0 U * 262144
C99_CTX_MAX_CARBS_Q14: int = 4096000  # 250.0 g * 16384
C99_CTX_GUARD_BAND_Q8: int = 29       # 29 / 256 = 0.11328125 mg/dL >= 0.110949 mg/dL

_FROZEN_W133_DYADIC: Tuple[Tuple[Tuple[int, int], ...], ...] = (
    (
        (-838693007278363, 36028797018963968),
        (2569192639203305, 1125899906842624),
        (1382150085720351, 144115188075855872),
        (4796825979850997, 36028797018963968),
        (-5024768560245727, 144115188075855872),
        (-3428366927294573, 4503599627370496),
        (262320261448725, 562949953421312),
        (3280235890638889, 281474976710656),
        (-3639529758084907, 1125899906842624),
        (4255906201033843, 4503599627370496),
    ),
    (
        (-8220762356770629, 144115188075855872),
        (8469813534088609, 2251799813685248),
        (-7618778514968129, 288230376151711744),
        (705298810799921, 2251799813685248),
        (5189496327536203, 36028797018963968),
        (-311730398839479, 140737488355328),
        (4647380249781279, 4503599627370496),
        (4238288140719931, 140737488355328),
        (-8445358875835099, 1125899906842624),
        (1316725074617995, 562949953421312),
    ),
    (
        (-3418400351542095, 36028797018963968),
        (43080583910777, 8796093022208),
        (-5306177964764441, 36028797018963968),
        (5218762411656019, 9007199254740992),
        (300258643334593, 281474976710656),
        (-5363584108301059, 1125899906842624),
        (7239110252150449, 4503599627370496),
        (7297579712986117, 140737488355328),
        (-3308821486776925, 281474976710656),
        (35204048655615, 8796093022208),
    ),
    (
        (-4854097573410581, 36028797018963968),
        (6440811653732925, 1125899906842624),
        (-1445142311495775, 4503599627370496),
        (4004553558947155, 4503599627370496),
        (2071678066097141, 562949953421312),
        (-1198504435528413, 140737488355328),
        (2323769238560881, 1125899906842624),
        (5255171582561543, 70368744177664),
        (-269622192016877, 17592186044416),
        (833589122224641, 140737488355328),
    ),
    (
        (-785454378080361, 4503599627370496),
        (1779396966681741, 281474976710656),
        (-4860063006396899, 9007199254740992),
        (1373216155628263, 1125899906842624),
        (8886134704887197, 1125899906842624),
        (-3479264938232073, 281474976710656),
        (2368052981811645, 1125899906842624),
        (6831583452334405, 70368744177664),
        (-306564329480311, 17592186044416),
        (8858288183807465, 1125899906842624),
    ),
    (
        (-3833807025499919, 18014398509481984),
        (7616362137860725, 1125899906842624),
        (-7237444223813045, 9007199254740992),
        (3441292299575253, 2251799813685248),
        (7112860876978243, 562949953421312),
        (-1069087250532679, 70368744177664),
        (7415732309702915, 4503599627370496),
        (8348549608346553, 70368744177664),
        (-2520194869051929, 140737488355328),
        (169172468113229, 17592186044416),
    ),
    (
        (-8984797133312241, 36028797018963968),
        (124131539729501, 17592186044416),
        (-4947884426939057, 4503599627370496),
        (3989721932918733, 2251799813685248),
        (5291403884126223, 281474976710656),
        (-1203108078074825, 70368744177664),
        (4184588055886887, 4503599627370496),
        (1209726165110357, 8796093022208),
        (-2439250983834863, 140737488355328),
        (394496248351825, 35184372088832),
    ),
    (
        (-640047905206105, 2251799813685248),
        (7984270690987625, 1125899906842624),
        (-1555681904515369, 1125899906842624),
        (8682048484985705, 4503599627370496),
        (7257236135219717, 281474976710656),
        (-2503218243798573, 140737488355328),
        (381844138691511, 2251799813685248),
        (5410135684350733, 35184372088832),
        (-4560029765443017, 281474976710656),
        (7041984474023599, 562949953421312),
    ),
    (
        (-5713093992152003, 18014398509481984),
        (1917704235985847, 281474976710656),
        (-1807244138024633, 1125899906842624),
        (4525781142981443, 2251799813685248),
        (1165146815411717, 35184372088832),
        (-4952964037593979, 281474976710656),
        (-8586737801767143, 18014398509481984),
        (5889820299098669, 35184372088832),
        (-4211555757026069, 281474976710656),
        (7625405692960001, 562949953421312),
    ),
    (
        (-6246218160440795, 18014398509481984),
        (3601104073542081, 562949953421312),
        (-8032009769629687, 4503599627370496),
        (284780273390281, 140737488355328),
        (5663200884400761, 140737488355328),
        (-2286829251478365, 140737488355328),
        (-4686823130494799, 4503599627370496),
        (6274706456529601, 35184372088832),
        (-3864434948220623, 281474976710656),
        (1998760159509047, 140737488355328),
    ),
    (
        (-6720023925850761, 18014398509481984),
        (6663032720482305, 1125899906842624),
        (-539804670866903, 281474976710656),
        (8944426104526051, 4503599627370496),
        (3325767644549807, 70368744177664),
        (-8462116377291209, 562949953421312),
        (-350524262053515, 281474976710656),
        (6566896628427587, 35184372088832),
        (-3630255558405289, 281474976710656),
        (4130431899915949, 281474976710656),
    ),
    (
        (-1785382648430197, 4503599627370496),
        (1533305586414663, 281474976710656),
        (-4540547704765783, 2251799813685248),
        (4288764430538261, 2251799813685248),
        (7349282741695209, 140737488355328),
        (-120012250092635, 8796093022208),
        (-709266483551959, 562949953421312),
        (858665655703473, 4398046511104),
        (-104883424753909, 8796093022208),
        (8339992441286985, 562949953421312),
    ),
)

_FROZEN_B133_DYADIC: Tuple[Tuple[int, int], ...] = (
    (3677922293298421, 2251799813685248),
    (1057867181650817, 281474976710656),
    (3308490488552855, 562949953421312),
    (4432872855661263, 562949953421312),
    (2722044617859001, 281474976710656),
    (3184711753744093, 281474976710656),
    (1808274157134623, 140737488355328),
    (506252416462051, 35184372088832),
    (8984508955492445, 562949953421312),
    (2460910614163635, 140737488355328),
    (666221835640105, 35184372088832),
    (2847643154381471, 140737488355328),
)

FROZEN_W133_RAT: Tuple[Tuple[Fraction, ...], ...] = tuple(
    tuple(Fraction(n, d) for n, d in row) for row in _FROZEN_W133_DYADIC
)
FROZEN_B133_RAT: Tuple[Fraction, ...] = tuple(Fraction(n, d) for n, d in _FROZEN_B133_DYADIC)

FROZEN_W133_FP64: np.ndarray = np.array(
    [[n / d for n, d in row] for row in _FROZEN_W133_DYADIC],
    dtype=np.float64,
)
FROZEN_B133_FP64: np.ndarray = np.array(
    [n / d for n, d in _FROZEN_B133_DYADIC],
    dtype=np.float64,
)

# Exact C99 `ctx_weight_q14[12][10]` and `ctx_bias_q8[12]` (`symbolic_context_133_fixed.h`)
FROZEN_W133_Q14: Tuple[Tuple[int, ...], ...] = (
    (-381, 37387, 157, 2181, -571, -12472, 7635, 190935, -52962, 15483),
    (-935, 61626, -433, 5132, 2360, -36290, 16907, 493402, -122896, 38322),
    (-1555, 80244, -2413, 9493, 17477, -78050, 26336, 849550, -192599, 65573),
    (-2207, 93726, -5257, 14568, 60294, -139524, 33815, 1223565, -251105, 97043),
    (-2857, 103575, -8840, 19983, 129310, -202520, 34460, 1590602, -285510, 128905),
    (-3487, 110833, -13165, 25039, 207011, -248916, 26978, 1943798, -293389, 157554),
    (-4086, 115607, -18000, 29029, 308000, -280120, 15223, 2253291, -283966, 183702),
    (-4657, 116186, -22638, 31585, 422427, -291413, 2778, 2519291, -265429, 204949),
    (-5196, 111625, -26299, 32929, 542564, -288300, -7810, 2742661, -245145, 221929),
    (-5681, 104806, -29220, 33153, 659283, -266222, -17051, 2921888, -224940, 232686),
    (-6112, 96960, -31421, 32540, 774341, -246280, -20403, 3057950, -211309, 240423),
    (-6495, 89250, -33037, 31205, 855569, -223540, -20642, 3198779, -195361, 242726),
)
FROZEN_B133_Q8: Tuple[int, ...] = (418, 962, 1505, 2016, 2476, 2896, 3289, 3683, 4086, 4476, 4847, 5180)


@dataclass(frozen=True)
class SymbolicContextState9FP64:
    """9-scalar streaming state `(3 CGM + 3 fast + 3 slow telemetry)` in `float64`."""

    cgm: SymbolicState3FP64
    fast_basal: float
    fast_bolus: float
    fast_carbs: float
    slow_basal: float
    slow_bolus: float
    slow_carbs: float


@dataclass(frozen=True)
class SymbolicContextState9FP:
    """36-byte multi-scale C99 `int32_t` streaming state (`Q8` CGM + `Q18` insulin + `Q14` carbs)."""

    cgm: SymbolicState3Q8
    fast_basal_q18: int
    fast_bolus_q18: int
    fast_carbs_q14: int
    slow_basal_q18: int
    slow_bolus_q18: int
    slow_carbs_q14: int


@dataclass(frozen=True)
class SymbolicContextState9Rat:
    """Exact rational 9-state streaming memory matching Lean 4 `SymContextState9Rat`."""

    cgm: SymbolicState3Rat
    fast_basal: Fraction
    fast_bolus: Fraction
    fast_carbs: Fraction
    slow_basal: Fraction
    slow_bolus: Fraction
    slow_carbs: Fraction


def c99_rounded_div5(value: int) -> int:
    """Exact C99 symmetric-half-away-from-zero `ctx_rounded_div5(value)` (`(mag + 2) // 5`)."""
    iv = int(value)
    if iv < 0:
        return -(((-iv) + 2) // 5)
    return (iv + 2) // 5


def c99_rounded_div25(value: int) -> int:
    """Exact C99 symmetric-half-away-from-zero `ctx_rounded_div25(value)` (`(mag + 12) // 25`)."""
    iv = int(value)
    if iv < 0:
        return -(((-iv) + 12) // 25)
    return (iv + 12) // 25


def c99_trunc_div25(value: int) -> int:
    """Exact ISO C99 §6.5.5 toward-zero integer division `value / 25`."""
    iv = int(value)
    if iv < 0:
        return -((-iv) // 25)
    return iv // 25


def basal_u_to_q18(basal_5m_u: float) -> int:
    """Quantize 5-minute basal insulin in `U` (`[0, 2.50] U`) to `Q18` (`[0, 655360]`)."""
    v = 0.0 if not np.isfinite(basal_5m_u) else min(SYMBOLIC_CTX_MAX_BASAL_U_5M, max(0.0, float(basal_5m_u)))
    return min(C99_CTX_MAX_BASAL_Q18, max(0, int(np.rint(v * C99_CTX_SCALE_INS_Q18))))


def bolus_u_to_q18(bolus_5m_u: float) -> int:
    """Quantize 5-minute bolus insulin in `U` (`[0, 25.0] U`) to `Q18` (`[0, 6553600]`)."""
    v = 0.0 if not np.isfinite(bolus_5m_u) else min(SYMBOLIC_CTX_MAX_BOLUS_U_5M, max(0.0, float(bolus_5m_u)))
    return min(C99_CTX_MAX_BOLUS_Q18, max(0, int(np.rint(v * C99_CTX_SCALE_INS_Q18))))


def carbs_g_to_q14(carbs_5m_g: float) -> int:
    """Quantize 5-minute carbohydrates in `g` (`[0, 250.0] g`) to `Q14` (`[0, 4096000]`)."""
    v = 0.0 if not np.isfinite(carbs_5m_g) else min(SYMBOLIC_CTX_MAX_CARBS_G_5M, max(0.0, float(carbs_5m_g)))
    return min(C99_CTX_MAX_CARBS_Q14, max(0, int(np.rint(v * C99_CTX_SCALE_CARB_Q14))))


def _clamp_ctx_inputs_fp64(basal_u: float, bolus_u: float, carbs_g: float) -> Tuple[float, float, float]:
    b_bas = 0.0 if not np.isfinite(basal_u) else min(SYMBOLIC_CTX_MAX_BASAL_U_5M, max(0.0, float(basal_u)))
    b_bol = 0.0 if not np.isfinite(bolus_u) else min(SYMBOLIC_CTX_MAX_BOLUS_U_5M, max(0.0, float(bolus_u)))
    c_crb = 0.0 if not np.isfinite(carbs_g) else min(SYMBOLIC_CTX_MAX_CARBS_G_5M, max(0.0, float(carbs_g)))
    return b_bas, b_bol, c_crb


def symbolic_context_reset_fp64(
    glucose_mgdl: float,
    basal_u: float = 0.0,
    bolus_u: float = 0.0,
    carbs_g: float = 0.0,
) -> SymbolicContextState9FP64:
    bas, bol, crb = _clamp_ctx_inputs_fp64(basal_u, bolus_u, carbs_g)
    lf = SYMBOLIC_GAIN_CTX_FAST_FP64
    ls = SYMBOLIC_GAIN_CTX_SLOW_FP64
    return SymbolicContextState9FP64(
        cgm=symbolic_reset_fp64(glucose_mgdl),
        fast_basal=lf * bas,
        fast_bolus=lf * bol,
        fast_carbs=lf * crb,
        slow_basal=ls * bas,
        slow_bolus=ls * bol,
        slow_carbs=ls * crb,
    )


def symbolic_context_update_fp64(
    state: SymbolicContextState9FP64,
    glucose_mgdl: float,
    basal_u: float = 0.0,
    bolus_u: float = 0.0,
    carbs_g: float = 0.0,
) -> SymbolicContextState9FP64:
    bas, bol, crb = _clamp_ctx_inputs_fp64(basal_u, bolus_u, carbs_g)
    lf = SYMBOLIC_GAIN_CTX_FAST_FP64
    ls = SYMBOLIC_GAIN_CTX_SLOW_FP64
    return SymbolicContextState9FP64(
        cgm=symbolic_update_fp64(state.cgm, glucose_mgdl),
        fast_basal=(1.0 - lf) * state.fast_basal + lf * bas,
        fast_bolus=(1.0 - lf) * state.fast_bolus + lf * bol,
        fast_carbs=(1.0 - lf) * state.fast_carbs + lf * crb,
        slow_basal=(1.0 - ls) * state.slow_basal + ls * bas,
        slow_bolus=(1.0 - ls) * state.slow_bolus + ls * bol,
        slow_carbs=(1.0 - ls) * state.slow_carbs + ls * crb,
    )


def symbolic_context_features10_fp64(state: SymbolicContextState9FP64) -> np.ndarray:
    phi4 = symbolic_features4_fp64(state.cgm)
    return np.array(
        [
            phi4[0],
            phi4[1],
            phi4[2],
            phi4[3],
            state.fast_basal,
            state.fast_bolus,
            state.fast_carbs,
            state.slow_basal,
            state.slow_bolus,
            state.slow_carbs,
        ],
        dtype=np.float64,
    )


def symbolic_forecast_133p_fp64(
    state: SymbolicContextState9FP64,
    w133: np.ndarray = FROZEN_W133_FP64,
    b133: np.ndarray = FROZEN_B133_FP64,
) -> np.ndarray:
    """Return 12-horizon `+5..+60 min` clipped forecasts in `mg/dL` using `Symbolic_context 133p`."""
    phi10 = symbolic_context_features10_fp64(state)
    offsets = phi10 @ w133.T + b133
    return np.clip(state.cgm.last + offsets, SYMBOLIC_CLIP_LOW_MGDL, SYMBOLIC_CLIP_HIGH_MGDL)


def symbolic_context_reset_fp(
    g0_q8: int,
    basal0_q18: int = 0,
    bolus0_q18: int = 0,
    carbs0_q14: int = 0,
) -> SymbolicContextState9FP:
    bas = int(basal0_q18)
    bol = int(bolus0_q18)
    crb = int(carbs0_q14)
    return SymbolicContextState9FP(
        cgm=symbolic_reset_q8(int(g0_q8)),
        fast_basal_q18=c99_rounded_div5(bas),
        fast_bolus_q18=c99_rounded_div5(bol),
        fast_carbs_q14=c99_rounded_div5(crb),
        slow_basal_q18=c99_rounded_div25(bas),
        slow_bolus_q18=c99_rounded_div25(bol),
        slow_carbs_q14=c99_rounded_div25(crb),
    )


def symbolic_context_update_fp(
    state: SymbolicContextState9FP,
    g_q8: int,
    basal_q18: int = 0,
    bolus_q18: int = 0,
    carbs_q14: int = 0,
) -> SymbolicContextState9FP:
    bas = int(basal_q18)
    bol = int(bolus_q18)
    crb = int(carbs_q14)
    return SymbolicContextState9FP(
        cgm=symbolic_update_q8(state.cgm, int(g_q8)),
        fast_basal_q18=state.fast_basal_q18 + c99_rounded_div5(bas - state.fast_basal_q18),
        fast_bolus_q18=state.fast_bolus_q18 + c99_rounded_div5(bol - state.fast_bolus_q18),
        fast_carbs_q14=state.fast_carbs_q14 + c99_rounded_div5(crb - state.fast_carbs_q14),
        slow_basal_q18=state.slow_basal_q18 + c99_rounded_div25(bas - state.slow_basal_q18),
        slow_bolus_q18=state.slow_bolus_q18 + c99_rounded_div25(bol - state.slow_bolus_q18),
        slow_carbs_q14=state.slow_carbs_q14 + c99_rounded_div25(crb - state.slow_carbs_q14),
    )


def _c99_context_acc_q32(
    state: SymbolicContextState9FP,
    w_q14_row: Sequence[int],
) -> int:
    f4 = symbolic_features4_q8(state.cgm)
    return (
        (f4[0] * int(w_q14_row[0])) * 1024
        + (f4[1] * int(w_q14_row[1])) * 1024
        + (f4[2] * int(w_q14_row[2])) * 1024
        + (f4[3] * int(w_q14_row[3])) * 1024
        + (state.fast_basal_q18 * int(w_q14_row[4]))
        + (state.fast_bolus_q18 * int(w_q14_row[5]))
        + (state.fast_carbs_q14 * int(w_q14_row[6])) * 16
        + (state.slow_basal_q18 * int(w_q14_row[7]))
        + (state.slow_bolus_q18 * int(w_q14_row[8]))
        + (state.slow_carbs_q14 * int(w_q14_row[9])) * 16
    )


def symbolic_forecast_133p_q8(
    state: SymbolicContextState9FP,
    w133_q14: Sequence[Sequence[int]] = FROZEN_W133_Q14,
    b133_q8: Sequence[int] = FROZEN_B133_Q8,
) -> Tuple[int, ...]:
    """Return 12-horizon `+5..+60 min` bit-exact C99 Q8 integer forecasts for `Symbolic_context 133p`."""
    out: List[int] = []
    for h in range(12):
        delta_q8 = int(b133_q8[h]) + c99_rounded_shift(_c99_context_acc_q32(state, w133_q14[h]), 24)
        out.append(c99_clip_q8(state.cgm.last + delta_q8))
    return tuple(out)


def symbolic_context_reset_rat(
    g0: Fraction,
    basal0: Fraction = Fraction(0, 1),
    bolus0: Fraction = Fraction(0, 1),
    carbs0: Fraction = Fraction(0, 1),
) -> SymbolicContextState9Rat:
    lf = SYMBOLIC_GAIN_CTX_FAST_RAT
    ls = SYMBOLIC_GAIN_CTX_SLOW_RAT
    bas, bol, crb = Fraction(basal0), Fraction(bolus0), Fraction(carbs0)
    return SymbolicContextState9Rat(
        cgm=symbolic_reset_rat(g0),
        fast_basal=lf * bas,
        fast_bolus=lf * bol,
        fast_carbs=lf * crb,
        slow_basal=ls * bas,
        slow_bolus=ls * bol,
        slow_carbs=ls * crb,
    )


def symbolic_context_update_rat(
    state: SymbolicContextState9Rat,
    g: Fraction,
    basal: Fraction = Fraction(0, 1),
    bolus: Fraction = Fraction(0, 1),
    carbs: Fraction = Fraction(0, 1),
) -> SymbolicContextState9Rat:
    lf = SYMBOLIC_GAIN_CTX_FAST_RAT
    ls = SYMBOLIC_GAIN_CTX_SLOW_RAT
    bas, bol, crb = Fraction(basal), Fraction(bolus), Fraction(carbs)
    return SymbolicContextState9Rat(
        cgm=symbolic_update_rat(state.cgm, g),
        fast_basal=(Fraction(1, 1) - lf) * state.fast_basal + lf * bas,
        fast_bolus=(Fraction(1, 1) - lf) * state.fast_bolus + lf * bol,
        fast_carbs=(Fraction(1, 1) - lf) * state.fast_carbs + lf * crb,
        slow_basal=(Fraction(1, 1) - ls) * state.slow_basal + ls * bas,
        slow_bolus=(Fraction(1, 1) - ls) * state.slow_bolus + ls * bol,
        slow_carbs=(Fraction(1, 1) - ls) * state.slow_carbs + ls * crb,
    )


def symbolic_context_features10_rat(state: SymbolicContextState9Rat) -> Tuple[Fraction, ...]:
    f4 = symbolic_features4_rat(state.cgm)
    return (
        f4[0],
        f4[1],
        f4[2],
        f4[3],
        state.fast_basal,
        state.fast_bolus,
        state.fast_carbs,
        state.slow_basal,
        state.slow_bolus,
        state.slow_carbs,
    )


def symbolic_forecast_133p_rat(state: SymbolicContextState9Rat) -> Tuple[Fraction, ...]:
    """Exact rational 12-horizon forecast matching Lean 4 `symForecastContextRat`."""
    feat = symbolic_context_features10_rat(state)
    out: List[Fraction] = []
    for h in range(12):
        delta = FROZEN_B133_RAT[h] + sum((feat[j] * FROZEN_W133_RAT[h][j] for j in range(10)), Fraction(0, 1))
        out.append(_clip_rat(state.cgm.last + delta))
    return tuple(out)


def symbolic_context_stream_series(
    glucose_mgdl: Sequence[float] | np.ndarray,
    basal_5m_u: Optional[Sequence[float] | np.ndarray] = None,
    bolus_5m_u: Optional[Sequence[float] | np.ndarray] = None,
    carbs_5m_g: Optional[Sequence[float] | np.ndarray] = None,
    *,
    fixed_point_fp: bool = False,
    time_minutes: Optional[Sequence[float] | np.ndarray] = None,
    max_step_gap_minutes: float = 7.5,
    w_override_fp64: Optional[np.ndarray] = None,
    b_override_fp64: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causally stream a multimodal `(CGM, basal_5m_u, bolus_5m_u, carbs_5m_g)` series with `133p`."""
    g_arr = np.asarray(glucose_mgdl, dtype=np.float64).ravel()
    n = int(g_arr.size)
    bas_arr = np.zeros(n, dtype=np.float64) if basal_5m_u is None else np.asarray(basal_5m_u, dtype=np.float64).ravel()
    bol_arr = np.zeros(n, dtype=np.float64) if bolus_5m_u is None else np.asarray(bolus_5m_u, dtype=np.float64).ravel()
    crb_arr = np.zeros(n, dtype=np.float64) if carbs_5m_g is None else np.asarray(carbs_5m_g, dtype=np.float64).ravel()
    t_arr = None if time_minutes is None else np.asarray(time_minutes, dtype=np.float64).ravel()
    if not (len(bas_arr) == len(bol_arr) == len(crb_arr) == n):
        raise ValueError("glucose_mgdl, basal_5m_u, bolus_5m_u, and carbs_5m_g must have identical lengths.")
    if t_arr is not None and len(t_arr) != n:
        raise ValueError("time_minutes must have the same length as glucose_mgdl.")

    feats = np.full((n, 10), np.nan, dtype=np.float64)
    preds = np.full((n, 12), np.nan, dtype=np.float64)
    stale = np.zeros(n, dtype=np.int64)

    w133 = FROZEN_W133_FP64 if w_override_fp64 is None else np.asarray(w_override_fp64, dtype=np.float64)
    b133 = FROZEN_B133_FP64 if b_override_fp64 is None else np.asarray(b_override_fp64, dtype=np.float64)
    w133_q14 = tuple(tuple(int(x) for x in row) for row in np.rint(w133 * C99_CTX_SCALE_CARB_Q14).astype(np.int64))
    b133_q8 = tuple(int(x) for x in np.rint(b133 * C99_Q8_SCALE).astype(np.int64))

    last_valid_t: Optional[float] = None
    misses = 0

    if not fixed_point_fp:
        st_fp: Optional[SymbolicContextState9FP64] = None
        last_fc: Optional[np.ndarray] = None
        last_feat: Optional[np.ndarray] = None
        for i in range(n):
            gi = float(g_arr[i])
            ti = float(t_arr[i]) if t_arr is not None else float(i * 5.0)
            if np.isfinite(gi):
                need_reset = (
                    st_fp is None
                    or misses > 0
                    or (
                        last_valid_t is not None
                        and (not np.isfinite(ti) or (ti - last_valid_t) > max_step_gap_minutes or (ti - last_valid_t) <= 0.0)
                    )
                )
                if need_reset:
                    st_fp = symbolic_context_reset_fp64(gi, bas_arr[i], bol_arr[i], crb_arr[i])
                else:
                    st_fp = symbolic_context_update_fp64(st_fp, gi, bas_arr[i], bol_arr[i], crb_arr[i])  # type: ignore[arg-type]
                last_feat = symbolic_context_features10_fp64(st_fp)
                last_fc = symbolic_forecast_133p_fp64(st_fp, w133=w133, b133=b133)
                last_valid_t = ti
                misses = 0
            else:
                misses += 1
            stale[i] = misses
            if last_feat is not None and last_fc is not None:
                feats[i] = last_feat
                preds[i] = last_fc
    else:
        st_q: Optional[SymbolicContextState9FP] = None
        last_fc_q: Optional[np.ndarray] = None
        last_feat_q: Optional[np.ndarray] = None
        inv_q8 = 1.0 / float(C99_Q8_SCALE)
        inv_q18 = 1.0 / float(C99_CTX_SCALE_INS_Q18)
        inv_q14 = 1.0 / float(C99_CTX_SCALE_CARB_Q14)
        for i in range(n):
            gi = float(g_arr[i])
            ti = float(t_arr[i]) if t_arr is not None else float(i * 5.0)
            if np.isfinite(gi):
                gq = glucose_mgdl_to_q8(gi)
                bas_q = basal_u_to_q18(bas_arr[i])
                bol_q = bolus_u_to_q18(bol_arr[i])
                crb_q = carbs_g_to_q14(crb_arr[i])
                need_reset = (
                    st_q is None
                    or misses > 0
                    or (
                        last_valid_t is not None
                        and (not np.isfinite(ti) or (ti - last_valid_t) > max_step_gap_minutes or (ti - last_valid_t) <= 0.0)
                    )
                )
                if need_reset:
                    st_q = symbolic_context_reset_fp(gq, bas_q, bol_q, crb_q)
                else:
                    st_q = symbolic_context_update_fp(st_q, gq, bas_q, bol_q, crb_q)  # type: ignore[arg-type]
                f4_q8 = symbolic_features4_q8(st_q.cgm)
                last_feat_q = np.array(
                    [
                        f4_q8[0] * inv_q8,
                        f4_q8[1] * inv_q8,
                        f4_q8[2] * inv_q8,
                        f4_q8[3] * inv_q8,
                        st_q.fast_basal_q18 * inv_q18,
                        st_q.fast_bolus_q18 * inv_q18,
                        st_q.fast_carbs_q14 * inv_q14,
                        st_q.slow_basal_q18 * inv_q18,
                        st_q.slow_bolus_q18 * inv_q18,
                        st_q.slow_carbs_q14 * inv_q14,
                    ],
                    dtype=np.float64,
                )
                fc_q8 = symbolic_forecast_133p_q8(st_q, w133_q14=w133_q14, b133_q8=b133_q8)
                last_fc_q = np.array(fc_q8, dtype=np.float64) * inv_q8
                last_valid_t = ti
                misses = 0
            else:
                misses += 1
            stale[i] = misses
            if last_feat_q is not None and last_fc_q is not None:
                feats[i] = last_feat_q
                preds[i] = last_fc_q

    return feats, preds, stale


def _extract_context_channels_3d(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract `(glucose_mgdl, basal_5m_u, bolus_5m_u, carbs_5m_g)` of shape `(N, L)` from 2-D or 3-D `X`."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 2:
        z = np.zeros_like(arr)
        return arr, z, z, z
    if arr.ndim == 3 and arr.shape[2] >= 1:
        g = arr[:, :, 0]
        bas = arr[:, :, 1] if arr.shape[2] >= 2 else np.zeros_like(g)
        bol = arr[:, :, 2] if arr.shape[2] >= 3 else np.zeros_like(g)
        crb = arr[:, :, 3] if arr.shape[2] >= 4 else np.zeros_like(g)
        return g, bas, bol, crb
    raise ValueError(f"Expected 2-D [N, L] or 3-D [N, L, C] array, got {arr.shape}.")


class SymbolicContext133pPredictor(WindowForecaster):
    """133-parameter 9-state multimodal `(CGM + basal + bolus + carbs)` forecaster (`36 B` C99 state).

    Scientific Governance Note (KU Leuven & OhioT1DM Empirical Audit)
    -----------------------------------------------------------------
    1. **Observational Closed-Loop Confounding (`FROZEN_W133_*`)**: The default frozen weights were
       estimated on observational Medtronic 780G telemetry, where auto-basal rises *because* glucose
       is high (`w[:, 7] > 0`) and dips `< 90 mg/dL` trigger pump suspension + rescue carbohydrates
       (`w[:, 3] > 1 + w[:, 0]`, giving non-monotonic low-glucose rebound `d(y_hat)/dG < 0`).
       Consequently, frozen weights are a **passive closed-loop AID monitor** and MUST NOT be used
       unconstrained for counterfactual `do(insulin)` simulation, MPC dosing optimization, or
       standalone model-only PLGS without `PhysioSafePredictiveShieldQ18` or setting
       `enforce_causal_pharmacology=True` and `enforce_monotone_low_glucose=True`.
    2. **Multi-Scale `Q8/Q18/Q14` Precision**: Eliminates the `> 9.15 mg/dL` naive-`Q8` slow-basal
       deadband drift and guarantees `< 0.1110 mg/dL` end-to-end quantization discrepancy covered by
       `C99_CTX_GUARD_BAND_Q8 = 29` (`0.1133 mg/dL`).
    """

    model_id = "iints-symbolic-context-133p-v1"
    architecture: Literal["ridge"] = "ridge"
    clinical_use: bool = False
    medical_device: bool = False
    validated_max_horizon_minutes: int = 60

    def __init__(
        self,
        *,
        target_horizon_minutes: int = 30,
        fixed_point_fp: bool = False,
        allow_personal_refit: bool = False,
        refit_ridge_alpha: float = 25.0,
        enforce_causal_pharmacology: bool = True,
        enforce_monotone_low_glucose: bool = True,
        model_id: Optional[str] = None,
    ) -> None:
        if int(target_horizon_minutes) not in SYMBOLIC_HORIZONS_MINUTES:
            raise ValueError(
                f"target_horizon_minutes must be one of {SYMBOLIC_HORIZONS_MINUTES}, got {target_horizon_minutes}."
            )
        self.target_horizon_minutes = int(target_horizon_minutes)
        self.fixed_point_fp = bool(fixed_point_fp)
        self.allow_personal_refit = bool(allow_personal_refit)
        self.refit_ridge_alpha = float(refit_ridge_alpha)
        self.enforce_causal_pharmacology = bool(enforce_causal_pharmacology)
        self.enforce_monotone_low_glucose = bool(enforce_monotone_low_glucose)
        default_id = "iints-symbolic-context-133p-fp-v1" if self.fixed_point_fp else "iints-symbolic-context-133p-v1"
        self.model_id = default_id if model_id is None else str(model_id)
        self.weights_fp64 = FROZEN_W133_FP64.copy()
        self.bias_fp64 = FROZEN_B133_FP64.copy()
        self._apply_scientific_projections(zero_rescue_rebound=True)
        self._conformal_state = None

    def _apply_scientific_projections(self, *, zero_rescue_rebound: bool) -> None:
        if self.enforce_monotone_low_glucose:
            if zero_rescue_rebound:
                self.weights_fp64[:, 0] = 0.0
                self.weights_fp64[:, 3] = np.minimum(0.0, self.weights_fp64[:, 3])
                self.bias_fp64[:] = 0.0
            else:
                self.weights_fp64[:, 0] = np.maximum(-1.0, self.weights_fp64[:, 0])
                self.weights_fp64[:, 3] = np.minimum(1.0 + self.weights_fp64[:, 0], self.weights_fp64[:, 3])
        if self.enforce_causal_pharmacology:
            self.weights_fp64 = project_context_weights_causal(
                self.weights_fp64,
                enforce_monotone_low_glucose=self.enforce_monotone_low_glucose,
            )

    @property
    def parameter_count(self) -> int:
        return 133

    @property
    def state_bytes_c99(self) -> int:
        return 36

    def _horizon_col(self, horizon_minutes: Optional[int] = None) -> int:
        h = self.target_horizon_minutes if horizon_minutes is None else int(horizon_minutes)
        if h not in SYMBOLIC_HORIZONS_MINUTES:
            raise ValueError(f"Horizon {h} min outside native symbolic grid {SYMBOLIC_HORIZONS_MINUTES}.")
        return h // 5 - 1

    def _stream_windows(self, X: np.ndarray, *, use_fixed_point: bool) -> Tuple[np.ndarray, np.ndarray]:
        g_mat, bas_mat, bol_mat, crb_mat = _extract_context_channels_3d(X)
        n_rows = len(g_mat)
        feats_out = np.empty((n_rows, 10), dtype=np.float64)
        preds_out = np.empty((n_rows, 12), dtype=np.float64)
        for r in range(n_rows):
            f_r, p_r, _ = symbolic_context_stream_series(
                g_mat[r],
                bas_mat[r],
                bol_mat[r],
                crb_mat[r],
                fixed_point_fp=use_fixed_point,
                w_override_fp64=self.weights_fp64,
                b_override_fp64=self.bias_fp64,
            )
            if np.isfinite(f_r[-1, 0]):
                feats_out[r] = f_r[-1]
                preds_out[r] = p_r[-1]
            else:
                feats_out[r] = np.array([120.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
                preds_out[r] = np.full(12, 120.0, dtype=np.float64)
        return feats_out, preds_out

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "SymbolicContext133pPredictor":
        g_tr, _, _, _ = _extract_context_channels_3d(X_train)
        y_tr = np.asarray(y_train, dtype=np.float64)
        if len(g_tr) != len(y_tr):
            raise ValueError("X_train and y_train must have identical row counts.")

        if self.allow_personal_refit and len(g_tr) >= 24:
            phi10, _ = self._stream_windows(X_train, use_fixed_point=False)
            if y_tr.ndim == 2 and y_tr.shape[1] == 12:
                deltas = y_tr - phi10[:, 0:1]
                self.weights_fp64, self.bias_fp64 = _fit_standardized_ridge_folded(phi10, deltas, self.refit_ridge_alpha)
            else:
                col = self._horizon_col()
                deltas_1 = y_tr.ravel() - phi10[:, 0]
                w_row, b_row = _fit_standardized_ridge_folded(phi10, deltas_1, self.refit_ridge_alpha)
                self.weights_fp64 = self.weights_fp64.copy()
                self.bias_fp64 = self.bias_fp64.copy()
                self.weights_fp64[col] = w_row[0]
                self.bias_fp64[col] = b_row[0]
            self._apply_scientific_projections(zero_rescue_rebound=False)

        if X_val is not None and y_val is not None and len(X_val) > 0:
            self.calibrate_conformal(X_val, np.asarray(y_val, dtype=np.float64).ravel())
        return self

    def scientific_validity_report(self) -> Dict[str, Any]:
        """Return causal pharmacology and glucose-monotonicity diagnostics for `133p` weights."""
        return audit_symbolic_scientific_validity(self.weights_fp64, is_quadratic_11p=False)

    def predict_counterfactual_intervention(
        self,
        X: np.ndarray,
        *,
        delta_basal_5m_u: float = 0.0,
        delta_bolus_5m_u: float = 0.0,
        delta_carbs_5m_g: float = 0.0,
    ) -> np.ndarray:
        """Evaluate a counterfactual exogenous step intervention (`do(insulin, carbs)`) at the final tick.

        Raises `ValueError` if `scientific_validity_report()["safe_for_counterfactual_intervention"]`
        is `False` (e.g., when using unprojected observational closed-loop weights where insulin
        confounding predicts higher glucose after `do(+basal)`).
        """
        report = self.scientific_validity_report()
        if not report["safe_for_counterfactual_intervention"]:
            raise ValueError(
                "Active SymbolicContext133pPredictor weights exhibit observational closed-loop "
                "pharmacology confounding (positive insulin or negative carbohydrate weights) and "
                "cannot be used for counterfactual do(insulin, carbs) simulation. Instantiate or "
                "refit with enforce_causal_pharmacology=True."
            )
        g_mat, bas_mat, bol_mat, crb_mat = _extract_context_channels_3d(X)
        bas_cf = np.clip(bas_mat.copy(), 0.0, SYMBOLIC_CTX_MAX_BASAL_U_5M)
        bol_cf = np.clip(bol_mat.copy(), 0.0, SYMBOLIC_CTX_MAX_BOLUS_U_5M)
        crb_cf = np.clip(crb_mat.copy(), 0.0, SYMBOLIC_CTX_MAX_CARBS_G_5M)
        bas_cf[:, -1] = np.clip(bas_cf[:, -1] + float(delta_basal_5m_u), 0.0, SYMBOLIC_CTX_MAX_BASAL_U_5M)
        bol_cf[:, -1] = np.clip(bol_cf[:, -1] + float(delta_bolus_5m_u), 0.0, SYMBOLIC_CTX_MAX_BOLUS_U_5M)
        crb_cf[:, -1] = np.clip(crb_cf[:, -1] + float(delta_carbs_5m_g), 0.0, SYMBOLIC_CTX_MAX_CARBS_G_5M)
        x_cf = np.stack([g_mat, bas_cf, bol_cf, crb_cf], axis=2)
        return self.predict_multi_horizon(x_cf)

    def predict_multi_horizon(self, X: np.ndarray) -> np.ndarray:
        _, preds_12 = self._stream_windows(X, use_fixed_point=self.fixed_point_fp)
        return preds_12

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_multi_horizon(X)[:, self._horizon_col()]

    def to_checkpoint_dict(self) -> Dict[str, Any]:
        return {
            "schema": "iints-symbolic-context-133p-v1",
            "model_id": self.model_id,
            "parameter_count": self.parameter_count,
            "state_bytes_c99": self.state_bytes_c99,
            "target_horizon_minutes": self.target_horizon_minutes,
            "fixed_point_fp": self.fixed_point_fp,
            "allow_personal_refit": self.allow_personal_refit,
            "refit_ridge_alpha": self.refit_ridge_alpha,
            "enforce_causal_pharmacology": self.enforce_causal_pharmacology,
            "enforce_monotone_low_glucose": self.enforce_monotone_low_glucose,
            "weights_fp64": self.weights_fp64.tolist(),
            "bias_fp64": self.bias_fp64.tolist(),
            "conformal_state": self._serialize_conformal(),
            "clinical_use": False,
            "medical_device": False,
        }

    @classmethod
    def from_checkpoint_dict(cls, payload: Dict[str, Any]) -> "SymbolicContext133pPredictor":
        inst = cls(
            target_horizon_minutes=int(payload.get("target_horizon_minutes", 30)),
            fixed_point_fp=bool(payload.get("fixed_point_fp", False)),
            allow_personal_refit=bool(payload.get("allow_personal_refit", False)),
            refit_ridge_alpha=float(payload.get("refit_ridge_alpha", 25.0)),
            enforce_causal_pharmacology=bool(payload.get("enforce_causal_pharmacology", True)),
            enforce_monotone_low_glucose=bool(payload.get("enforce_monotone_low_glucose", True)),
            model_id=str(payload.get("model_id", cls.model_id)),
        )
        if "weights_fp64" in payload:
            inst.weights_fp64 = np.asarray(payload["weights_fp64"], dtype=np.float64)
        if "bias_fp64" in payload:
            inst.bias_fp64 = np.asarray(payload["bias_fp64"], dtype=np.float64)
        inst._restore_conformal(payload)
        return inst


def c99_predictive_safety_shield_step(
    iob_q18: int,
    forecasts_12_q8: Sequence[int],
    u_proposed_q18: int,
    suspend_q8: int = 70 * C99_Q8_SCALE,
    guard_band_q8: int = C99_CTX_GUARD_BAND_Q8,
    u_max_q18: int = C99_CTX_MAX_BASAL_Q18,
    iob_max_q18: int = 10 * C99_CTX_SCALE_INS_Q18,
) -> Tuple[int, int]:
    """Bit-exact C99 `predictive_safety_shield_step` returning `(u_cmd_q18, iob_next_q18)`.

    Formally proven in Lean 4 (`IintsSdkProofs.SymbolicContextAndShield`) to guarantee:
    1. `0 <= u_cmd_q18 <= u_max_q18` under arbitrary negative or runaway upstream proposals;
    2. Inductive integer invariance `0 <= iob_next_q18 <= iob_max_q18` with conservative floor
       clearance `iob - iob / 25 >= (24/25) * iob`;
    3. Zero missed exact-model predictive hypo suspends (`u_cmd_q18 = 0`) whenever
       `guard_band_q8 / 256 >= Delta_Q` (`29 / 256 = 0.11328125 >= 0.110949 mg/dL` for `133p`).
    """
    if len(forecasts_12_q8) != 12:
        raise ValueError(f"forecasts_12_q8 must have exact length 12, got {len(forecasts_12_q8)}.")
    y_min_q8 = int(forecasts_12_q8[0])
    for k in range(1, 12):
        fk = int(forecasts_12_q8[k])
        if fk < y_min_q8:
            y_min_q8 = fk

    iob_cur = int(iob_q18)
    iob_rem = iob_cur - c99_trunc_div25(iob_cur)
    raw_avail = int(iob_max_q18) - iob_rem
    iob_avail = 0 if raw_avail < 0 else raw_avail

    if y_min_q8 <= int(suspend_q8) + int(guard_band_q8):
        u_cmd = 0
    else:
        u_cap = int(u_max_q18) if int(u_max_q18) < iob_avail else iob_avail
        u_prop = int(u_proposed_q18)
        if u_prop <= 0:
            u_cmd = 0
        elif u_cap < u_prop:
            u_cmd = u_cap
        else:
            u_cmd = u_prop
    return u_cmd, iob_rem + u_cmd


class PredictiveSafetyShieldQ18:
    """Stateful `Q8/Q18` fixed-point predictive safety shield wrapper for `IINTS-SDK` controllers.

    Pre-clinical research software (`clinical_use = False`, `medical_device = False`). Note that
    an actuation shield can only cap or zero future insulin commands and cannot withdraw insulin
    already delivered subcutaneously.
    """

    clinical_use: bool = False
    medical_device: bool = False

    def __init__(
        self,
        *,
        suspend_threshold_mgdl: float = 70.0,
        guard_band_q8: int = C99_CTX_GUARD_BAND_Q8,
        max_step_insulin_u: float = 2.50,
        max_iob_u: float = 10.0,
        initial_iob_u: float = 0.0,
    ) -> None:
        self.suspend_q8 = int(np.rint(float(suspend_threshold_mgdl) * C99_Q8_SCALE))
        self.guard_band_q8 = int(guard_band_q8)
        self.u_max_q18 = max(0, int(np.rint(float(max_step_insulin_u) * C99_CTX_SCALE_INS_Q18)))
        self.iob_max_q18 = max(0, int(np.rint(float(max_iob_u) * C99_CTX_SCALE_INS_Q18)))
        init_q18 = max(0, int(np.rint(float(initial_iob_u) * C99_CTX_SCALE_INS_Q18)))
        self.iob_q18: int = min(self.iob_max_q18, init_q18)

    def reset(self, initial_iob_u: float = 0.0) -> None:
        init_q18 = max(0, int(np.rint(float(initial_iob_u) * C99_CTX_SCALE_INS_Q18)))
        self.iob_q18 = min(self.iob_max_q18, init_q18)

    def get_state(self) -> Dict[str, int]:
        return {
            "iob_q18": int(self.iob_q18),
            "suspend_q8": int(self.suspend_q8),
            "guard_band_q8": int(self.guard_band_q8),
            "u_max_q18": int(self.u_max_q18),
            "iob_max_q18": int(self.iob_max_q18),
        }

    def set_state(self, state: Dict[str, int]) -> None:
        if "iob_q18" in state:
            self.iob_q18 = int(state["iob_q18"])

    def step_q18(self, forecasts_12_q8: Sequence[int], u_proposed_q18: int) -> Tuple[int, int]:
        u_cmd, iob_next = c99_predictive_safety_shield_step(
            self.iob_q18,
            forecasts_12_q8,
            int(u_proposed_q18),
            suspend_q8=self.suspend_q8,
            guard_band_q8=self.guard_band_q8,
            u_max_q18=self.u_max_q18,
            iob_max_q18=self.iob_max_q18,
        )
        self.iob_q18 = iob_next
        return u_cmd, iob_next

    def step(self, forecasts_12_mgdl: Sequence[float] | np.ndarray, proposed_insulin_u: float) -> Dict[str, float | bool | int]:
        fc_arr = np.asarray(forecasts_12_mgdl, dtype=np.float64).ravel()
        if fc_arr.size != 12:
            raise ValueError(f"Expected 12-horizon forecast (+5..+60 min), got shape {fc_arr.shape}.")
        fc_q8 = [glucose_mgdl_to_q8(float(v)) for v in fc_arr]
        u_prop_q18 = (
            0
            if (not np.isfinite(proposed_insulin_u) or proposed_insulin_u <= 0.0)
            else int(np.rint(float(proposed_insulin_u) * C99_CTX_SCALE_INS_Q18))
        )
        u_cmd_q18, iob_next_q18 = self.step_q18(fc_q8, u_prop_q18)
        inv_q18 = 1.0 / float(C99_CTX_SCALE_INS_Q18)
        return {
            "approved_insulin_u": float(u_cmd_q18) * inv_q18,
            "iob_next_u": float(iob_next_q18) * inv_q18,
            "u_cmd_q18": int(u_cmd_q18),
            "iob_next_q18": int(iob_next_q18),
            "plgs_triggered": bool(min(fc_q8) <= self.suspend_q8 + self.guard_band_q8),
        }


# ---------------------------------------------------------------------------
# Biophysical, Causal & Pharmacokinetic Hardening (Module M6 Scientific Fixes)
# ---------------------------------------------------------------------------


# Exact C99 integer tables for the default monotone & causal projected SDK models
CAUSAL_MONO_W11_Q12: Tuple[Tuple[int, int, int, int], ...] = tuple(
    (0, int(row[1]), int(row[2]), 0) for row in FROZEN_W11_Q12
)
CAUSAL_MONO_B11_Q8: Tuple[int, int] = (0, 0)

CAUSAL_MONO_W61_Q12: Tuple[Tuple[int, int, int, int], ...] = tuple(
    (0, int(row[1]), int(row[2]), min(0, int(row[3]))) for row in FROZEN_W61_Q12
)
CAUSAL_MONO_B61_Q8: Tuple[int, ...] = tuple(0 for _ in FROZEN_B61_Q8)

CAUSAL_MONO_W133_Q14: Tuple[Tuple[int, ...], ...] = tuple(
    (
        0,
        int(row[1]),
        int(row[2]),
        min(0, int(row[3])),
        min(0, int(row[4])),
        min(0, int(row[5])),
        max(0, int(row[6])),
        min(0, int(row[7])),
        min(0, int(row[8])),
        max(0, int(row[9])),
    )
    for row in FROZEN_W133_Q14
)
CAUSAL_MONO_B133_Q8: Tuple[int, ...] = tuple(0 for _ in FROZEN_B133_Q8)


def c99_trunc_div11(value: int) -> int:
    """Exact ISO C99 §6.5.5 toward-zero integer division `value / 11` (`tau_PK = 55 min` on 5-min grid)."""
    iv = int(value)
    if iv < 0:
        return -((-iv) // 11)
    return iv // 11


def project_symbolic_weights_monotone(
    weights_h4: np.ndarray,
    bias_h: Optional[np.ndarray] = None,
    *,
    zero_rescue_rebound: bool = True,
    neutral_glucose_mgdl: float = 120.0,
    is_quadratic_11p: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Project `(H, 4)` (or `(2, 4)` quadratic `11p`) symbolic weights to restore glucose monotonicity.

    Why this is scientifically necessary for open-loop / PLGS use
    -------------------------------------------------------------
    In observational closed-loop AID training data (e.g. Medtronic 780G), dips below `90 mg/dL`
    trigger pump suspension and rapid rescue carbohydrates, causing unconstrained regression to
    fit a large positive rebound weight `w_3 > 1 + w_0` on `max(90 - G, 0)` (so lower glucose
    `< 90 mg/dL` paradoxically predicts *higher* `+30..+60 min` glucose: `d(y_hat)/dG < 0`).

    Enforcing `0 <= 1 + w_0` and `w_3 <= 0` (when `zero_rescue_rebound=True`) or `w_3 <= 1 + w_0`
    guarantees `d(y_hat)/dG >= 0` across the entire `[40, 400] mg/dL` physiological support.
    When `zero_rescue_rebound=True` and `bias_h` is supplied, also neutralizes constant upward
    closed-loop attractor drift (`w_0 <- 0, b_h <- 0`) so unrescued low-glucose trajectories
    extrapolate via pure causal kinematics `(G - f, v)`.
    """
    w = np.asarray(weights_h4, dtype=np.float64).copy()
    if w.ndim != 2 or w.shape[1] != 4:
        raise ValueError(f"Expected (H, 4) symbolic weight matrix, got {w.shape}.")
    b_out = None if bias_h is None else np.asarray(bias_h, dtype=np.float64).copy()

    if is_quadratic_11p:
        if w.shape[0] != 2:
            raise ValueError(f"Expected (2, 4) quadratic basis weight matrix for 11p, got {w.shape}.")
        w12 = (_QUAD_BASIS_FP64.T @ w).copy()
        b12 = None if b_out is None else (_QUAD_BASIS_FP64.T @ b_out).copy()
        w12_proj, b12_proj = project_symbolic_weights_monotone(
            w12,
            b12,
            zero_rescue_rebound=zero_rescue_rebound,
            neutral_glucose_mgdl=neutral_glucose_mgdl,
            is_quadratic_11p=False,
        )
        pinv_q = np.linalg.pinv(_QUAD_BASIS_FP64)  # (12, 2)
        w2 = (pinv_q.T @ w12_proj).astype(np.float64)
        b2 = None if b12_proj is None else (pinv_q.T @ b12_proj).astype(np.float64)
        u_grid = _QUAD_BASIS_FP64[0, :]  # h / 12 in (0, 1]
        w_chk = _QUAD_BASIS_FP64.T @ w2
        min_above = float(np.min(1.0 + w_chk[:, 0]))
        if min_above < 0.0:
            w2[:, 0] *= 1.0 / (1.0 - min_above)
            w_chk = _QUAD_BASIS_FP64.T @ w2
        upper_w3 = np.zeros(12, dtype=np.float64) if zero_rescue_rebound else (1.0 + w_chk[:, 0])
        deficits = w_chk[:, 3] - upper_w3
        if np.any(deficits > 0.0):
            w2[0, 3] -= float(np.max(np.maximum(0.0, deficits) / u_grid))
        if zero_rescue_rebound:
            w2[:, 0] = 0.0
            if b2 is not None:
                b2[:] = 0.0
        return w2, b2

    if zero_rescue_rebound:
        w[:, 0] = 0.0
        w[:, 3] = np.minimum(0.0, w[:, 3])
        if b_out is not None:
            b_out[:] = 0.0
    else:
        w[:, 0] = np.maximum(-1.0, w[:, 0])
        w[:, 3] = np.minimum(1.0 + w[:, 0], w[:, 3])
        if b_out is not None and neutral_glucose_mgdl > 0.0:
            pass
    return w, b_out


def project_context_weights_causal(
    weights_h10: np.ndarray,
    *,
    enforce_monotone_low_glucose: bool = True,
) -> np.ndarray:
    """Project `(H, 10)` `Symbolic_context` weights onto causal pharmacological sign constraints.

    Enforces Pearl interventional `do`-calculus sign axioms:
    - `w[:, 4] <= 0` and `w[:, 7] <= 0` (`do(+basal)` never increases blood glucose),
    - `w[:, 5] <= 0` and `w[:, 8] <= 0` (`do(+bolus)` never increases blood glucose),
    - `w[:, 6] >= 0` and `w[:, 9] >= 0` (`do(+carbs)` never decreases blood glucose),
    - `0 <= 1 + w[:, 0]` and `w[:, 3] <= 1 + w[:, 0]` (monotone in current glucose when enabled).
    """
    w = np.asarray(weights_h10, dtype=np.float64).copy()
    if w.ndim != 2 or w.shape[1] != 10:
        raise ValueError(f"Expected (H, 10) context weight matrix, got {w.shape}.")
    if enforce_monotone_low_glucose:
        w[:, 0] = np.maximum(-1.0, w[:, 0])
        w[:, 3] = np.minimum(1.0 + w[:, 0], w[:, 3])
    # Insulin channels (fast/slow basal & bolus) must be <= 0
    for col in (4, 5, 7, 8):
        w[:, col] = np.minimum(0.0, w[:, col])
    # Carbohydrate channels (fast/slow carbs) must be >= 0
    for col in (6, 9):
        w[:, col] = np.maximum(0.0, w[:, col])
    return w


def audit_symbolic_scientific_validity(
    weights: np.ndarray,
    *,
    is_quadratic_11p: bool = False,
) -> Dict[str, Any]:
    """Audit a symbolic `(2, 4)`, `(12, 4)`, or `(12, 10)` weight matrix for causal & biophysical validity."""
    w = np.asarray(weights, dtype=np.float64)
    if is_quadratic_11p:
        # Unfold (2, 4) quadratic basis onto the 12 five-minute horizons
        w_eff = (_QUAD_BASIS_FP64.T @ w)  # (12, 4)
    else:
        w_eff = w

    slope_above_90 = 1.0 + w_eff[:, 0]
    slope_below_90 = 1.0 + w_eff[:, 0] - w_eff[:, 3]
    level_monotone = bool(np.all(slope_above_90 >= -1e-12) and np.all(slope_below_90 >= -1e-12))

    has_exo = w_eff.shape[1] == 10
    if has_exo:
        basal_causal = bool(np.all(w_eff[:, 4] <= 1e-12) and np.all(w_eff[:, 7] <= 1e-12))
        bolus_causal = bool(np.all(w_eff[:, 5] <= 1e-12) and np.all(w_eff[:, 8] <= 1e-12))
        carbs_causal = bool(np.all(w_eff[:, 6] >= -1e-12) and np.all(w_eff[:, 9] >= -1e-12))
    else:
        basal_causal = True
        bolus_causal = True
        carbs_causal = True

    plgs_safe_without_kinematic_guard = bool(level_monotone and basal_causal and bolus_causal)
    return {
        "level_monotone_on_40_400": level_monotone,
        "min_d_yhat_dG_below_90": float(np.min(slope_below_90)),
        "min_d_yhat_dG_above_90": float(np.min(slope_above_90)),
        "basal_sign_causal_nonpositive": basal_causal,
        "bolus_sign_causal_nonpositive": bolus_causal,
        "carbs_sign_causal_nonnegative": carbs_causal,
        "safe_for_counterfactual_intervention": bool(basal_causal and bolus_causal and carbs_causal),
        "safe_for_standalone_plgs_without_kinematic_guard": plgs_safe_without_kinematic_guard,
    }


def c99_physio_safe_shield_step(
    s1_q18: int,
    s2_q18: int,
    g_current_q8: int,
    velocity_q8: int,
    forecasts_12_q8: Sequence[int],
    u_proposed_q18: int,
    suspend_q8: int = 70 * C99_Q8_SCALE,
    guard_band_q8: int = C99_CTX_GUARD_BAND_Q8,
    u_max_q18: int = C99_CTX_MAX_BASAL_Q18,
    iob_max_q18: int = 10 * C99_CTX_SCALE_INS_Q18,
) -> Tuple[int, int, int]:
    """Biophysically hardened 2-compartment `Q8/Q18` predictive safety shield `(u_cmd_q18, s1_next_q18, s2_next_q18)`.

    Eliminates both scientific vulnerabilities discovered in the 1st-order model-only shield:
    1. **Active-Hypoglycemia & Unrescued-Kinematic Guard**: Suspends (`u_cmd = 0`) whenever ANY of:
       - `min_{h=1..12} fc[h] <= suspend_q8 + guard_band_q8` (quantization-guarded model PLGS),
       - `g_current_q8 <= suspend_q8 + guard_band_q8` (current active hypoglycemia cutoff), OR
       - `g_current_q8 + 4 * min(0, velocity_q8) <= suspend_q8 + guard_band_q8` (unrescued 30-min
         kinematic floor, immune to observational rescue-carb rebound bias in `11p`/`61p`/`133p`).
    2. **2-Compartment Subcutaneous Insulin PK (`tau = 55 min`, `alpha = 1/11` per 5-min step)**:
       Tracks `(s1_q18, s2_q18)` with `d1 = s1 / 11`, `d2 = s2 / 11`, `s1_rem = s1 - d1`,
       `s2_rem = s2 + d1 - d2`, `iob_rem = s1 + s2 - d2`, eliminating the `-11.3%` (`-0.565 U` on
       `5 U`) early post-bolus active-IOB underestimation of memoryless 1st-order `1/25` decay.
    """
    if len(forecasts_12_q8) != 12:
        raise ValueError(f"forecasts_12_q8 must have exact length 12, got {len(forecasts_12_q8)}.")
    y_min_q8 = int(forecasts_12_q8[0])
    for k in range(1, 12):
        fk = int(forecasts_12_q8[k])
        if fk < y_min_q8:
            y_min_q8 = fk

    g_cur = int(g_current_q8)
    vel = int(velocity_q8)
    neg_vel = vel if vel < 0 else 0
    g_kin30_q8 = g_cur + 4 * neg_vel

    y_eff_min_q8 = y_min_q8
    if g_cur < y_eff_min_q8:
        y_eff_min_q8 = g_cur
    if g_kin30_q8 < y_eff_min_q8:
        y_eff_min_q8 = g_kin30_q8

    s1 = int(s1_q18)
    s2 = int(s2_q18)
    d1 = c99_trunc_div11(s1)
    d2 = c99_trunc_div11(s2)
    s1_rem = s1 - d1
    s2_rem = s2 + d1 - d2
    iob_rem = s1_rem + s2_rem

    raw_avail = int(iob_max_q18) - iob_rem
    iob_avail = 0 if raw_avail < 0 else raw_avail

    if y_eff_min_q8 <= int(suspend_q8) + int(guard_band_q8):
        u_cmd = 0
    else:
        u_cap = int(u_max_q18) if int(u_max_q18) < iob_avail else iob_avail
        u_prop = int(u_proposed_q18)
        if u_prop <= 0:
            u_cmd = 0
        elif u_cap < u_prop:
            u_cmd = u_cap
        else:
            u_cmd = u_prop

    return u_cmd, s1_rem + u_cmd, s2_rem


class PhysioSafePredictiveShieldQ18:
    """Scientifically hardened 2-compartment `Q8/Q18` predictive safety shield (`tau_PK = 55 min`).

    Recommended over legacy 1st-order `PredictiveSafetyShieldQ18` for all closed-loop `IINTS-SDK`
    simulations because it enforces current-glucose hypo shutoff, unrescued kinematic descent
    protection against observational rescue-carb rebound bias, and 2-compartment Hovorka/Walsh-aligned
    subcutaneous IOB retention (`clinical_use = False`, `medical_device = False`).
    """

    clinical_use: bool = False
    medical_device: bool = False

    def __init__(
        self,
        *,
        suspend_threshold_mgdl: float = 70.0,
        guard_band_q8: int = C99_CTX_GUARD_BAND_Q8,
        max_step_insulin_u: float = 2.50,
        max_iob_u: float = 10.0,
        initial_s1_u: float = 0.0,
        initial_s2_u: float = 0.0,
    ) -> None:
        self.suspend_q8 = int(np.rint(float(suspend_threshold_mgdl) * C99_Q8_SCALE))
        self.guard_band_q8 = int(guard_band_q8)
        self.u_max_q18 = max(0, int(np.rint(float(max_step_insulin_u) * C99_CTX_SCALE_INS_Q18)))
        self.iob_max_q18 = max(0, int(np.rint(float(max_iob_u) * C99_CTX_SCALE_INS_Q18)))
        self.s1_q18 = 0
        self.s2_q18 = 0
        self.reset(initial_s1_u=initial_s1_u, initial_s2_u=initial_s2_u)

    def reset(self, initial_s1_u: float = 0.0, initial_s2_u: float = 0.0) -> None:
        s1 = max(0, int(np.rint(float(initial_s1_u) * C99_CTX_SCALE_INS_Q18)))
        s2 = max(0, int(np.rint(float(initial_s2_u) * C99_CTX_SCALE_INS_Q18)))
        if s1 + s2 > self.iob_max_q18 and (s1 + s2) > 0:
            scale = float(self.iob_max_q18) / float(s1 + s2)
            s1 = int(s1 * scale)
            s2 = min(self.iob_max_q18 - s1, int(s2 * scale))
        self.s1_q18 = s1
        self.s2_q18 = s2

    @property
    def iob_q18(self) -> int:
        return int(self.s1_q18 + self.s2_q18)

    def get_state(self) -> Dict[str, int]:
        return {
            "s1_q18": int(self.s1_q18),
            "s2_q18": int(self.s2_q18),
            "suspend_q8": int(self.suspend_q8),
            "guard_band_q8": int(self.guard_band_q8),
            "u_max_q18": int(self.u_max_q18),
            "iob_max_q18": int(self.iob_max_q18),
        }

    def set_state(self, state: Dict[str, int]) -> None:
        if "s1_q18" in state:
            self.s1_q18 = int(state["s1_q18"])
        if "s2_q18" in state:
            self.s2_q18 = int(state["s2_q18"])

    def step(
        self,
        current_glucose_mgdl: float,
        velocity_5m_mgdl: float,
        forecasts_12_mgdl: Sequence[float] | np.ndarray,
        proposed_insulin_u: float,
    ) -> Dict[str, float | bool | int]:
        fc_arr = np.asarray(forecasts_12_mgdl, dtype=np.float64).ravel()
        if fc_arr.size != 12:
            raise ValueError(f"Expected 12-horizon forecast (+5..+60 min), got shape {fc_arr.shape}.")
        g_cur_q8 = glucose_mgdl_to_q8(float(current_glucose_mgdl))
        vel_q8 = int(np.rint(float(np.clip(velocity_5m_mgdl, -360.0, 360.0)) * C99_Q8_SCALE))
        fc_q8 = [glucose_mgdl_to_q8(float(v)) for v in fc_arr]
        u_prop_q18 = (
            0
            if (not np.isfinite(proposed_insulin_u) or proposed_insulin_u <= 0.0)
            else int(np.rint(float(proposed_insulin_u) * C99_CTX_SCALE_INS_Q18))
        )
        u_cmd, s1_next, s2_next = c99_physio_safe_shield_step(
            self.s1_q18,
            self.s2_q18,
            g_cur_q8,
            vel_q8,
            fc_q8,
            u_prop_q18,
            suspend_q8=self.suspend_q8,
            guard_band_q8=self.guard_band_q8,
            u_max_q18=self.u_max_q18,
            iob_max_q18=self.iob_max_q18,
        )
        self.s1_q18 = s1_next
        self.s2_q18 = s2_next
        inv_q18 = 1.0 / float(C99_CTX_SCALE_INS_Q18)
        thr_q8 = self.suspend_q8 + self.guard_band_q8
        kin30_q8 = g_cur_q8 + 4 * (vel_q8 if vel_q8 < 0 else 0)
        return {
            "approved_insulin_u": float(u_cmd) * inv_q18,
            "iob_next_u": float(s1_next + s2_next) * inv_q18,
            "s1_next_u": float(s1_next) * inv_q18,
            "s2_next_u": float(s2_next) * inv_q18,
            "u_cmd_q18": int(u_cmd),
            "s1_next_q18": int(s1_next),
            "s2_next_q18": int(s2_next),
            "iob_next_q18": int(s1_next + s2_next),
            "active_hypo_triggered": bool(g_cur_q8 <= thr_q8),
            "kinematic_hypo_triggered": bool(kin30_q8 <= thr_q8),
            "model_plgs_triggered": bool(min(fc_q8) <= thr_q8),
            "plgs_triggered": bool(min(min(fc_q8), g_cur_q8, kin30_q8) <= thr_q8),
        }
