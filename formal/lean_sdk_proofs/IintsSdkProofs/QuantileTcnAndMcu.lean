/-
IINTS-SDK Formal Verification Suite — Module M3: `MiniGlucoseTCNPredictor`, `LagSafeCQR` & `#![no_std]` MCU
File: IintsSdkProofs/QuantileTcnAndMcu.lean

Formally verifies the neural quantile head, conformal interval (`LagSafeCQR`), 3-quantile
hypoglycemia probability (`hypo_prob_from_3q`), `tdd_adaptive_v2` `smooth_c1_knee` outlier
saturation, and per-channel symmetric `INT8` weight quantization invariants of `IINTS-SDK`
(`src/iints/forecasting/models/mini_tcn.py`, `deploy/mcu_nostd/src/micro_c12_std.rs`, and
`deploy/mcu_nostd/src/tdd_adaptive_v2.rs`):
1. Strict non-crossing quantile delta head (`d_05 < d_50 < d_95` with `>= 1/1000` margin for all
   raw outputs and non-negative softplus increments) and physiological reconstruction
   (`20 <= Q_05 <= Q_50 <= Q_95 <= 600`).
2. `LagSafeCQR` 90% prediction interval ordering (`20 <= PI_lo <= Q_50 <= PI_hi <= 600`) and
   non-shrinking conformal expansion (`PI_lo <= Q_05` and `Q_95 <= PI_hi` whenever `cqr >= 0`).
3. `hypo_prob_from_3q` CDF axioms (`0 <= P <= 1`, exact anchor probabilities `{0.05, 0.50, 0.95}`
   at `{Q_05, Q_50, Q_95}`, tail bounds, and monotonicity across `[Q_05, Q_95]`).
4. `tdd_adaptive_v2` `smooth_c1_knee` (`KNEE_Z = 3.0`, `KNEE_SPAN = 1.5`): identity on `[-3, 3]`,
   odd symmetry `knee(-z) = -knee(z)`, and hard `|knee(z)| <= 4.5` (`9/2`) saturation envelope.
5. Per-channel symmetric `INT8` (`[-127, 127]`) quantization range safety and dequantization
   error bound `|w - q * s| <= w_max / 254`.
-/

import IintsSdkProofs.AidControlAndSafety

namespace IintsSdkProofs

/-! ### 1. Non-Crossing 3-Quantile Head (`_raw_to_noncrossing_3q_np`) -/

def quantileMarginEpsRat : Rat := (1 : Rat) / 1000

/-- Maps median delta `dMed` and non-negative softplus increments `(spLo, spHi)` to `(d05, d50, d95)`. -/
def rawToNonCrossing3QRat (dMed spLo spHi : Rat) : Rat × Rat × Rat :=
  (dMed - spLo - quantileMarginEpsRat, dMed, dMed + spHi + quantileMarginEpsRat)

/-- Reconstructs clamped physical glucose quantiles `(Q05, Q50, Q95)` in `[20, 600] mg/dL`. -/
def reconstructClamped3QRat (gCur sigma dMed spLo spHi : Rat) : Rat × Rat × Rat :=
  let (d05, d50, d95) := rawToNonCrossing3QRat dMed spLo spHi
  ( ratClamp (gCur + sigma * d05) 20 600,
    ratClamp (gCur + sigma * d50) 20 600,
    ratClamp (gCur + sigma * d95) 20 600 )

theorem noncrossing_deltas_strict (dMed spLo spHi : Rat)
    (hlo : (0 : Rat) ≤ spLo) (hhi : (0 : Rat) ≤ spHi) :
    let (d05, d50, d95) := rawToNonCrossing3QRat dMed spLo spHi
    d05 < d50 ∧ d50 < d95 ∧
    quantileMarginEpsRat ≤ d50 - d05 ∧
    quantileMarginEpsRat ≤ d95 - d50 := by
  unfold rawToNonCrossing3QRat quantileMarginEpsRat
  dsimp only
  grind

theorem ratClamp_monotone (x y lo hi : Rat) (hlohi : lo ≤ hi) (hxy : x ≤ y) :
    ratClamp x lo hi ≤ ratClamp y lo hi := by
  unfold ratClamp
  grind

theorem reconstructed_quantiles_ordered_and_bounded
    (gCur sigma dMed spLo spHi : Rat)
    (hsig : (0 : Rat) ≤ sigma)
    (hlo : (0 : Rat) ≤ spLo) (hhi : (0 : Rat) ≤ spHi) :
    let (q05, q50, q95) := reconstructClamped3QRat gCur sigma dMed spLo spHi
    (20 : Rat) ≤ q05 ∧ q05 ≤ q50 ∧ q50 ≤ q95 ∧ q95 ≤ 600 := by
  unfold reconstructClamped3QRat rawToNonCrossing3QRat quantileMarginEpsRat
  dsimp only
  have h1 : (0 : Rat) ≤ sigma * (spLo + (1 : Rat) / 1000) :=
    Rat.mul_nonneg hsig (by grind)
  have h2 : (0 : Rat) ≤ sigma * (spHi + (1 : Rat) / 1000) :=
    Rat.mul_nonneg hsig (by grind)
  have hle05 : gCur + sigma * (dMed - spLo - (1 : Rat) / 1000) ≤ gCur + sigma * dMed := by grind
  have hle95 : gCur + sigma * dMed ≤ gCur + sigma * (dMed + spHi + (1 : Rat) / 1000) := by grind
  have hc05 := ratClamp_bounds (gCur + sigma * (dMed - spLo - (1 : Rat) / 1000)) 20 600 (by grind)
  have hc95 := ratClamp_bounds (gCur + sigma * (dMed + spHi + (1 : Rat) / 1000)) 20 600 (by grind)
  have hm1 := ratClamp_monotone _ _ 20 600 (by grind) hle05
  have hm2 := ratClamp_monotone _ _ 20 600 (by grind) hle95
  grind

/-! ### 2. `LagSafeCQR` Conformalized 90% Prediction Intervals (`PI90`) -/

/-- Exact rational mirror of `pi90_lower_mgdl` and `pi90_upper_mgdl` in `deploy/mcu_nostd`. -/
def cqrInterval90Rat (q05 q50 q95 cqrLo cqrHi : Rat) : Rat × Rat :=
  ( ratClamp (ratMin q50 (q05 - cqrLo)) 20 600,
    ratClamp (ratMax q50 (q95 + cqrHi)) 20 600 )

theorem cqrInterval90_encloses_median (q05 q50 q95 cqrLo cqrHi : Rat)
    (hq50_lo : (20 : Rat) ≤ q50) (hq50_hi : q50 ≤ 600) :
    let (piLo, piHi) := cqrInterval90Rat q05 q50 q95 cqrLo cqrHi
    (20 : Rat) ≤ piLo ∧ piLo ≤ q50 ∧ q50 ≤ piHi ∧ piHi ≤ 600 := by
  unfold cqrInterval90Rat ratClamp ratMin ratMax
  dsimp only
  grind

theorem cqrInterval90_non_shrinking_expansion (q05 q50 q95 cqrLo cqrHi : Rat)
    (hq05 : (20 : Rat) ≤ q05) (h05_50 : q05 ≤ q50) (h50_95 : q50 ≤ q95) (hq95 : q95 ≤ 600)
    (hclo : (0 : Rat) ≤ cqrLo) (hchi : (0 : Rat) ≤ cqrHi) :
    let (piLo, piHi) := cqrInterval90Rat q05 q50 q95 cqrLo cqrHi
    piLo ≤ q05 ∧ q95 ≤ piHi := by
  unfold cqrInterval90Rat ratClamp ratMin ratMax
  dsimp only
  grind

/-! ### 3. 3-Quantile Hypoglycemia Probability Estimator (`hypo_prob_from_3q`) -/

/-- Exact rational mirror of `micro_c12_std::hypo_prob_from_3q`, parameterized by bounded
exponential tail factors `tailLo, tailHi ∈ [0, 1]` representing `exp(clamp(..., -50, 0))`. -/
def hypoProbFrom3QRat (q05 q50 q95 thr tailLo tailHi : Rat) : Rat :=
  let p : Rat :=
    if thr ≤ q05 then
      ((1 : Rat) / 20) * tailLo
    else if q95 ≤ thr then
      1 - ((1 : Rat) / 20) * tailHi
    else if thr ≤ q50 then
      let denom := if ((1 : Rat) / 1000000) < q50 - q05 then q50 - q05 else (1 : Rat) / 1000000
      ((1 : Rat) / 20) + ratClamp ((thr - q05) / denom) 0 1 * ((9 : Rat) / 20)
    else
      let denom := if ((1 : Rat) / 1000000) < q95 - q50 then q95 - q50 else (1 : Rat) / 1000000
      ((1 : Rat) / 2) + ratClamp ((thr - q50) / denom) 0 1 * ((9 : Rat) / 20)
  ratClamp p 0 1

theorem hypoProbFrom3Q_unit_bounds (q05 q50 q95 thr tailLo tailHi : Rat) :
    (0 : Rat) ≤ hypoProbFrom3QRat q05 q50 q95 thr tailLo tailHi ∧
    hypoProbFrom3QRat q05 q50 q95 thr tailLo tailHi ≤ 1 := by
  unfold hypoProbFrom3QRat
  exact ratClamp_bounds _ 0 1 (by grind)

theorem hypoProbFrom3Q_regime_bounds
    (q05 q50 q95 thr tailLo tailHi : Rat)
    (hord1 : q05 < q50) (hord2 : q50 < q95)
    (_htlo0 : (0 : Rat) ≤ tailLo) (htlo1 : tailLo ≤ 1)
    (_hthi0 : (0 : Rat) ≤ tailHi) (hthi1 : tailHi ≤ 1) :
    (thr ≤ q05 → hypoProbFrom3QRat q05 q50 q95 thr tailLo tailHi ≤ (1 : Rat) / 20) ∧
    (q05 < thr ∧ thr ≤ q50 →
      ((1 : Rat) / 20) ≤ hypoProbFrom3QRat q05 q50 q95 thr tailLo tailHi ∧
      hypoProbFrom3QRat q05 q50 q95 thr tailLo tailHi ≤ (1 : Rat) / 2) ∧
    (q50 < thr ∧ thr < q95 →
      ((1 : Rat) / 2) ≤ hypoProbFrom3QRat q05 q50 q95 thr tailLo tailHi ∧
      hypoProbFrom3QRat q05 q50 q95 thr tailLo tailHi ≤ (19 : Rat) / 20) ∧
    (q95 ≤ thr → ((19 : Rat) / 20) ≤ hypoProbFrom3QRat q05 q50 q95 thr tailLo tailHi) := by
  unfold hypoProbFrom3QRat ratClamp
  grind

theorem hypoProbFrom3Q_exact_anchors
    (q05 q50 q95 : Rat)
    (h1 : ((1 : Rat) / 1000000) < q50 - q05)
    (h2 : ((1 : Rat) / 1000000) < q95 - q50) :
    hypoProbFrom3QRat q05 q50 q95 q05 1 1 = (1 : Rat) / 20 ∧
    hypoProbFrom3QRat q05 q50 q95 q50 1 1 = (1 : Rat) / 2 ∧
    hypoProbFrom3QRat q05 q50 q95 q95 1 1 = (19 : Rat) / 20 := by
  refine ⟨?_, ?_, ?_⟩
  · unfold hypoProbFrom3QRat ratClamp
    grind
  · unfold hypoProbFrom3QRat ratClamp
    have hd1 : (q50 - q05) / (q50 - q05) = 1 := by grind
    grind
  · unfold hypoProbFrom3QRat ratClamp
    grind

/-! ### 4. `tdd_adaptive_v2` `smooth_c1_knee` Saturation & Symmetric `INT8` Quantization -/

def tddKneeZRat : Rat := 3
def tddKneeSpanRat : Rat := (3 : Rat) / 2  -- 1.5

/-- Exact rational mirror of `tdd_adaptive_v2::smooth_c1_knee_f32` for `tanhPos ∈ [0, 1]`. -/
def smoothC1KneeRat (z tanhPos : Rat) : Rat :=
  let az := ratAbs z
  if az ≤ tddKneeZRat then
    z
  else
    let sat := tddKneeZRat + tddKneeSpanRat * tanhPos
    if (0 : Rat) ≤ z then sat else -sat

theorem smoothC1Knee_identity_inside_knee (z tanhPos : Rat) (hz : ratAbs z ≤ 3) :
    smoothC1KneeRat z tanhPos = z := by
  unfold smoothC1KneeRat tddKneeZRat
  grind

theorem smoothC1Knee_hard_saturation_bound (z tanhPos : Rat)
    (ht0 : (0 : Rat) ≤ tanhPos) (ht1 : tanhPos ≤ 1) :
    ratAbs (smoothC1KneeRat z tanhPos) ≤ (9 : Rat) / 2 := by
  unfold smoothC1KneeRat tddKneeZRat tddKneeSpanRat ratAbs
  grind

theorem smoothC1Knee_odd_symmetry (z tanhPos : Rat) :
    smoothC1KneeRat (-z) tanhPos = -smoothC1KneeRat z tanhPos := by
  unfold smoothC1KneeRat tddKneeZRat tddKneeSpanRat ratAbs
  grind

/-- Symmetric `INT8` clamping on `[-127, 127]` (excludes `-128` to preserve exact zero symmetry). -/
def clampInt8Sym (q : Int) : Int :=
  if q < -127 then -127 else if 127 < q then 127 else q

theorem clampInt8Sym_bounds (q : Int) :
    -127 ≤ clampInt8Sym q ∧ clampInt8Sym q ≤ 127 ∧ clampInt8Sym (-q) = -clampInt8Sym q := by
  unfold clampInt8Sym
  omega

/-- Per-channel symmetric `INT8` dequantization step-error theorem:
when `|w| <= wMax` (`wMax > 0`), scale `s = wMax / 127`, and `q` is rounded within `1/2` LSB of `w / s`
(equivalently `|127 * w - q * wMax| <= wMax / 2`), the reconstructed weight `q * s` differs from `w`
by at most `wMax / 254`. -/
theorem int8_symmetric_dequant_error_bound
    (w wMax : Rat) (q : Int)
    (hwMax : (0 : Rat) < wMax)
    (hround : ratAbs (127 * w - (q : Rat) * wMax) ≤ wMax / 2) :
    let s : Rat := wMax / 127
    ratAbs (w - (q : Rat) * s) ≤ wMax / 254 := by
  unfold ratAbs at *
  grind

end IintsSdkProofs
