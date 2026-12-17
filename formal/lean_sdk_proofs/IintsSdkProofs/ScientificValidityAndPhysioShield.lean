/-
IINTS-SDK Formal Verification Suite — Module M6: Scientific Validity, Causal Pharmacology & 2-Compartment Physiological Shield
File: IintsSdkProofs/ScientificValidityAndPhysioShield.lean

Machine-checked formalization of the scientific, biophysical, causal (`do`-calculus), and
pharmacokinetic audit of the coupled microdynamics models (`11p`, `61p`, `133p`) and fixed-point
actuation shields (`c99PredictiveSafetyShieldStep` vs `c99PhysioSafeShieldStep`):

1. Exact necessary & sufficient algebraic conditions for glucose-level monotonicity on `[40, 400] mg/dL`:
   `(0 <= 1 + w0) /\ (w3 <= 1 + w0)`.
2. Formal scientific falsification theorems proving why software bit-parity alone is insufficient:
   - `frozen_61p_30m_violates_low_glucose_monotonicity` (`G = 55 mg/dL` predicts higher `+30m` glucose than `G = 85 mg/dL`),
   - `frozen_11p_30m_violates_low_glucose_monotonicity` (`G = 55 mg/dL` predicts higher `+30m` glucose than `G = 85 mg/dL`),
   - `frozen_133p_violates_causal_basal_pharmacology` (`do(+basal)` increases predicted `+30m` & `+60m` glucose),
   - `legacy_c99_shield_active_hypo_hole_witness` (1st-order model-only shield approves `0.20 U` insulin at active `G = 68 mg/dL` hypoglycemia).
3. Formal correctness of `projectMonotoneWeights4Rat` and `projectCausalWeights10Rat`.
4. Exact C99 `Q8 / Q18` 2-compartment subcutaneous PK (`tau = 55 min = 11 * 5 min`) physiological
   safety shield `c99PhysioSafeShieldStep`, proving:
   - actuation bounds `0 <= uCmd <= uMaxQ18`,
   - 2-compartment non-negativity & total IOB ceiling invariance `s1Next + s2Next <= iobMaxQ18`,
   - inter-compartment mass conservation & zero first-step bolus loss (`s2 = 0 => iobRem = s1`),
   - strictly higher early post-bolus (`+30 min` after `5.0 U`) IOB retention than 1st-order `/25` decay,
   - unconditional shutoff (`uCmd = 0`) on active hypoglycemia (`gCurQ8 <= suspQ8 + guardQ8`),
   - unconditional shutoff (`uCmd = 0`) on rapid unrescued descent (`gCurQ8 + 4 * min(0, velQ8) <= suspQ8 + guardQ8`),
   - preserved `29-LSB` (`0.1133 mg/dL`) zero-missed-exact-model PLGS soundness over `Rat`.
-/

import IintsSdkProofs.SymbolicContextAndShield

namespace IintsSdkProofs

/-! ### 1. Necessary & Sufficient Conditions for Glucose-Level Monotonicity -/

def symRawLevelHeadRat (b w0 w3 g : Rat) : Rat :=
  g + b + w0 * g + w3 * symHingeRat g

def symAffineHingeHeadRat (b w0 w1 w2 w3 g diff vel : Rat) : Rat :=
  symClipRat (g + b + w0 * g + w1 * diff + w2 * vel + w3 * symHingeRat g)

/-- Exact necessary and sufficient condition for global glucose-level monotonicity of the symbolic
low-glucose hinge readout `g + b + w0 * g + w3 * max(90 - g, 0)`. -/
theorem symbolic_unclipped_level_monotone_iff (b w0 w3 : Rat) :
    (∀ g1 g2 : Rat, g1 ≤ g2 → symRawLevelHeadRat b w0 w3 g1 ≤ symRawLevelHeadRat b w0 w3 g2) ↔
    ((0 : Rat) ≤ 1 + w0 ∧ w3 ≤ 1 + w0) := by
  constructor
  · intro hmono
    have h_above := hmono 90 91 (by grind)
    have h_below := hmono 89 90 (by grind)
    clear hmono
    have e89 : symHingeRat 89 = 1 := by unfold symHingeRat; grind
    have e90 : symHingeRat 90 = 0 := by unfold symHingeRat; grind
    have e91 : symHingeRat 91 = 0 := by unfold symHingeRat; grind
    unfold symRawLevelHeadRat at h_above h_below
    rw [e90, e91] at h_above
    rw [e89, e90] at h_below
    grind
  · rintro ⟨hw0, hw3⟩ g1 g2 hg
    have hsub : (0 : Rat) ≤ 1 + w0 - w3 := by grind
    unfold symRawLevelHeadRat symHingeRat
    dsimp only
    by_cases h1 : (0 : Rat) < 90 - g1
    · have e1 : (if (0 : Rat) < 90 - g1 then 90 - g1 else 0) = 90 - g1 := by split <;> grind
      by_cases h2 : (0 : Rat) < 90 - g2
      · have e2 : (if (0 : Rat) < 90 - g2 then 90 - g2 else 0) = 90 - g2 := by split <;> grind
        have hp : (0 : Rat) ≤ (1 + w0 - w3) * (g2 - g1) := Rat.mul_nonneg hsub (by grind)
        have hid : (g2 + b + w0 * g2 + w3 * (90 - g2)) - (g1 + b + w0 * g1 + w3 * (90 - g1)) =
          (1 + w0 - w3) * (g2 - g1) := by grind
        rw [e1, e2]
        grind
      · have e2 : (if (0 : Rat) < 90 - g2 then 90 - g2 else 0) = 0 := by split <;> grind
        have hp1 : (0 : Rat) ≤ (1 + w0 - w3) * (90 - g1) := Rat.mul_nonneg hsub (by grind)
        have hp2 : (0 : Rat) ≤ (1 + w0) * (g2 - 90) := Rat.mul_nonneg hw0 (by grind)
        have hid : (g2 + b + w0 * g2 + w3 * 0) - (g1 + b + w0 * g1 + w3 * (90 - g1)) =
          (1 + w0 - w3) * (90 - g1) + (1 + w0) * (g2 - 90) := by grind
        rw [e1, e2]
        grind
    · have e1 : (if (0 : Rat) < 90 - g1 then 90 - g1 else 0) = 0 := by split <;> grind
      have e2 : (if (0 : Rat) < 90 - g2 then 90 - g2 else 0) = 0 := by split <;> grind
      have hp : (0 : Rat) ≤ (1 + w0) * (g2 - g1) := Rat.mul_nonneg hw0 (by grind)
      have hid : (g2 + b + w0 * g2 + w3 * 0) - (g1 + b + w0 * g1 + w3 * 0) =
        (1 + w0) * (g2 - g1) := by grind
      rw [e1, e2]
      grind

/-- Clipped symbolic readout monotonicity across `[40, 400] mg/dL` holding kinematic features `(diff, vel)` fixed. -/
theorem symbolic_clipped_level_monotone_of_conditions
    (b w0 w1 w2 w3 diff vel g1 g2 : Rat)
    (hw0 : (0 : Rat) ≤ 1 + w0)
    (hw3 : w3 ≤ 1 + w0)
    (hg : g1 ≤ g2) :
    symAffineHingeHeadRat b w0 w1 w2 w3 g1 diff vel ≤
    symAffineHingeHeadRat b w0 w1 w2 w3 g2 diff vel := by
  unfold symAffineHingeHeadRat
  apply symClipRat_monotone
  have hraw := (symbolic_unclipped_level_monotone_iff b w0 w3).mpr ⟨hw0, hw3⟩ g1 g2 hg
  unfold symRawLevelHeadRat at hraw
  grind

/-! ### 2. Formal Scientific Falsification of Unconstrained Closed-Loop Observational Weights -/

private theorem symReset3Rat_features (g : Rat) :
    symFeatures4Rat (symReset3Rat g) 0 = g ∧
    symFeatures4Rat (symReset3Rat g) 1 = 0 ∧
    symFeatures4Rat (symReset3Rat g) 2 = 0 ∧
    symFeatures4Rat (symReset3Rat g) 3 = symHingeRat g := by
  have f0 : symFeatures4Rat (symReset3Rat g) 0 = g := rfl
  have f1 : symFeatures4Rat (symReset3Rat g) 1 = g - g := rfl
  have f2 : symFeatures4Rat (symReset3Rat g) 2 = 0 := rfl
  have f3 : symFeatures4Rat (symReset3Rat g) 3 = symHingeRat g := rfl
  rw [f0, f1, f2, f3]
  grind

/-- `SCI-1a`: In frozen observational `SymbolicSparse 61p`, flat `55 mg/dL` hypoglycemia predicts strictly
HIGHER `+30 min` (`h = 5`) blood glucose than flat `85 mg/dL` euglycemia due to rescue-carb rebound bias. -/
theorem frozen_61p_30m_violates_low_glucose_monotonicity :
    symForecast61Rat (symReset3Rat 85) ⟨5, by decide⟩ <
    symForecast61Rat (symReset3Rat 55) ⟨5, by decide⟩ := by
  have f85 := symReset3Rat_features 85
  have f55 := symReset3Rat_features 55
  have h85 : symHingeRat 85 = 5 := by unfold symHingeRat; grind
  have h55 : symHingeRat 55 = 35 := by unfold symHingeRat; grind
  have b5 : symBias61Rat ⟨5, by decide⟩ = (7829361902567367 : Rat) / 281474976710656 := rfl
  have w0 : symWeight61Rat ⟨5, by decide⟩ 0 = (-108535351512165 : Rat) / 562949953421312 := rfl
  have w3 : symWeight61Rat ⟨5, by decide⟩ 3 = (7688914378696711 : Rat) / 4503599627370496 := rfl
  have l85 : (symReset3Rat 85).last = 85 := rfl
  have l55 : (symReset3Rat 55).last = 55 := rfl
  unfold symForecast61Rat symReadout61Rat symClipRat ratClamp
  rw [l85, l55, f85.1, f85.2.1, f85.2.2.1, f85.2.2.2, f55.1, f55.2.1, f55.2.2.1, f55.2.2.2, h85, h55, b5, w0, w3]
  grind

/-- `SCI-1b`: In frozen observational `Symbolic 11p`, flat `55 mg/dL` hypoglycemia likewise predicts strictly
HIGHER `+30 min` (`h = 5`) blood glucose than flat `85 mg/dL` euglycemia. -/
theorem frozen_11p_30m_violates_low_glucose_monotonicity :
    symForecast11Rat (symReset3Rat 85) ⟨5, by decide⟩ <
    symForecast11Rat (symReset3Rat 55) ⟨5, by decide⟩ := by
  have f85 := symReset3Rat_features 85
  have f55 := symReset3Rat_features 55
  have h85 : symHingeRat 85 = 5 := by unfold symHingeRat; grind
  have h55 : symHingeRat 55 = 35 := by unfold symHingeRat; grind
  have b0 : symBias11Rat 0 = (991403879586193 : Rat) / 17592186044416 := rfl
  have b1 : symBias11Rat 1 = (-7861955578204607 : Rat) / 2251799813685248 := rfl
  have w00 : symWeight11Rat 0 0 = (-1762497263386851 : Rat) / 4503599627370496 := rfl
  have w03 : symWeight11Rat 0 3 = (554656815934575 : Rat) / 140737488355328 := rfl
  have w10 : symWeight11Rat 1 0 = (1880140211652013 : Rat) / 72057594037927936 := rfl
  have w13 : symWeight11Rat 1 3 = (-3187899285690913 : Rat) / 2251799813685248 := rfl
  have l85 : (symReset3Rat 85).last = 85 := rfl
  have l55 : (symReset3Rat 55).last = 55 := rfl
  unfold symForecast11Rat symLatent11Rat symClipRat ratClamp
  dsimp only
  rw [l85, l55, f85.1, f85.2.1, f85.2.2.1, f85.2.2.2, f55.1, f55.2.1, f55.2.2.1, f55.2.2.2,
      h85, h55, b0, b1, w00, w03, w10, w13]
  grind

private theorem symResetContext9Rat_basal_features (bas : Rat) :
    let s := symResetContext9Rat 140 bas 0 0
    s.cgm.last = 140 ∧
    symFeatures10ContextRat s 0 = 140 ∧
    symFeatures10ContextRat s 1 = 0 ∧
    symFeatures10ContextRat s 2 = 0 ∧
    symFeatures10ContextRat s 3 = 0 ∧
    symFeatures10ContextRat s 4 = ((1 : Rat) / 5) * bas ∧
    symFeatures10ContextRat s 5 = 0 ∧
    symFeatures10ContextRat s 6 = 0 ∧
    symFeatures10ContextRat s 7 = ((1 : Rat) / 25) * bas ∧
    symFeatures10ContextRat s 8 = 0 ∧
    symFeatures10ContextRat s 9 = 0 := by
  dsimp only
  have hlast : (symResetContext9Rat 140 bas 0 0).cgm.last = 140 := rfl
  have c0 : symFeatures10ContextRat (symResetContext9Rat 140 bas 0 0) 0 = 140 := rfl
  have c1 : symFeatures10ContextRat (symResetContext9Rat 140 bas 0 0) 1 = (140 : Rat) - 140 := rfl
  have c2 : symFeatures10ContextRat (symResetContext9Rat 140 bas 0 0) 2 = 0 := rfl
  have c3 : symFeatures10ContextRat (symResetContext9Rat 140 bas 0 0) 3 = symHingeRat 140 := rfl
  have c4 : symFeatures10ContextRat (symResetContext9Rat 140 bas 0 0) 4 = ((1 : Rat) / 5) * bas := rfl
  have c5 : symFeatures10ContextRat (symResetContext9Rat 140 bas 0 0) 5 = ((1 : Rat) / 5) * 0 := rfl
  have c6 : symFeatures10ContextRat (symResetContext9Rat 140 bas 0 0) 6 = ((1 : Rat) / 5) * 0 := rfl
  have c7 : symFeatures10ContextRat (symResetContext9Rat 140 bas 0 0) 7 = ((1 : Rat) / 25) * bas := rfl
  have c8 : symFeatures10ContextRat (symResetContext9Rat 140 bas 0 0) 8 = ((1 : Rat) / 25) * 0 := rfl
  have c9 : symFeatures10ContextRat (symResetContext9Rat 140 bas 0 0) 9 = ((1 : Rat) / 25) * 0 := rfl
  have hh : symHingeRat 140 = 0 := by unfold symHingeRat; grind
  rw [hlast, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, hh]
  grind

/-- `SCI-2`: In frozen observational `Symbolic_context 133p`, increasing 5-minute basal insulin from
`0 U` to `1/4 U` at `140 mg/dL` (`bolus = 0`, `carbs = 0`) strictly INCREASES predicted blood glucose
at both `+30 min` (`h = 5`) and `+60 min` (`h = 11`) due to closed-loop confounding by indication. -/
theorem frozen_133p_violates_causal_basal_pharmacology :
    symForecastContextRat (symResetContext9Rat 140 0 0 0) ⟨5, by decide⟩ <
      symForecastContextRat (symResetContext9Rat 140 ((1 : Rat) / 4) 0 0) ⟨5, by decide⟩ ∧
    symForecastContextRat (symResetContext9Rat 140 0 0 0) ⟨11, by decide⟩ <
      symForecastContextRat (symResetContext9Rat 140 ((1 : Rat) / 4) 0 0) ⟨11, by decide⟩ := by
  have z := symResetContext9Rat_basal_features 0
  have q := symResetContext9Rat_basal_features ((1 : Rat) / 4)
  dsimp only at z q
  have b5 : symBiasContextRat ⟨5, by decide⟩ = (3184711753744093 : Rat) / 281474976710656 := rfl
  have w50 : symWeightContextRat ⟨5, by decide⟩ 0 = (-3833807025499919 : Rat) / 18014398509481984 := rfl
  have w54 : symWeightContextRat ⟨5, by decide⟩ 4 = (7112860876978243 : Rat) / 562949953421312 := rfl
  have w57 : symWeightContextRat ⟨5, by decide⟩ 7 = (8348549608346553 : Rat) / 70368744177664 := rfl
  have b11 : symBiasContextRat ⟨11, by decide⟩ = (2847643154381471 : Rat) / 140737488355328 := rfl
  have w110 : symWeightContextRat ⟨11, by decide⟩ 0 = (-1785382648430197 : Rat) / 4503599627370496 := rfl
  have w114 : symWeightContextRat ⟨11, by decide⟩ 4 = (7349282741695209 : Rat) / 140737488355328 := rfl
  have w117 : symWeightContextRat ⟨11, by decide⟩ 7 = (858665655703473 : Rat) / 4398046511104 := rfl
  unfold symForecastContextRat symClipRat ratClamp
  dsimp only
  rw [z.1, z.2.1, z.2.2.1, z.2.2.2.1, z.2.2.2.2.1, z.2.2.2.2.2.1, z.2.2.2.2.2.2.1,
      z.2.2.2.2.2.2.2.1, z.2.2.2.2.2.2.2.2.1, z.2.2.2.2.2.2.2.2.2.1, z.2.2.2.2.2.2.2.2.2.2]
  rw [q.1, q.2.1, q.2.2.1, q.2.2.2.1, q.2.2.2.2.1, q.2.2.2.2.2.1, q.2.2.2.2.2.2.1,
      q.2.2.2.2.2.2.2.1, q.2.2.2.2.2.2.2.2.1, q.2.2.2.2.2.2.2.2.2.1, q.2.2.2.2.2.2.2.2.2.2]
  rw [b5, w50, w54, w57, b11, w110, w114, w117]
  grind

/-- `SCI-3`: During active clinical hypoglycemia `G = 68 mg/dL` (`17408 < 17920 = 70 * 256` in `Q8`),
the legacy model-only `c99PredictiveSafetyShieldStep` fed `c99Forecast61Q8 (c99RefinedReset 17408)`
fails to suspend and approves `52428` Q18 (`~0.20 U`) of positive insulin! -/
theorem legacy_c99_shield_active_hypo_hole_witness :
    (17408 : Int) < 70 * 256 ∧
    (c99PredictiveSafetyShieldStep
      0
      (c99Forecast61Q8 (c99RefinedReset 17408))
      52428
      (70 * 256)
      ctxGuardBandQ8
      ctxMaxBasalQ18
      (10 * ctxScaleInsQ18)).1 = 52428 := by
  decide

/-! ### 3. Formal Correctness of Biophysical Monotone & Causal Pharmacology Weight Projections -/

def projectMonotoneWeights4Rat (zeroRescue : Bool) (w0 w1 w2 w3 b : Rat) :
    Rat × Rat × Rat × Rat × Rat :=
  if zeroRescue then
    (0, w1, w2, ratMin 0 w3, 0)
  else
    let w0p := ratMax (-1) w0
    (w0p, w1, w2, ratMin (1 + w0p) w3, b)

/-- `projectMonotoneWeights4Rat` restores universal glucose-level monotonicity in both frozen open-loop
(`zeroRescue = true`) and personal-refit (`zeroRescue = false`) modes. -/
theorem projectMonotoneWeights4Rat_restores_level_monotonicity
    (zeroRescue : Bool) (w0 w1 w2 w3 b diff vel g1 g2 : Rat) (hg : g1 ≤ g2) :
    let (w0p, w1p, w2p, w3p, bp) := projectMonotoneWeights4Rat zeroRescue w0 w1 w2 w3 b
    ((0 : Rat) ≤ 1 + w0p ∧ w3p ≤ 1 + w0p) ∧
    symAffineHingeHeadRat bp w0p w1p w2p w3p g1 diff vel ≤
      symAffineHingeHeadRat bp w0p w1p w2p w3p g2 diff vel := by
  cases zeroRescue with
  | true =>
    dsimp [projectMonotoneWeights4Rat]
    have hcond : (0 : Rat) ≤ 1 + (0 : Rat) ∧ ratMin 0 w3 ≤ 1 + (0 : Rat) := by
      unfold ratMin
      grind
    exact ⟨hcond, symbolic_clipped_level_monotone_of_conditions 0 0 w1 w2 (ratMin 0 w3) diff vel g1 g2 hcond.1 hcond.2 hg⟩
  | false =>
    dsimp [projectMonotoneWeights4Rat]
    have hcond : (0 : Rat) ≤ 1 + ratMax (-1) w0 ∧ ratMin (1 + ratMax (-1) w0) w3 ≤ 1 + ratMax (-1) w0 := by
      unfold ratMax ratMin
      grind
    exact ⟨hcond, symbolic_clipped_level_monotone_of_conditions b (ratMax (-1) w0) w1 w2 (ratMin (1 + ratMax (-1) w0) w3) diff vel g1 g2 hcond.1 hcond.2 hg⟩

def projectCausalWeights10Rat (w : Fin 10 → Rat) : Fin 10 → Rat
  | ⟨0, _⟩ => ratMax (-1) (w ⟨0, by decide⟩)
  | ⟨1, _⟩ => w ⟨1, by decide⟩
  | ⟨2, _⟩ => w ⟨2, by decide⟩
  | ⟨3, _⟩ => ratMin (1 + ratMax (-1) (w ⟨0, by decide⟩)) (w ⟨3, by decide⟩)
  | ⟨4, _⟩ => ratMin 0 (w ⟨4, by decide⟩)
  | ⟨5, _⟩ => ratMin 0 (w ⟨5, by decide⟩)
  | ⟨6, _⟩ => ratMax 0 (w ⟨6, by decide⟩)
  | ⟨7, _⟩ => ratMin 0 (w ⟨7, by decide⟩)
  | ⟨8, _⟩ => ratMin 0 (w ⟨8, by decide⟩)
  | ⟨9, _⟩ => ratMax 0 (w ⟨9, by decide⟩)

def evalContextHead10Rat (b : Rat) (w : Fin 10 → Rat) (s : SymContextState9Rat) : Rat :=
  let f0 := s.cgm.last
  let f1 := s.cgm.last - s.cgm.filter
  let f2 := s.cgm.velocity
  let f3 := symHingeRat s.cgm.last
  symClipRat (s.cgm.last + b +
    f0 * w ⟨0, by decide⟩ + f1 * w ⟨1, by decide⟩ + f2 * w ⟨2, by decide⟩ + f3 * w ⟨3, by decide⟩ +
    s.fastBasal * w ⟨4, by decide⟩ + s.fastBolus * w ⟨5, by decide⟩ + s.fastCarbs * w ⟨6, by decide⟩ +
    s.slowBasal * w ⟨7, by decide⟩ + s.slowBolus * w ⟨8, by decide⟩ + s.slowCarbs * w ⟨9, by decide⟩)

private theorem rat_mul_nonpos_of_nonneg_nonpos (u v : Rat) (hu : (0 : Rat) ≤ u) (hv : v ≤ 0) :
    u * v ≤ 0 := by
  have hm : (0 : Rat) ≤ u * (-v) := Rat.mul_nonneg hu (by grind)
  grind

private theorem rat_mul_nonpos_of_nonpos_nonneg (u v : Rat) (hu : u ≤ 0) (hv : (0 : Rat) ≤ v) :
    u * v ≤ 0 := by
  have hm : (0 : Rat) ≤ (-u) * v := Rat.mul_nonneg (by grind) hv
  grind

/-- Pearl `do`-calculus pharmacological monotonicity: under `projectCausalWeights10Rat`, holding CGM
state fixed, increasing fast/slow basal or bolus insulin NEVER increases predicted blood glucose, and
increasing fast/slow carbohydrates NEVER decreases predicted blood glucose. -/
theorem projectCausalWeights10Rat_enforces_do_calculus_signs
    (b : Rat) (w : Fin 10 → Rat) (cgm : SymState3Rat)
    (fb1 fb2 fbl1 fbl2 fc1 fc2 sb1 sb2 sbl1 sbl2 sc1 sc2 : Rat)
    (h_bas : fb1 ≤ fb2 ∧ sb1 ≤ sb2)
    (h_bol : fbl1 ≤ fbl2 ∧ sbl1 ≤ sbl2)
    (h_crb : fc2 ≤ fc1 ∧ sc2 ≤ sc1) :
    let wp := projectCausalWeights10Rat w
    let s1 : SymContextState9Rat :=
      { cgm := cgm, fastBasal := fb1, fastBolus := fbl1, fastCarbs := fc1,
        slowBasal := sb1, slowBolus := sbl1, slowCarbs := sc1 }
    let s2 : SymContextState9Rat :=
      { cgm := cgm, fastBasal := fb2, fastBolus := fbl2, fastCarbs := fc2,
        slowBasal := sb2, slowBolus := sbl2, slowCarbs := sc2 }
    evalContextHead10Rat b wp s2 ≤ evalContextHead10Rat b wp s1 := by
  dsimp only
  unfold evalContextHead10Rat
  apply symClipRat_monotone
  have hw4 : projectCausalWeights10Rat w ⟨4, by decide⟩ ≤ 0 := by
    dsimp [projectCausalWeights10Rat]; unfold ratMin; grind
  have hw5 : projectCausalWeights10Rat w ⟨5, by decide⟩ ≤ 0 := by
    dsimp [projectCausalWeights10Rat]; unfold ratMin; grind
  have hw6 : (0 : Rat) ≤ projectCausalWeights10Rat w ⟨6, by decide⟩ := by
    dsimp [projectCausalWeights10Rat]; unfold ratMax; grind
  have hw7 : projectCausalWeights10Rat w ⟨7, by decide⟩ ≤ 0 := by
    dsimp [projectCausalWeights10Rat]; unfold ratMin; grind
  have hw8 : projectCausalWeights10Rat w ⟨8, by decide⟩ ≤ 0 := by
    dsimp [projectCausalWeights10Rat]; unfold ratMin; grind
  have hw9 : (0 : Rat) ≤ projectCausalWeights10Rat w ⟨9, by decide⟩ := by
    dsimp [projectCausalWeights10Rat]; unfold ratMax; grind
  have h4 := rat_mul_nonpos_of_nonneg_nonpos (fb2 - fb1) (projectCausalWeights10Rat w ⟨4, by decide⟩) (by grind) hw4
  have h5 := rat_mul_nonpos_of_nonneg_nonpos (fbl2 - fbl1) (projectCausalWeights10Rat w ⟨5, by decide⟩) (by grind) hw5
  have h6 := rat_mul_nonpos_of_nonpos_nonneg (fc2 - fc1) (projectCausalWeights10Rat w ⟨6, by decide⟩) (by grind) hw6
  have h7 := rat_mul_nonpos_of_nonneg_nonpos (sb2 - sb1) (projectCausalWeights10Rat w ⟨7, by decide⟩) (by grind) hw7
  have h8 := rat_mul_nonpos_of_nonneg_nonpos (sbl2 - sbl1) (projectCausalWeights10Rat w ⟨8, by decide⟩) (by grind) hw8
  have h9 := rat_mul_nonpos_of_nonpos_nonneg (sc2 - sc1) (projectCausalWeights10Rat w ⟨9, by decide⟩) (by grind) hw9
  grind

/-! ### 4. Biophysical 2-Compartment `Q8 / Q18` Physiological Safety Shield (`c99PhysioSafeShieldStep`) -/

/-- Exact ISO C99 §6.5.5 toward-zero integer division `value / 11` (`tau_PK = 55 min` on 5-min grid). -/
def c99TruncDiv11 (v : Int) : Int :=
  if v < 0 then -((-v) / 11) else v / 11

/-- Bit-exact 2-compartment `Q8 / Q18` physiological safety shield returning `(uCmdQ18, s1NextQ18, s2NextQ18)`. -/
def c99PhysioSafeShieldStep
    (s1Q18 s2Q18 gCurQ8 velQ8 : Int)
    (fc : Fin 12 → Int)
    (uPropQ18 suspQ8 guardQ8 uMaxQ18 iobMaxQ18 : Int) : Int × Int × Int :=
  let yMinModel := c99MinForecast12Q8 fc
  let negVel := if velQ8 < 0 then velQ8 else 0
  let gKin30 := gCurQ8 + 4 * negVel
  let yEffMin := c99Min2 (c99Min2 yMinModel gCurQ8) gKin30
  let d1 := c99TruncDiv11 s1Q18
  let d2 := c99TruncDiv11 s2Q18
  let s1Rem := s1Q18 - d1
  let s2Rem := s2Q18 + d1 - d2
  let iobRem := s1Rem + s2Rem
  let rawAvail := iobMaxQ18 - iobRem
  let iobAvail := if rawAvail < 0 then 0 else rawAvail
  let uCmd :=
    if yEffMin ≤ suspQ8 + guardQ8 then
      0
    else
      let uCap := if uMaxQ18 < iobAvail then uMaxQ18 else iobAvail
      if uPropQ18 ≤ 0 then 0
      else if uCap < uPropQ18 then uCap else uPropQ18
  (uCmd, s1Rem + uCmd, s2Rem)

theorem physioShield_actuation_bounds
    (s1Q18 s2Q18 gCurQ8 velQ8 : Int) (fc : Fin 12 → Int)
    (uPropQ18 suspQ8 guardQ8 uMaxQ18 iobMaxQ18 : Int)
    (huMax : 0 ≤ uMaxQ18) :
    let res := c99PhysioSafeShieldStep s1Q18 s2Q18 gCurQ8 velQ8 fc uPropQ18 suspQ8 guardQ8 uMaxQ18 iobMaxQ18
    0 ≤ res.1 ∧ res.1 ≤ uMaxQ18 := by
  unfold c99PhysioSafeShieldStep
  dsimp only
  omega

/-- Inductive 2-compartment non-negativity and active subcutaneous IOB ceiling invariance:
`0 <= s1Next`, `0 <= s2Next`, and `s1Next + s2Next <= iobMaxQ18`. -/
theorem physioShield_2comp_nonneg_and_iob_invariant
    (s1Q18 s2Q18 gCurQ8 velQ8 : Int) (fc : Fin 12 → Int)
    (uPropQ18 suspQ8 guardQ8 uMaxQ18 iobMaxQ18 : Int)
    (hs1 : 0 ≤ s1Q18) (hs2 : 0 ≤ s2Q18)
    (hiob : s1Q18 + s2Q18 ≤ iobMaxQ18)
    (_huMax : 0 ≤ uMaxQ18) :
    let res := c99PhysioSafeShieldStep s1Q18 s2Q18 gCurQ8 velQ8 fc uPropQ18 suspQ8 guardQ8 uMaxQ18 iobMaxQ18
    0 ≤ res.2.1 ∧ 0 ≤ res.2.2 ∧ res.2.1 + res.2.2 ≤ iobMaxQ18 := by
  unfold c99PhysioSafeShieldStep c99TruncDiv11
  dsimp only
  omega

/-- Inter-compartment mass conservation: transfer `d1 = s1 / 11` from subcutaneous depot 1 to depot 2
cancels identically in total active IOB, so clearance occurs solely through depot 2 (`d2 = s2 / 11`). -/
theorem physioShield_intercompartment_mass_conservation
    (s1Q18 s2Q18 gCurQ8 velQ8 : Int) (fc : Fin 12 → Int)
    (uPropQ18 suspQ8 guardQ8 uMaxQ18 iobMaxQ18 : Int) :
    let res := c99PhysioSafeShieldStep s1Q18 s2Q18 gCurQ8 velQ8 fc uPropQ18 suspQ8 guardQ8 uMaxQ18 iobMaxQ18
    res.2.1 + res.2.2 = (s1Q18 + s2Q18 - c99TruncDiv11 s2Q18) + res.1 := by
  unfold c99PhysioSafeShieldStep
  dsimp only
  omega

/-- `SCI-4a` Fix: Zero immediate first-step bolus loss. When subcutaneous depot 2 is empty (`s2Q18 = 0`),
`100%` of depot 1 (`s1Q18`) remains counted in active IOB on the following step (`s1Next + s2Next = s1Q18 + uCmd`). -/
theorem physioShield_zero_first_step_bolus_loss
    (s1Q18 gCurQ8 velQ8 : Int) (fc : Fin 12 → Int)
    (uPropQ18 suspQ8 guardQ8 uMaxQ18 iobMaxQ18 : Int) :
    let res := c99PhysioSafeShieldStep s1Q18 0 gCurQ8 velQ8 fc uPropQ18 suspQ8 guardQ8 uMaxQ18 iobMaxQ18
    res.2.1 + res.2.2 = s1Q18 + res.1 := by
  have hm := physioShield_intercompartment_mass_conservation s1Q18 0 gCurQ8 velQ8 fc uPropQ18 suspQ8 guardQ8 uMaxQ18 iobMaxQ18
  dsimp only at hm ⊢
  unfold c99TruncDiv11 at hm
  omega

def iter2CompZeroInput : Nat → Int × Int → Int × Int
  | 0, st => st
  | k + 1, (s1, s2) =>
    let d1 := c99TruncDiv11 s1
    let d2 := c99TruncDiv11 s2
    iter2CompZeroInput k (s1 - d1, s2 + d1 - d2)

def iter1stOrderZeroInput : Nat → Int → Int
  | 0, iob => iob
  | k + 1, iob => iter1stOrderZeroInput k (iob - c99TruncDiv25 iob)

/-- `SCI-4b` Fix: At `+30 min` (`6` steps) after a `5.0 U` bolus (`5 * 262144 = 1310720` Q18), the
2-compartment `/11` PK state retains `1183789` Q18 (`4.5158 U`, matching Walsh `4.543 U` / Hovorka `4.479 U`),
eliminating the `0.602 U` early underestimation of 1st-order `/25` (`1025979` Q18 = `3.9138 U`). -/
theorem physioShield_retains_more_early_post_bolus_iob_than_1st_order :
    let bolus5uQ18 : Int := 5 * ctxScaleInsQ18
    let st30m := iter2CompZeroInput 6 (bolus5uQ18, 0)
    let iob2Comp30m := st30m.1 + st30m.2
    let iob1stOrder30m := iter1stOrderZeroInput 6 bolus5uQ18
    iob2Comp30m = 1183789 ∧
    iob1stOrder30m = 1025979 ∧
    iob1stOrder30m + (ctxScaleInsQ18 / 2) < iob2Comp30m := by
  decide

/-- `SCI-3a` Fix: Unconditional active-hypoglycemia shutoff (`uCmd = 0` whenever `gCurQ8 <= suspQ8 + guardQ8`),
completely closing `legacy_c99_shield_active_hypo_hole_witness` even if all 12 model horizons hallucinate `400 mg/dL`. -/
theorem physioShield_closes_active_hypo_hole
    (s1Q18 s2Q18 gCurQ8 velQ8 : Int) (fc : Fin 12 → Int)
    (uPropQ18 suspQ8 guardQ8 uMaxQ18 iobMaxQ18 : Int)
    (h_active_hypo : gCurQ8 ≤ suspQ8 + guardQ8) :
    (c99PhysioSafeShieldStep s1Q18 s2Q18 gCurQ8 velQ8 fc uPropQ18 suspQ8 guardQ8 uMaxQ18 iobMaxQ18).1 = 0 := by
  unfold c99PhysioSafeShieldStep c99Min2
  dsimp only
  omega

/-- `SCI-3b` Fix: Unconditional unrescued falling-glucose shutoff (`uCmd = 0` whenever
`gCurQ8 + 4 * min(0, velQ8) <= suspQ8 + guardQ8`), immune to observational rescue-carb rebound bias in `fc`. -/
theorem physioShield_closes_unrescued_falling_hole
    (s1Q18 s2Q18 gCurQ8 velQ8 : Int) (fc : Fin 12 → Int)
    (uPropQ18 suspQ8 guardQ8 uMaxQ18 iobMaxQ18 : Int)
    (h_falling : gCurQ8 + 4 * (if velQ8 < 0 then velQ8 else 0) ≤ suspQ8 + guardQ8) :
    (c99PhysioSafeShieldStep s1Q18 s2Q18 gCurQ8 velQ8 fc uPropQ18 suspQ8 guardQ8 uMaxQ18 iobMaxQ18).1 = 0 := by
  unfold c99PhysioSafeShieldStep c99Min2
  dsimp only
  omega

private theorem nat_to_rat_nonneg_m6 : ∀ n : Nat, (0 : Rat) ≤ ((n : Int) : Rat)
  | 0 => by grind
  | k + 1 => by
    have ih := nat_to_rat_nonneg_m6 k
    have hstep : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
    rw [hstep]
    grind

private theorem int_le_to_rat_le_m6 (a b : Int) (h : a ≤ b) : (a : Rat) ≤ (b : Rat) := by
  have hba : b = a + (((b - a).toNat : Nat) : Int) := by omega
  have hn : (0 : Rat) ≤ (((b - a).toNat : Nat) : Int) := nat_to_rat_nonneg_m6 (b - a).toNat
  rw [hba]
  grind

private theorem rat_le_to_int_le_m6 (a b : Int) (h : (a : Rat) ≤ (b : Rat)) : a ≤ b := by
  by_cases hle : a ≤ b
  · exact hle
  · have hgt : b + 1 ≤ a := by omega
    have hr := int_le_to_rat_le_m6 (b + 1) a hgt
    grind

/-- `c99PhysioSafeShieldStep` simultaneously preserves full `29-LSB` quantization-guarded exact-model
PLGS soundness (`0` missed exact-model hypo suspends over `Rat`). -/
theorem physioShield_preserves_29lsb_exact_model_plgs_soundness
    (s1Q18 s2Q18 gCurQ8 velQ8 : Int) (fc : Fin 12 → Int) (yExact : Fin 12 → Rat)
    (uPropQ18 suspQ8 guardQ8 uMaxQ18 iobMaxQ18 : Int) (deltaQ : Rat)
    (herr : ∀ h : Fin 12, ratAbs ((fc h : Rat) / 256 - yExact h) ≤ deltaQ)
    (hguard : deltaQ ≤ (guardQ8 : Rat) / 256)
    (hexact_hypo : ∃ h : Fin 12, yExact h ≤ (suspQ8 : Rat) / 256) :
    (c99PhysioSafeShieldStep s1Q18 s2Q18 gCurQ8 velQ8 fc uPropQ18 suspQ8 guardQ8 uMaxQ18 iobMaxQ18).1 = 0 := by
  rcases hexact_hypo with ⟨h, hh⟩
  have he := herr h
  unfold ratAbs at he
  have hrat_le : (fc h : Rat) ≤ ((suspQ8 + guardQ8 : Int) : Rat) := by grind
  have hfc_le : fc h ≤ suspQ8 + guardQ8 := rat_le_to_int_le_m6 (fc h) (suspQ8 + guardQ8) hrat_le
  have hmin : c99MinForecast12Q8 fc ≤ suspQ8 + guardQ8 :=
    Int.le_trans ((c99MinForecast12Q8_spec fc).1 h) hfc_le
  unfold c99PhysioSafeShieldStep c99Min2
  dsimp only
  omega

/-! ### 5. Default SDK Equilibrium Fixed Points & Bit-Exact C99 `Q8 / Q18 / Q14` `do`-Calculus Monotonicity -/

/-- Exact equilibrium consistency of the default SDK monotone projection (`zeroRescue = true`):
whenever `0 <= w3` (all observational rescue-carb hinge weights), every constant physiological
blood glucose `g in [40, 400] mg/dL` is an exact fixed point `y_hat(g, 0, 0) = g` with zero drift. -/
theorem monotoneZeroRescue_exact_equilibrium_fixed_point
    (w0 w1 w2 w3 b g : Rat)
    (hg : (40 : Rat) ≤ g ∧ g ≤ 400)
    (hw3 : (0 : Rat) ≤ w3) :
    let (w0p, w1p, w2p, w3p, bp) := projectMonotoneWeights4Rat true w0 w1 w2 w3 b
    symAffineHingeHeadRat bp w0p w1p w2p w3p g 0 0 = g := by
  have ew3 : ratMin 0 w3 = 0 := by unfold ratMin; grind
  dsimp [projectMonotoneWeights4Rat]
  unfold symAffineHingeHeadRat
  rw [ew3]
  have hsum : g + 0 + 0 * g + w1 * 0 + w2 * 0 + 0 * symHingeRat g = g := by grind
  rw [hsum]
  unfold symClipRat ratClamp
  grind

/-- Exact C99 `Q14` weight table `IINTS_CAUSAL_MONO_W133_Q14` for default causal & monotone `133p`. -/
def c99CausalMonoCtxWeightQ14 (h : Fin 12) (j : Fin 10) : Int :=
  let w := c99CtxWeightQ14 h j
  match j.val with
  | 0 => 0
  | 1 => w
  | 2 => w
  | 3 => if 0 < w then 0 else w
  | 4 => if 0 < w then 0 else w
  | 5 => if 0 < w then 0 else w
  | 6 => if w < 0 then 0 else w
  | 7 => if 0 < w then 0 else w
  | 8 => if 0 < w then 0 else w
  | _ => if w < 0 then 0 else w

def c99CausalMonoContextAccQ32 (s : SymContextState9FP) (h : Fin 12) : Int :=
  (c99Features4Q8 s.cgm 0 * c99CausalMonoCtxWeightQ14 h 0) * 1024 +
  (c99Features4Q8 s.cgm 1 * c99CausalMonoCtxWeightQ14 h 1) * 1024 +
  (c99Features4Q8 s.cgm 2 * c99CausalMonoCtxWeightQ14 h 2) * 1024 +
  (c99Features4Q8 s.cgm 3 * c99CausalMonoCtxWeightQ14 h 3) * 1024 +
  (s.fastBasalQ18 * c99CausalMonoCtxWeightQ14 h 4) +
  (s.fastBolusQ18 * c99CausalMonoCtxWeightQ14 h 5) +
  (s.fastCarbsQ14 * c99CausalMonoCtxWeightQ14 h 6) * 16 +
  (s.slowBasalQ18 * c99CausalMonoCtxWeightQ14 h 7) +
  (s.slowBolusQ18 * c99CausalMonoCtxWeightQ14 h 8) +
  (s.slowCarbsQ14 * c99CausalMonoCtxWeightQ14 h 9) * 16

def c99CausalMonoContextForecastHeadQ8 (s : SymContextState9FP) (h : Fin 12) : Int :=
  c99ClipQ8 (s.cgm.last + c99RoundedShift (c99CausalMonoContextAccQ32 s h) 24)

private theorem c99CausalMonoCtxWeightQ14_bounds :
    ∀ (h : Fin 12) (j : Fin 10),
      -3200000 ≤ c99CausalMonoCtxWeightQ14 h j ∧ c99CausalMonoCtxWeightQ14 h j ≤ 3200000 := by
  decide

private theorem c99CausalMonoCtxWeightQ14_signs :
    ∀ h : Fin 12,
      c99CausalMonoCtxWeightQ14 h 0 = 0 ∧
      c99CausalMonoCtxWeightQ14 h 3 = 0 ∧
      c99CausalMonoCtxWeightQ14 h 4 ≤ 0 ∧
      c99CausalMonoCtxWeightQ14 h 5 ≤ 0 ∧
      0 ≤ c99CausalMonoCtxWeightQ14 h 6 ∧
      c99CausalMonoCtxWeightQ14 h 7 ≤ 0 ∧
      c99CausalMonoCtxWeightQ14 h 8 ≤ 0 ∧
      0 ≤ c99CausalMonoCtxWeightQ14 h 9 := by
  decide

/-- Exact `0-LSB` flat-glucose zero-input equilibrium of default C99 `Symbolic_context 133p` across
all `12` horizons and across the entire `[40, 400] mg/dL` (`[10240, 102400]` Q8) support. -/
theorem c99CausalMonoContext_zero_input_equilibrium_q8
    (gQ8 : Int) (h : Fin 12)
    (hg : symLowQ8 ≤ gQ8 ∧ gQ8 ≤ symHighQ8) :
    c99CausalMonoContextForecastHeadQ8 (c99ContextResetFP gQ8 0 0 0) h = gQ8 := by
  have hs := c99CausalMonoCtxWeightQ14_signs h
  have hclip_g : c99ClipQ8 gQ8 = gQ8 := by
    unfold c99ClipQ8 symLowQ8 symHighQ8 at *
    omega
  have hl : (c99ContextResetFP gQ8 0 0 0).cgm.last = gQ8 := rfl
  have hf1_raw : c99Features4Q8 (c99ContextResetFP gQ8 0 0 0).cgm 1 = gQ8 - gQ8 := rfl
  have hf1 : c99Features4Q8 (c99ContextResetFP gQ8 0 0 0).cgm 1 = 0 := by rw [hf1_raw]; omega
  have hf2 : c99Features4Q8 (c99ContextResetFP gQ8 0 0 0).cgm 2 = 0 := rfl
  have hfb : (c99ContextResetFP gQ8 0 0 0).fastBasalQ18 = 0 := rfl
  have hfbl : (c99ContextResetFP gQ8 0 0 0).fastBolusQ18 = 0 := rfl
  have hfc : (c99ContextResetFP gQ8 0 0 0).fastCarbsQ14 = 0 := rfl
  have hsb : (c99ContextResetFP gQ8 0 0 0).slowBasalQ18 = 0 := rfl
  have hsbl : (c99ContextResetFP gQ8 0 0 0).slowBolusQ18 = 0 := rfl
  have hsc : (c99ContextResetFP gQ8 0 0 0).slowCarbsQ14 = 0 := rfl
  have hacc : c99CausalMonoContextAccQ32 (c99ContextResetFP gQ8 0 0 0) h = 0 := by
    unfold c99CausalMonoContextAccQ32
    rw [hs.1, hs.2.1, hf1, hf2, hfb, hfbl, hfc, hsb, hsbl, hsc]
    omega
  unfold c99CausalMonoContextForecastHeadQ8
  rw [hl, hacc]
  have hr0 : c99RoundedShift 0 24 = 0 := by decide
  rw [hr0]
  have hg0 : gQ8 + 0 = gQ8 := by omega
  rw [hg0, hclip_g]

private theorem int_mul_sym_box_m6 (x y bx by_ : Int)
    (hx : -bx ≤ x ∧ x ≤ bx) (hy : -by_ ≤ y ∧ y ≤ by_) :
    -(bx * by_) ≤ x * y ∧ x * y ≤ bx * by_ := by
  by_cases hxp : 0 ≤ x
  · by_cases hyp : 0 ≤ y
    · have h1 : 0 ≤ x * y := Int.mul_nonneg hxp hyp
      have h2 : 0 ≤ (bx - x) * y := Int.mul_nonneg (by omega) hyp
      have h3 : 0 ≤ bx * (by_ - y) := Int.mul_nonneg (by omega) (by omega)
      have e2 : (bx - x) * y = bx * y - x * y := Int.sub_mul bx x y
      have e3 : bx * (by_ - y) = bx * by_ - bx * y := Int.mul_sub bx by_ y
      have hprod : 0 ≤ bx * by_ := Int.mul_nonneg (by omega) (by omega)
      omega
    · have h1 : 0 ≤ x * (-y) := Int.mul_nonneg hxp (by omega)
      have h2 : 0 ≤ (bx - x) * (-y) := Int.mul_nonneg (by omega) (by omega)
      have h3 : 0 ≤ bx * (by_ + y) := Int.mul_nonneg (by omega) (by omega)
      have e1 : x * (-y) = -(x * y) := Int.mul_neg x y
      have e2 : (bx - x) * (-y) = bx * (-y) - x * (-y) := Int.sub_mul bx x (-y)
      have e2b : bx * (-y) = -(bx * y) := Int.mul_neg bx y
      have e3 : bx * (by_ + y) = bx * by_ + bx * y := Int.mul_add bx by_ y
      have hprod : 0 ≤ bx * by_ := Int.mul_nonneg (by omega) (by omega)
      omega
  · by_cases hyp : 0 ≤ y
    · have h1 : 0 ≤ (-x) * y := Int.mul_nonneg (by omega) hyp
      have h2 : 0 ≤ (bx + x) * y := Int.mul_nonneg (by omega) hyp
      have h3 : 0 ≤ bx * (by_ - y) := Int.mul_nonneg (by omega) (by omega)
      have e1 : (-x) * y = -(x * y) := Int.neg_mul x y
      have e2 : (bx + x) * y = bx * y + x * y := Int.add_mul bx x y
      have e3 : bx * (by_ - y) = bx * by_ - bx * y := Int.mul_sub bx by_ y
      have hprod : 0 ≤ bx * by_ := Int.mul_nonneg (by omega) (by omega)
      omega
    · have h1 : 0 ≤ (-x) * (-y) := Int.mul_nonneg (by omega) (by omega)
      have h2 : 0 ≤ (bx + x) * (-y) := Int.mul_nonneg (by omega) (by omega)
      have h3 : 0 ≤ bx * (by_ + y) := Int.mul_nonneg (by omega) (by omega)
      have e1 : (-x) * (-y) = x * y := by
        rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
      have e2 : (bx + x) * (-y) = bx * (-y) + x * (-y) := Int.add_mul bx x (-y)
      have e2a : bx * (-y) = -(bx * y) := Int.mul_neg bx y
      have e2b : x * (-y) = -(x * y) := Int.mul_neg x y
      have e3 : bx * (by_ + y) = bx * by_ + bx * y := Int.mul_add bx by_ y
      have hprod : 0 ≤ bx * by_ := Int.mul_nonneg (by omega) (by omega)
      omega

/-- Signed `int64_t` and `int32_t` overflow freedom of default C99 `IINTS_CAUSAL_MONO_W133_Q14` MAC. -/
theorem c99CausalMonoContextMacQ32_overflow_free
    (s : SymContextState9FP) (h : Fin 12)
    (hcgm_l : symLowQ8 ≤ s.cgm.last ∧ s.cgm.last ≤ symHighQ8)
    (hcgm_f : symLowQ8 ≤ s.cgm.filter ∧ s.cgm.filter ≤ symHighQ8)
    (hcgm_v : -92160 ≤ s.cgm.velocity ∧ s.cgm.velocity ≤ 92160)
    (htel : IsValidContextTelemetry6FP s) :
    let acc := c99CausalMonoContextAccQ32 s h
    let deltaQ8 := c99RoundedShift acc 24
    int64Min ≤ acc ∧ acc ≤ int64Max ∧
    int32Min ≤ deltaQ8 ∧ deltaQ8 ≤ int32Max := by
  rcases htel with ⟨hfb, hfbl, hfc, hsb, hsbl, hsc⟩
  unfold symLowQ8 symHighQ8 ctxMaxBasalQ18 ctxMaxCarbsQ14 ctxMaxBolusQ18 at *
  have hf0 : -102400 ≤ c99Features4Q8 s.cgm 0 ∧ c99Features4Q8 s.cgm 0 ≤ 102400 := by
    show -102400 ≤ s.cgm.last ∧ s.cgm.last ≤ 102400; omega
  have hf1 : -92160 ≤ c99Features4Q8 s.cgm 1 ∧ c99Features4Q8 s.cgm 1 ≤ 92160 := by
    show -92160 ≤ s.cgm.last - s.cgm.filter ∧ s.cgm.last - s.cgm.filter ≤ 92160; omega
  have hf2 : -92160 ≤ c99Features4Q8 s.cgm 2 ∧ c99Features4Q8 s.cgm 2 ≤ 92160 := by
    show -92160 ≤ s.cgm.velocity ∧ s.cgm.velocity ≤ 92160; omega
  have hf3 : -12800 ≤ c99Features4Q8 s.cgm 3 ∧ c99Features4Q8 s.cgm 3 ≤ 12800 := by
    show -12800 ≤ (if 0 < 23040 - s.cgm.last then 23040 - s.cgm.last else 0) ∧
         (if 0 < 23040 - s.cgm.last then 23040 - s.cgm.last else 0) ≤ 12800
    omega
  have p0 := int_mul_sym_box_m6 _ _ 102400 3200000 hf0 (c99CausalMonoCtxWeightQ14_bounds h 0)
  have p1 := int_mul_sym_box_m6 _ _ 92160 3200000 hf1 (c99CausalMonoCtxWeightQ14_bounds h 1)
  have p2 := int_mul_sym_box_m6 _ _ 92160 3200000 hf2 (c99CausalMonoCtxWeightQ14_bounds h 2)
  have p3 := int_mul_sym_box_m6 _ _ 12800 3200000 hf3 (c99CausalMonoCtxWeightQ14_bounds h 3)
  have p4 := int_mul_sym_box_m6 _ _ 655360 3200000 ⟨by omega, hfb.2⟩ (c99CausalMonoCtxWeightQ14_bounds h 4)
  have p5 := int_mul_sym_box_m6 _ _ 6553600 3200000 ⟨by omega, hfbl.2⟩ (c99CausalMonoCtxWeightQ14_bounds h 5)
  have p6 := int_mul_sym_box_m6 _ _ 4096000 3200000 ⟨by omega, hfc.2⟩ (c99CausalMonoCtxWeightQ14_bounds h 6)
  have p7 := int_mul_sym_box_m6 _ _ 655360 3200000 ⟨by omega, hsb.2⟩ (c99CausalMonoCtxWeightQ14_bounds h 7)
  have p8 := int_mul_sym_box_m6 _ _ 6553600 3200000 ⟨by omega, hsbl.2⟩ (c99CausalMonoCtxWeightQ14_bounds h 8)
  have p9 := int_mul_sym_box_m6 _ _ 4096000 3200000 ⟨by omega, hsc.2⟩ (c99CausalMonoCtxWeightQ14_bounds h 9)
  unfold c99CausalMonoContextAccQ32 c99RoundedShift int64Min int64Max int32Min int32Max
  have hh24 : Int.ofNat (1 <<< (24 - 1)) = 8388608 := rfl
  have hd24 : Int.ofNat (1 <<< 24) = 16777216 := rfl
  dsimp only
  rw [hh24, hd24]
  omega

private theorem int_mul_le_of_le_of_nonpos (a b w : Int) (hab : a ≤ b) (hw : w ≤ 0) :
    b * w ≤ a * w := by
  have hp : 0 ≤ (b - a) * (-w) := Int.mul_nonneg (by omega) (by omega)
  have e1 : (b - a) * (-w) = b * (-w) - a * (-w) := Int.sub_mul b a (-w)
  have e2 : b * (-w) = -(b * w) := Int.mul_neg b w
  have e3 : a * (-w) = -(a * w) := Int.mul_neg a w
  omega

private theorem int_mul_le_of_ge_of_nonneg (a b w : Int) (hba : b ≤ a) (hw : 0 ≤ w) :
    b * w ≤ a * w := by
  have hp : 0 ≤ (a - b) * w := Int.mul_nonneg (by omega) hw
  have e1 : (a - b) * w = a * w - b * w := Int.sub_mul a b w
  omega

/-- Bit-Exact C99 Fixed-Point `do`-Calculus Monotonicity (`0-LSB` Sign-Inversion Immunity):
Even after `Q32` integer MAC, symmetric-half-away-from-zero `>> 24` rounding, and `Q8` clamping,
increasing integer `Q18` basal or bolus telemetry NEVER increases the quantized C99 `Q8` forecast,
and decreasing integer `Q14` carb telemetry NEVER increases it (`s2 <= s1`). -/
theorem c99CausalMonoContext_do_calculus_monotone_q8
    (cgm : SymState3Q8) (h : Fin 12)
    (fb1 fb2 fbl1 fbl2 fc1 fc2 sb1 sb2 sbl1 sbl2 sc1 sc2 : Int)
    (h_bas : fb1 ≤ fb2 ∧ sb1 ≤ sb2)
    (h_bol : fbl1 ≤ fbl2 ∧ sbl1 ≤ sbl2)
    (h_crb : fc2 ≤ fc1 ∧ sc2 ≤ sc1) :
    let s1 : SymContextState9FP :=
      { cgm := cgm, fastBasalQ18 := fb1, fastBolusQ18 := fbl1, fastCarbsQ14 := fc1,
        slowBasalQ18 := sb1, slowBolusQ18 := sbl1, slowCarbsQ14 := sc1 }
    let s2 : SymContextState9FP :=
      { cgm := cgm, fastBasalQ18 := fb2, fastBolusQ18 := fbl2, fastCarbsQ14 := fc2,
        slowBasalQ18 := sb2, slowBolusQ18 := sbl2, slowCarbsQ14 := sc2 }
    c99CausalMonoContextForecastHeadQ8 s2 h ≤ c99CausalMonoContextForecastHeadQ8 s1 h := by
  dsimp only
  have hs := c99CausalMonoCtxWeightQ14_signs h
  have m4 := int_mul_le_of_le_of_nonpos fb1 fb2 (c99CausalMonoCtxWeightQ14 h 4) h_bas.1 hs.2.2.1
  have m5 := int_mul_le_of_le_of_nonpos fbl1 fbl2 (c99CausalMonoCtxWeightQ14 h 5) h_bol.1 hs.2.2.2.1
  have m6 := int_mul_le_of_ge_of_nonneg fc1 fc2 (c99CausalMonoCtxWeightQ14 h 6) h_crb.1 hs.2.2.2.2.1
  have m7 := int_mul_le_of_le_of_nonpos sb1 sb2 (c99CausalMonoCtxWeightQ14 h 7) h_bas.2 hs.2.2.2.2.2.1
  have m8 := int_mul_le_of_le_of_nonpos sbl1 sbl2 (c99CausalMonoCtxWeightQ14 h 8) h_bol.2 hs.2.2.2.2.2.2.1
  have m9 := int_mul_le_of_ge_of_nonneg sc1 sc2 (c99CausalMonoCtxWeightQ14 h 9) h_crb.2 hs.2.2.2.2.2.2.2
  have hacc :
      c99CausalMonoContextAccQ32
        { cgm := cgm, fastBasalQ18 := fb2, fastBolusQ18 := fbl2, fastCarbsQ14 := fc2,
          slowBasalQ18 := sb2, slowBolusQ18 := sbl2, slowCarbsQ14 := sc2 } h ≤
      c99CausalMonoContextAccQ32
        { cgm := cgm, fastBasalQ18 := fb1, fastBolusQ18 := fbl1, fastCarbsQ14 := fc1,
          slowBasalQ18 := sb1, slowBolusQ18 := sbl1, slowCarbsQ14 := sc1 } h := by
    unfold c99CausalMonoContextAccQ32
    dsimp only
    omega
  unfold c99CausalMonoContextForecastHeadQ8 c99ClipQ8 c99RoundedShift symLowQ8 symHighQ8
  have hh24 : Int.ofNat (1 <<< (24 - 1)) = 8388608 := rfl
  have hd24 : Int.ofNat (1 <<< 24) = 16777216 := rfl
  dsimp only
  rw [hh24, hd24]
  omega

end IintsSdkProofs
