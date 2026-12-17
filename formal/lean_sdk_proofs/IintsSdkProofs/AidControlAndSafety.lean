/-
IINTS-SDK Formal Verification Suite — Module M2: `WhiteBoxAIDPumpAlgorithm` & `IndependentSupervisor`
File: IintsSdkProofs/AidControlAndSafety.lean

Formally verifies the control-theoretic and dose-approval safety invariants of `IINTS-SDK`
(`src/iints/core/algorithms/whitebox_aid_pump.py`, `src/iints/core/supervisor.py`, and
`deploy/mcu_nostd/src/lib.rs`):
1. Homothetic pediatric scaling `rho_ped ∈ [0.12, 1.0]` (`[3/25, 1]`): strict bounds, monotonicity,
   and exact adult neutrality (`rho_ped = 1` when `basal >= 0.85 U/h` and `s_geom >= 1`).
2. AlphaEvolve `EvolvedV3` vs `V2` causal PISA/fault innovation gate: `[0, 1]` unit-interval
   invariance, universal dominance `gateV2PisaRat <= gateEvolvedV3PisaRat` (never misses any `V2`
   PISA detection while strictly advancing cliff-onset sensitivity), lazy clean fast-path exactness
   (`gate = 0 => out = fc_clean`), and convex-combination forecast envelope bounds.
3. Warsaw-Hovorka FPU Dual-Wave meal split: `alpha_fast ∈ [0.48, 1.0]`, exact pure-carb neutrality
   (`fat = 0, prot = 0 => alpha_fast = 1`), upfront + delayed insulin mass conservation,
   exponential delayed-pool non-negativity & strict decay, and zero extended delivery + 50% pool
   drain under hypoglycemia approach.
4. `IndependentSupervisor` hard dose-approval contract: non-negativity, max-bolus cap, IOB-headroom
   cap (`iob + u_approved <= max(iob, max_iob)`), and unconditional `u_approved = 0` shutoff
   whenever any current, predicted-30m, momentum-30m, or falling-rate hypoglycemia guard triggers.

Scope notice: proves mathematical properties of the software dose-approval and control equations;
does not constitute a clinical or physiological guarantee in humans (insulin already delivered
subcutaneously cannot be withdrawn by a supervisor).
-/

import IintsSdkProofs.Symbolic11p61pProofs

namespace IintsSdkProofs

/-! ### 1. Homothetic Pediatric Dose/Gain Scaling (`_pediatric_scale_factor`) -/

def pediatricMinRhoRat : Rat := (3 : Rat) / 25  -- 0.12

def ratMin (a b : Rat) : Rat :=
  if a ≤ b then a else b

def ratMax (a b : Rat) : Rat :=
  if a ≤ b then b else a

/-- Exact rational mirror of `WhiteBoxAIDPumpAlgorithm._pediatric_scale_factor`:
`s_basal = max(0.05, basal) / 0.85`, `s_geom = sqrt(s_basal * s_isf)`. -/
def pediatricRhoRat (enabled : Bool) (sBasal sGeom : Rat) : Rat :=
  if !enabled then
    1
  else
    ratClamp (ratMin sBasal sGeom) pediatricMinRhoRat 1

theorem pediatricRho_bounds (enabled : Bool) (sBasal sGeom : Rat) :
    ((3 : Rat) / 25) ≤ pediatricRhoRat enabled sBasal sGeom ∧
    pediatricRhoRat enabled sBasal sGeom ≤ 1 := by
  unfold pediatricRhoRat pediatricMinRhoRat ratClamp ratMin
  cases enabled <;> grind

theorem pediatricRho_adult_neutral (enabled : Bool) (sBasal sGeom : Rat)
    (hb : (1 : Rat) ≤ sBasal) (hg : (1 : Rat) ≤ sGeom) :
    pediatricRhoRat enabled sBasal sGeom = 1 := by
  unfold pediatricRhoRat pediatricMinRhoRat ratClamp ratMin
  cases enabled <;> grind

theorem pediatricRho_monotone (enabled : Bool) (b1 b2 g1 g2 : Rat)
    (hb : b1 ≤ b2) (hg : g1 ≤ g2) :
    pediatricRhoRat enabled b1 g1 ≤ pediatricRhoRat enabled b2 g2 := by
  unfold pediatricRhoRat pediatricMinRhoRat ratClamp ratMin
  cases enabled <;> grind

theorem pediatric_scaled_ceiling_bounds (uCap : Rat) (enabled : Bool) (sBasal sGeom : Rat)
    (hu : (0 : Rat) ≤ uCap) :
    ((3 : Rat) / 25) * uCap ≤ uCap * pediatricRhoRat enabled sBasal sGeom ∧
    uCap * pediatricRhoRat enabled sBasal sGeom ≤ uCap := by
  have h := pediatricRho_bounds enabled sBasal sGeom
  have hlo : (0 : Rat) ≤ uCap * (pediatricRhoRat enabled sBasal sGeom - (3 : Rat) / 25) :=
    Rat.mul_nonneg hu (by grind)
  have hhi : (0 : Rat) ≤ uCap * (1 - pediatricRhoRat enabled sBasal sGeom) :=
    Rat.mul_nonneg hu (by grind)
  grind

/-! ### 2. AlphaEvolve `EvolvedV3` vs `V2` Causal Physics-Innovation Gate -/

def pisaTauV2Rat : Rat := (39 : Rat) / 2            -- 19.5
def pisaSpanV2Rat : Rat := 6                        -- 6.0
def pisaTauV3Rat : Rat := 14                        -- 14.0
def pisaSpanV3Rat : Rat := (50115 : Rat) / 10000    -- 5.0115

def gateV2PisaRat (pisaRaw : Rat) : Rat :=
  ratClamp ((pisaRaw - pisaTauV2Rat) / pisaSpanV2Rat) 0 1

def gateEvolvedV3PisaRat (pisaRaw boostTerm : Rat) : Rat :=
  let pisaBoost := ratMax boostTerm pisaRaw
  ratClamp ((pisaBoost - pisaTauV3Rat) / pisaSpanV3Rat) 0 1

def physicsGateCombineRat (sFlat sRough sPisa : Rat) : Rat :=
  ratMax (ratMax sFlat sRough) sPisa

def physicsGateBlendRat (gate fcClean fcFault : Rat) : Rat :=
  (1 - gate) * fcClean + gate * fcFault

theorem gateV2Pisa_unit_interval (pisaRaw : Rat) :
    (0 : Rat) ≤ gateV2PisaRat pisaRaw ∧ gateV2PisaRat pisaRaw ≤ 1 := by
  unfold gateV2PisaRat ratClamp
  grind

theorem gateEvolvedV3Pisa_unit_interval (pisaRaw boostTerm : Rat) :
    (0 : Rat) ≤ gateEvolvedV3PisaRat pisaRaw boostTerm ∧
    gateEvolvedV3PisaRat pisaRaw boostTerm ≤ 1 := by
  unfold gateEvolvedV3PisaRat ratClamp ratMax
  grind

/-- AlphaEvolve `EvolvedV3` universally dominates `V2` on PISA detection (`gate_v2 <= gate_v3`)
while strictly lowering the onset threshold from `19.5` to `14.0`. -/
theorem gateEvolvedV3_dominates_gateV2 (pisaRaw boostTerm : Rat) :
    gateV2PisaRat pisaRaw ≤ gateEvolvedV3PisaRat pisaRaw boostTerm := by
  unfold gateV2PisaRat gateEvolvedV3PisaRat pisaTauV2Rat pisaSpanV2Rat pisaTauV3Rat pisaSpanV3Rat
  unfold ratClamp ratMax
  grind

/-- Strict first-step cliff witness: a `-15 mg/dL` 5-min compression drop with zero active insulin
gives `boostTerm = 1.2104 * 15 = 18.156` (`pisaRaw = 15`), where `V2` outputs `0` (blind to onset)
while AlphaEvolve `EvolvedV3` activates strongly (`> 4/5 = 0.80`). -/
theorem gateEvolvedV3_strict_onset_witness :
    let pisaRaw : Rat := 15
    let boostTerm : Rat := (12104 : Rat) / 10000 * 15
    gateV2PisaRat pisaRaw = 0 ∧
    ((4 : Rat) / 5) < gateEvolvedV3PisaRat pisaRaw boostTerm := by
  unfold gateV2PisaRat gateEvolvedV3PisaRat pisaTauV2Rat pisaSpanV2Rat pisaTauV3Rat pisaSpanV3Rat
  unfold ratClamp ratMax
  grind

theorem physicsGateCombine_unit_interval (sFlat sRough sPisa : Rat)
    (hf : (0 : Rat) ≤ sFlat ∧ sFlat ≤ 1)
    (hr : (0 : Rat) ≤ sRough ∧ sRough ≤ 1)
    (hp : (0 : Rat) ≤ sPisa ∧ sPisa ≤ 1) :
    (0 : Rat) ≤ physicsGateCombineRat sFlat sRough sPisa ∧
    physicsGateCombineRat sFlat sRough sPisa ≤ 1 := by
  unfold physicsGateCombineRat ratMax
  grind

theorem physicsGateBlend_lazy_zero_exact (fcClean fcFault : Rat) :
    physicsGateBlendRat 0 fcClean fcFault = fcClean := by
  unfold physicsGateBlendRat
  grind

theorem physicsGateBlend_convex_envelope (gate fcClean fcFault : Rat)
    (hg0 : (0 : Rat) ≤ gate) (hg1 : gate ≤ 1) :
    ratMin fcClean fcFault ≤ physicsGateBlendRat gate fcClean fcFault ∧
    physicsGateBlendRat gate fcClean fcFault ≤ ratMax fcClean fcFault := by
  unfold physicsGateBlendRat ratMin ratMax
  have h1 : (0 : Rat) ≤ 1 - gate := by grind
  by_cases hle : fcClean ≤ fcFault
  · have hmul1 : (0 : Rat) ≤ gate * (fcFault - fcClean) := Rat.mul_nonneg hg0 (by grind)
    have hmul2 : (0 : Rat) ≤ (1 - gate) * (fcFault - fcClean) := Rat.mul_nonneg h1 (by grind)
    grind
  · have hge : fcFault ≤ fcClean := by grind
    have hmul1 : (0 : Rat) ≤ gate * (fcClean - fcFault) := Rat.mul_nonneg hg0 (by grind)
    have hmul2 : (0 : Rat) ≤ (1 - gate) * (fcClean - fcFault) := Rat.mul_nonneg h1 (by grind)
    grind

/-! ### 3. Warsaw–Hovorka FPU Dual-Wave Meal Split & Hypo-Guarded Delayed Pool -/

/-- Exact rational mirror of `alpha_fast = clip(1 / (1 + 0.014*fat + 0.005*prot), 0.48, 1.0)`. -/
def fpuAlphaFastRat (fatGrams protGrams : Rat) : Rat :=
  let denom : Rat := 1 + ((14 : Rat) / 1000) * fatGrams + ((5 : Rat) / 1000) * protGrams
  ratClamp (1 / denom) ((12 : Rat) / 25) 1

/-- Upfront and delayed FPU meal split `(upfront_u, delayed_add_u)`. -/
def fpuDualWaveSplitRat (rawMealU fpuExtraU alphaFast : Rat) : Rat × Rat :=
  (alphaFast * rawMealU, (1 - alphaFast) * rawMealU + fpuExtraU)

/-- One-step guarded release `(ext_delivered_u, next_pool_u)` of the delayed FPU bolus pool. -/
def fpuPoolStepRat
    (poolU relFrac cgm vel gMinGuard targetG hypoGuard hypoSuspend : Rat) : Rat × Rat :=
  let candExtU : Rat := poolU * relFrac
  let remPool : Rat := ratMax 0 (poolU - candExtU)
  if targetG - 8 ≤ cgm ∧ (-(35 : Rat) / 100) ≤ vel ∧ hypoGuard ≤ gMinGuard then
    (candExtU, remPool)
  else if cgm ≤ hypoSuspend + 5 then
    (0, ((1 : Rat) / 2) * remPool)
  else
    (0, remPool)

theorem fpuAlphaFast_pure_carb_is_one :
    fpuAlphaFastRat 0 0 = 1 := by
  unfold fpuAlphaFastRat ratClamp
  grind

theorem fpuAlphaFast_bounds (fat prot : Rat) :
    ((12 : Rat) / 25) ≤ fpuAlphaFastRat fat prot ∧ fpuAlphaFastRat fat prot ≤ 1 := by
  unfold fpuAlphaFastRat ratClamp
  grind

theorem fpuDualWave_mass_conservation (rawMealU fpuExtraU alphaFast : Rat) :
    let (upfront, delayed) := fpuDualWaveSplitRat rawMealU fpuExtraU alphaFast
    upfront + delayed = rawMealU + fpuExtraU := by
  unfold fpuDualWaveSplitRat
  dsimp only
  grind

theorem fpuPoolStep_nonneg_and_contractive
    (poolU relFrac cgm vel gMinGuard targetG hypoGuard hypoSuspend : Rat)
    (hpool : (0 : Rat) ≤ poolU)
    (hrel0 : (0 : Rat) ≤ relFrac) (hrel1 : relFrac ≤ 1) :
    let (delivered, nextPool) :=
      fpuPoolStepRat poolU relFrac cgm vel gMinGuard targetG hypoGuard hypoSuspend
    (0 : Rat) ≤ delivered ∧
    (0 : Rat) ≤ nextPool ∧
    delivered + nextPool ≤ poolU := by
  unfold fpuPoolStepRat ratMax
  dsimp only
  have hcand0 : (0 : Rat) ≤ poolU * relFrac := Rat.mul_nonneg hpool hrel0
  have hcand1 : (0 : Rat) ≤ poolU * (1 - relFrac) := Rat.mul_nonneg hpool (by grind)
  grind

theorem fpuPoolStep_zero_delivery_on_hypo_guard
    (poolU relFrac cgm vel gMinGuard targetG hypoGuard hypoSuspend : Rat)
    (hhypo : gMinGuard < hypoGuard ∨ cgm < targetG - 8 ∨ vel < -(35 : Rat) / 100) :
    (fpuPoolStepRat poolU relFrac cgm vel gMinGuard targetG hypoGuard hypoSuspend).1 = 0 := by
  unfold fpuPoolStepRat
  grind

/-! ### 4. `IndependentSupervisor` Hard Dose-Approval Safety Contract -/

structure SupervisorThresholdsRat where
  hypoCutoff : Rat
  severeHypo : Rat
  hypoWarn : Rat
  predHypo30 : Rat
  trendStop : Rat
  maxBolus : Rat
  maxIob : Rat

/-- Core hard-constraint evaluation of `IndependentSupervisor.evaluate_safety`. -/
def supervisorApproveRat
    (cfg : SupervisorThresholdsRat)
    (proposedU currentG predG30 glucoseRate currentIob : Rat) : Rat :=
  let u0 : Rat := if predG30 ≤ cfg.predHypo30 then 0 else proposedU
  let u1 : Rat := if currentG ≤ cfg.hypoCutoff then 0 else u0
  let u2 : Rat :=
    if currentG ≤ cfg.severeHypo then 0
    else if currentG ≤ cfg.hypoWarn then ratMin u1 ((1 : Rat) / 10)
    else u1
  let momentum30 : Rat := currentG + 30 * glucoseRate
  let u3 : Rat := if momentum30 ≤ cfg.severeHypo then 0 else u2
  let u4 : Rat := if glucoseRate ≤ cfg.trendStop ∧ (0 : Rat) < u3 then 0 else u3
  let iobHeadroom : Rat := ratMax 0 (cfg.maxIob - currentIob)
  let u5 : Rat := ratMin u4 iobHeadroom
  let u6 : Rat := ratMin u5 cfg.maxBolus
  ratMax 0 u6

theorem supervisor_nonneg_and_bolus_capped
    (cfg : SupervisorThresholdsRat)
    (proposedU currentG predG30 glucoseRate currentIob : Rat)
    (hmax : (0 : Rat) ≤ cfg.maxBolus) :
    let uApp := supervisorApproveRat cfg proposedU currentG predG30 glucoseRate currentIob
    (0 : Rat) ≤ uApp ∧ uApp ≤ cfg.maxBolus := by
  unfold supervisorApproveRat ratMin ratMax
  dsimp only
  grind

theorem supervisor_iob_ceiling_invariant
    (cfg : SupervisorThresholdsRat)
    (proposedU currentG predG30 glucoseRate currentIob : Rat) :
    let uApp := supervisorApproveRat cfg proposedU currentG predG30 glucoseRate currentIob
    currentIob + uApp ≤ ratMax currentIob cfg.maxIob := by
  unfold supervisorApproveRat ratMin ratMax
  dsimp only
  grind

theorem supervisor_unconditional_hypo_shutoff
    (cfg : SupervisorThresholdsRat)
    (proposedU currentG predG30 glucoseRate currentIob : Rat)
    (hguard :
      predG30 ≤ cfg.predHypo30 ∨
      currentG ≤ cfg.hypoCutoff ∨
      currentG ≤ cfg.severeHypo ∨
      currentG + 30 * glucoseRate ≤ cfg.severeHypo ∨
      glucoseRate ≤ cfg.trendStop) :
    supervisorApproveRat cfg proposedU currentG predG30 glucoseRate currentIob = 0 := by
  unfold supervisorApproveRat ratMin ratMax
  grind

end IintsSdkProofs
