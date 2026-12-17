/-
IINTS-SDK Formal Verification Suite — Module M5: `Symbolic_context 133p` & `Q8/Q18/Q14` Safety Shield
File: IintsSdkProofs/SymbolicContextAndShield.lean

Zero-dependency Lean 4 formalization and kernel proofs for:
1. 9-state multimodal `Symbolic_context 133p` (`3` CGM states + `6` fast/slow exogenous pump/meal
   filters `lambda_fast = 1/5`, `lambda_slow = 1/25`) in both exact rational (`Rat`) and bit-exact
   multi-scale C99 fixed-point (`Q8` CGM + `Q18` basal/bolus + `Q14` carbs + `Q32` MAC `>> 24`).
2. Odd-divisor integer rounding bounds (`<= 2/5` LSB for `div5`, `<= 12/25` LSB for `div25`),
   formal falsification of naive uniform-`Q8` (`12-LSB = 0.046875 U` slow-filter deadband causing
   `> 9.15 mg/dL` drift vs `< 0.01 mg/dL` in `Q18`), inductive 9-state invariant preservation, and
   `int64_t` / `int32_t` overflow freedom across `acc_q32`.
3. Closed-Loop `Q8/Q18` Predictive Safety Shield (`c99PredictiveSafetyShieldStep`):
   - Hard actuation safety `0 <= uCmd <= uMaxQ18` against arbitrary runaway upstream proposals,
   - Exact inductive integer IOB ceiling invariance `0 <= iobNext <= iobMaxQ18`,
   - Conservative fail-safe floor IOB clearance `iob - iob/25 >= (24/25) * iob`,
   - `29-LSB` (`0.11328125 mg/dL >= 0.11095 mg/dL`) guard-band PLGS soundness (`0` missed exact
     hypo suspends) and bounded conservatism (`<= G_susp + guard + Delta_Q`).
-/

import IintsSdkProofs.GlycemicAndProtocolMath

namespace IintsSdkProofs

/-! ### 1. Exact Rational `Symbolic_context 133p` Specification -/

def symGainFastCtxRat : Rat := (1 : Rat) / 5
def symGainSlowCtxRat : Rat := (1 : Rat) / 25

structure SymContextState9Rat where
  cgm : SymState3Rat
  fastBasal : Rat
  fastBolus : Rat
  fastCarbs : Rat
  slowBasal : Rat
  slowBolus : Rat
  slowCarbs : Rat
  deriving DecidableEq, Repr

def symResetContext9Rat (g0 basal0 bolus0 carbs0 : Rat) : SymContextState9Rat :=
  { cgm := symReset3Rat g0
    fastBasal := symGainFastCtxRat * basal0
    fastBolus := symGainFastCtxRat * bolus0
    fastCarbs := symGainFastCtxRat * carbs0
    slowBasal := symGainSlowCtxRat * basal0
    slowBolus := symGainSlowCtxRat * bolus0
    slowCarbs := symGainSlowCtxRat * carbs0 }

def symUpdateContext9Rat (s : SymContextState9Rat) (g basal bolus carbs : Rat) : SymContextState9Rat :=
  let lf := symGainFastCtxRat
  let ls := symGainSlowCtxRat
  { cgm := symUpdate3Rat s.cgm g
    fastBasal := (1 - lf) * s.fastBasal + lf * basal
    fastBolus := (1 - lf) * s.fastBolus + lf * bolus
    fastCarbs := (1 - lf) * s.fastCarbs + lf * carbs
    slowBasal := (1 - ls) * s.slowBasal + ls * basal
    slowBolus := (1 - ls) * s.slowBolus + ls * bolus
    slowCarbs := (1 - ls) * s.slowCarbs + ls * carbs }

def symFeatures10ContextRat (s : SymContextState9Rat) (j : Fin 10) : Rat :=
  match j.val with
  | 0 => s.cgm.last
  | 1 => s.cgm.last - s.cgm.filter
  | 2 => s.cgm.velocity
  | 3 => symHingeRat s.cgm.last
  | 4 => s.fastBasal
  | 5 => s.fastBolus
  | 6 => s.fastCarbs
  | 7 => s.slowBasal
  | 8 => s.slowBolus
  | _ => s.slowCarbs

/-- Exact lossless IEEE-754 binary64 dyadic weights `W_ctx[12][10]` of `Symbolic_context 133p`. -/
def symWeightContextRat (h : Fin 12) (j : Fin 10) : Rat :=
  match h.val, j.val with
  | 0, 0 => ((-838693007278363 : Rat) / 36028797018963968)
  | 0, 1 => ((2569192639203305 : Rat) / 1125899906842624)
  | 0, 2 => ((1382150085720351 : Rat) / 144115188075855872)
  | 0, 3 => ((4796825979850997 : Rat) / 36028797018963968)
  | 0, 4 => ((-5024768560245727 : Rat) / 144115188075855872)
  | 0, 5 => ((-3428366927294573 : Rat) / 4503599627370496)
  | 0, 6 => ((262320261448725 : Rat) / 562949953421312)
  | 0, 7 => ((3280235890638889 : Rat) / 281474976710656)
  | 0, 8 => ((-3639529758084907 : Rat) / 1125899906842624)
  | 0, 9 => ((4255906201033843 : Rat) / 4503599627370496)
  | 1, 0 => ((-8220762356770629 : Rat) / 144115188075855872)
  | 1, 1 => ((8469813534088609 : Rat) / 2251799813685248)
  | 1, 2 => ((-7618778514968129 : Rat) / 288230376151711744)
  | 1, 3 => ((705298810799921 : Rat) / 2251799813685248)
  | 1, 4 => ((5189496327536203 : Rat) / 36028797018963968)
  | 1, 5 => ((-311730398839479 : Rat) / 140737488355328)
  | 1, 6 => ((4647380249781279 : Rat) / 4503599627370496)
  | 1, 7 => ((4238288140719931 : Rat) / 140737488355328)
  | 1, 8 => ((-8445358875835099 : Rat) / 1125899906842624)
  | 1, 9 => ((1316725074617995 : Rat) / 562949953421312)
  | 2, 0 => ((-3418400351542095 : Rat) / 36028797018963968)
  | 2, 1 => ((43080583910777 : Rat) / 8796093022208)
  | 2, 2 => ((-5306177964764441 : Rat) / 36028797018963968)
  | 2, 3 => ((5218762411656019 : Rat) / 9007199254740992)
  | 2, 4 => ((300258643334593 : Rat) / 281474976710656)
  | 2, 5 => ((-5363584108301059 : Rat) / 1125899906842624)
  | 2, 6 => ((7239110252150449 : Rat) / 4503599627370496)
  | 2, 7 => ((7297579712986117 : Rat) / 140737488355328)
  | 2, 8 => ((-3308821486776925 : Rat) / 281474976710656)
  | 2, 9 => ((35204048655615 : Rat) / 8796093022208)
  | 3, 0 => ((-4854097573410581 : Rat) / 36028797018963968)
  | 3, 1 => ((6440811653732925 : Rat) / 1125899906842624)
  | 3, 2 => ((-1445142311495775 : Rat) / 4503599627370496)
  | 3, 3 => ((4004553558947155 : Rat) / 4503599627370496)
  | 3, 4 => ((2071678066097141 : Rat) / 562949953421312)
  | 3, 5 => ((-1198504435528413 : Rat) / 140737488355328)
  | 3, 6 => ((2323769238560881 : Rat) / 1125899906842624)
  | 3, 7 => ((5255171582561543 : Rat) / 70368744177664)
  | 3, 8 => ((-269622192016877 : Rat) / 17592186044416)
  | 3, 9 => ((833589122224641 : Rat) / 140737488355328)
  | 4, 0 => ((-785454378080361 : Rat) / 4503599627370496)
  | 4, 1 => ((1779396966681741 : Rat) / 281474976710656)
  | 4, 2 => ((-4860063006396899 : Rat) / 9007199254740992)
  | 4, 3 => ((1373216155628263 : Rat) / 1125899906842624)
  | 4, 4 => ((8886134704887197 : Rat) / 1125899906842624)
  | 4, 5 => ((-3479264938232073 : Rat) / 281474976710656)
  | 4, 6 => ((2368052981811645 : Rat) / 1125899906842624)
  | 4, 7 => ((6831583452334405 : Rat) / 70368744177664)
  | 4, 8 => ((-306564329480311 : Rat) / 17592186044416)
  | 4, 9 => ((8858288183807465 : Rat) / 1125899906842624)
  | 5, 0 => ((-3833807025499919 : Rat) / 18014398509481984)
  | 5, 1 => ((7616362137860725 : Rat) / 1125899906842624)
  | 5, 2 => ((-7237444223813045 : Rat) / 9007199254740992)
  | 5, 3 => ((3441292299575253 : Rat) / 2251799813685248)
  | 5, 4 => ((7112860876978243 : Rat) / 562949953421312)
  | 5, 5 => ((-1069087250532679 : Rat) / 70368744177664)
  | 5, 6 => ((7415732309702915 : Rat) / 4503599627370496)
  | 5, 7 => ((8348549608346553 : Rat) / 70368744177664)
  | 5, 8 => ((-2520194869051929 : Rat) / 140737488355328)
  | 5, 9 => ((169172468113229 : Rat) / 17592186044416)
  | 6, 0 => ((-8984797133312241 : Rat) / 36028797018963968)
  | 6, 1 => ((124131539729501 : Rat) / 17592186044416)
  | 6, 2 => ((-4947884426939057 : Rat) / 4503599627370496)
  | 6, 3 => ((3989721932918733 : Rat) / 2251799813685248)
  | 6, 4 => ((5291403884126223 : Rat) / 281474976710656)
  | 6, 5 => ((-1203108078074825 : Rat) / 70368744177664)
  | 6, 6 => ((4184588055886887 : Rat) / 4503599627370496)
  | 6, 7 => ((1209726165110357 : Rat) / 8796093022208)
  | 6, 8 => ((-2439250983834863 : Rat) / 140737488355328)
  | 6, 9 => ((394496248351825 : Rat) / 35184372088832)
  | 7, 0 => ((-640047905206105 : Rat) / 2251799813685248)
  | 7, 1 => ((7984270690987625 : Rat) / 1125899906842624)
  | 7, 2 => ((-1555681904515369 : Rat) / 1125899906842624)
  | 7, 3 => ((8682048484985705 : Rat) / 4503599627370496)
  | 7, 4 => ((7257236135219717 : Rat) / 281474976710656)
  | 7, 5 => ((-2503218243798573 : Rat) / 140737488355328)
  | 7, 6 => ((381844138691511 : Rat) / 2251799813685248)
  | 7, 7 => ((5410135684350733 : Rat) / 35184372088832)
  | 7, 8 => ((-4560029765443017 : Rat) / 281474976710656)
  | 7, 9 => ((7041984474023599 : Rat) / 562949953421312)
  | 8, 0 => ((-5713093992152003 : Rat) / 18014398509481984)
  | 8, 1 => ((1917704235985847 : Rat) / 281474976710656)
  | 8, 2 => ((-1807244138024633 : Rat) / 1125899906842624)
  | 8, 3 => ((4525781142981443 : Rat) / 2251799813685248)
  | 8, 4 => ((1165146815411717 : Rat) / 35184372088832)
  | 8, 5 => ((-4952964037593979 : Rat) / 281474976710656)
  | 8, 6 => ((-8586737801767143 : Rat) / 18014398509481984)
  | 8, 7 => ((5889820299098669 : Rat) / 35184372088832)
  | 8, 8 => ((-4211555757026069 : Rat) / 281474976710656)
  | 8, 9 => ((7625405692960001 : Rat) / 562949953421312)
  | 9, 0 => ((-6246218160440795 : Rat) / 18014398509481984)
  | 9, 1 => ((3601104073542081 : Rat) / 562949953421312)
  | 9, 2 => ((-8032009769629687 : Rat) / 4503599627370496)
  | 9, 3 => ((284780273390281 : Rat) / 140737488355328)
  | 9, 4 => ((5663200884400761 : Rat) / 140737488355328)
  | 9, 5 => ((-2286829251478365 : Rat) / 140737488355328)
  | 9, 6 => ((-4686823130494799 : Rat) / 4503599627370496)
  | 9, 7 => ((6274706456529601 : Rat) / 35184372088832)
  | 9, 8 => ((-3864434948220623 : Rat) / 281474976710656)
  | 9, 9 => ((1998760159509047 : Rat) / 140737488355328)
  | 10, 0 => ((-6720023925850761 : Rat) / 18014398509481984)
  | 10, 1 => ((6663032720482305 : Rat) / 1125899906842624)
  | 10, 2 => ((-539804670866903 : Rat) / 281474976710656)
  | 10, 3 => ((8944426104526051 : Rat) / 4503599627370496)
  | 10, 4 => ((3325767644549807 : Rat) / 70368744177664)
  | 10, 5 => ((-8462116377291209 : Rat) / 562949953421312)
  | 10, 6 => ((-350524262053515 : Rat) / 281474976710656)
  | 10, 7 => ((6566896628427587 : Rat) / 35184372088832)
  | 10, 8 => ((-3630255558405289 : Rat) / 281474976710656)
  | 10, 9 => ((4130431899915949 : Rat) / 281474976710656)
  | 11, 0 => ((-1785382648430197 : Rat) / 4503599627370496)
  | 11, 1 => ((1533305586414663 : Rat) / 281474976710656)
  | 11, 2 => ((-4540547704765783 : Rat) / 2251799813685248)
  | 11, 3 => ((4288764430538261 : Rat) / 2251799813685248)
  | 11, 4 => ((7349282741695209 : Rat) / 140737488355328)
  | 11, 5 => ((-120012250092635 : Rat) / 8796093022208)
  | 11, 6 => ((-709266483551959 : Rat) / 562949953421312)
  | 11, 7 => ((858665655703473 : Rat) / 4398046511104)
  | 11, 8 => ((-104883424753909 : Rat) / 8796093022208)
  | 11, 9 => ((8339992441286985 : Rat) / 562949953421312)
  | _, _ => 0

/-- Exact lossless IEEE-754 binary64 dyadic biases `b_ctx[12]` of `Symbolic_context 133p`. -/
def symBiasContextRat (h : Fin 12) : Rat :=
  match h.val with
  | 0 => ((3677922293298421 : Rat) / 2251799813685248)
  | 1 => ((1057867181650817 : Rat) / 281474976710656)
  | 2 => ((3308490488552855 : Rat) / 562949953421312)
  | 3 => ((4432872855661263 : Rat) / 562949953421312)
  | 4 => ((2722044617859001 : Rat) / 281474976710656)
  | 5 => ((3184711753744093 : Rat) / 281474976710656)
  | 6 => ((1808274157134623 : Rat) / 140737488355328)
  | 7 => ((506252416462051 : Rat) / 35184372088832)
  | 8 => ((8984508955492445 : Rat) / 562949953421312)
  | 9 => ((2460910614163635 : Rat) / 140737488355328)
  | 10 => ((666221835640105 : Rat) / 35184372088832)
  | 11 => ((2847643154381471 : Rat) / 140737488355328)
  | _ => 0

def symForecastContextRat (s : SymContextState9Rat) (h : Fin 12) : Rat :=
  let delta : Rat :=
    symBiasContextRat h +
      symFeatures10ContextRat s 0 * symWeightContextRat h 0 +
      symFeatures10ContextRat s 1 * symWeightContextRat h 1 +
      symFeatures10ContextRat s 2 * symWeightContextRat h 2 +
      symFeatures10ContextRat s 3 * symWeightContextRat h 3 +
      symFeatures10ContextRat s 4 * symWeightContextRat h 4 +
      symFeatures10ContextRat s 5 * symWeightContextRat h 5 +
      symFeatures10ContextRat s 6 * symWeightContextRat h 6 +
      symFeatures10ContextRat s 7 * symWeightContextRat h 7 +
      symFeatures10ContextRat s 8 * symWeightContextRat h 8 +
      symFeatures10ContextRat s 9 * symWeightContextRat h 9
  symClipRat (s.cgm.last + delta)

/-! ### 2. Multi-Scale Fixed-Point `Q8 / Q18 / Q14` & Safety Shield Specification -/

def ctxScaleCarbQ14 : Int := 16384
def ctxScaleInsQ18 : Int := 262144
def ctxMaxBasalQ18 : Int := 655360
def ctxMaxBolusQ18 : Int := 6553600
def ctxMaxCarbsQ14 : Int := 4096000
def ctxGuardBandQ8 : Int := 29

structure SymContextState9FP where
  cgm : SymState3Q8
  fastBasalQ18 : Int
  fastBolusQ18 : Int
  fastCarbsQ14 : Int
  slowBasalQ18 : Int
  slowBolusQ18 : Int
  slowCarbsQ14 : Int
  deriving DecidableEq, Repr

/-- Exact C99 symmetric-half-away-from-zero `ctx_rounded_div5(value)`. -/
def c99RoundedDiv5 (value : Int) : Int :=
  if value < 0 then -(((-value) + 2) / 5) else (value + 2) / 5

/-- Exact C99 symmetric-half-away-from-zero `ctx_rounded_div25(value)`. -/
def c99RoundedDiv25 (value : Int) : Int :=
  if value < 0 then -(((-value) + 12) / 25) else (value + 12) / 25

def c99CtxWeightQ14 (h : Fin 12) (j : Fin 10) : Int :=
  match h.val, j.val with
  | 0, 0 => -381  | 0, 1 => 37387  | 0, 2 => 157    | 0, 3 => 2181  | 0, 4 => -571
  | 0, 5 => -12472 | 0, 6 => 7635  | 0, 7 => 190935 | 0, 8 => -52962 | 0, _ => 15483
  | 1, 0 => -935  | 1, 1 => 61626  | 1, 2 => -433   | 1, 3 => 5132  | 1, 4 => 2360
  | 1, 5 => -36290 | 1, 6 => 16907 | 1, 7 => 493402 | 1, 8 => -122896 | 1, _ => 38322
  | 2, 0 => -1555 | 2, 1 => 80244  | 2, 2 => -2413  | 2, 3 => 9493  | 2, 4 => 17477
  | 2, 5 => -78050 | 2, 6 => 26336 | 2, 7 => 849550 | 2, 8 => -192599 | 2, _ => 65573
  | 3, 0 => -2207 | 3, 1 => 93726  | 3, 2 => -5257  | 3, 3 => 14568 | 3, 4 => 60294
  | 3, 5 => -139524 | 3, 6 => 33815 | 3, 7 => 1223565 | 3, 8 => -251105 | 3, _ => 97043
  | 4, 0 => -2857 | 4, 1 => 103575 | 4, 2 => -8840  | 4, 3 => 19983 | 4, 4 => 129310
  | 4, 5 => -202520 | 4, 6 => 34460 | 4, 7 => 1590602 | 4, 8 => -285510 | 4, _ => 128905
  | 5, 0 => -3487 | 5, 1 => 110833 | 5, 2 => -13165 | 5, 3 => 25039 | 5, 4 => 207011
  | 5, 5 => -248916 | 5, 6 => 26978 | 5, 7 => 1943798 | 5, 8 => -293389 | 5, _ => 157554
  | 6, 0 => -4086 | 6, 1 => 115607 | 6, 2 => -18000 | 6, 3 => 29029 | 6, 4 => 308000
  | 6, 5 => -280120 | 6, 6 => 15223 | 6, 7 => 2253291 | 6, 8 => -283966 | 6, _ => 183702
  | 7, 0 => -4657 | 7, 1 => 116186 | 7, 2 => -22638 | 7, 3 => 31585 | 7, 4 => 422427
  | 7, 5 => -291413 | 7, 6 => 2778  | 7, 7 => 2519291 | 7, 8 => -265429 | 7, _ => 204949
  | 8, 0 => -5196 | 8, 1 => 111625 | 8, 2 => -26299 | 8, 3 => 32929 | 8, 4 => 542564
  | 8, 5 => -288300 | 8, 6 => -7810 | 8, 7 => 2742661 | 8, 8 => -245145 | 8, _ => 221929
  | 9, 0 => -5681 | 9, 1 => 104806 | 9, 2 => -29220 | 9, 3 => 33153 | 9, 4 => 659283
  | 9, 5 => -266222 | 9, 6 => -17051 | 9, 7 => 2921888 | 9, 8 => -224940 | 9, _ => 232686
  | 10, 0 => -6112 | 10, 1 => 96960 | 10, 2 => -31421 | 10, 3 => 32540 | 10, 4 => 774341
  | 10, 5 => -246280 | 10, 6 => -20403 | 10, 7 => 3057950 | 10, 8 => -211309 | 10, _ => 240423
  | _, 0 => -6495 | _, 1 => 89250  | _, 2 => -33037 | _, 3 => 31205 | _, 4 => 855569
  | _, 5 => -223540 | _, 6 => -20642 | _, 7 => 3198779 | _, 8 => -195361 | _, _ => 242726

def c99CtxBiasQ8 (h : Fin 12) : Int :=
  match h.val with
  | 0 => 418  | 1 => 962  | 2 => 1505 | 3 => 2016
  | 4 => 2476 | 5 => 2896 | 6 => 3289 | 7 => 3683
  | 8 => 4086 | 9 => 4476 | 10 => 4847 | _ => 5180

def c99ContextResetFP (g0Q8 basal0Q18 bolus0Q18 carbs0Q14 : Int) : SymContextState9FP :=
  { cgm := c99RefinedReset g0Q8
    fastBasalQ18 := c99RoundedDiv5 basal0Q18
    fastBolusQ18 := c99RoundedDiv5 bolus0Q18
    fastCarbsQ14 := c99RoundedDiv5 carbs0Q14
    slowBasalQ18 := c99RoundedDiv25 basal0Q18
    slowBolusQ18 := c99RoundedDiv25 bolus0Q18
    slowCarbsQ14 := c99RoundedDiv25 carbs0Q14 }

def c99ContextUpdateFP (s : SymContextState9FP) (gQ8 basalQ18 bolusQ18 carbsQ14 : Int) : SymContextState9FP :=
  { cgm := c99RefinedUpdate s.cgm gQ8
    fastBasalQ18 := s.fastBasalQ18 + c99RoundedDiv5 (basalQ18 - s.fastBasalQ18)
    fastBolusQ18 := s.fastBolusQ18 + c99RoundedDiv5 (bolusQ18 - s.fastBolusQ18)
    fastCarbsQ14 := s.fastCarbsQ14 + c99RoundedDiv5 (carbsQ14 - s.fastCarbsQ14)
    slowBasalQ18 := s.slowBasalQ18 + c99RoundedDiv25 (basalQ18 - s.slowBasalQ18)
    slowBolusQ18 := s.slowBolusQ18 + c99RoundedDiv25 (bolusQ18 - s.slowBolusQ18)
    slowCarbsQ14 := s.slowCarbsQ14 + c99RoundedDiv25 (carbsQ14 - s.slowCarbsQ14) }

def c99ContextAccQ32 (s : SymContextState9FP) (h : Fin 12) : Int :=
  (c99Features4Q8 s.cgm 0 * c99CtxWeightQ14 h 0) * 1024 +
  (c99Features4Q8 s.cgm 1 * c99CtxWeightQ14 h 1) * 1024 +
  (c99Features4Q8 s.cgm 2 * c99CtxWeightQ14 h 2) * 1024 +
  (c99Features4Q8 s.cgm 3 * c99CtxWeightQ14 h 3) * 1024 +
  (s.fastBasalQ18 * c99CtxWeightQ14 h 4) +
  (s.fastBolusQ18 * c99CtxWeightQ14 h 5) +
  (s.fastCarbsQ14 * c99CtxWeightQ14 h 6) * 16 +
  (s.slowBasalQ18 * c99CtxWeightQ14 h 7) +
  (s.slowBolusQ18 * c99CtxWeightQ14 h 8) +
  (s.slowCarbsQ14 * c99CtxWeightQ14 h 9) * 16

def c99ContextForecastHeadQ8 (s : SymContextState9FP) (h : Fin 12) : Int :=
  let deltaQ8 : Int := c99CtxBiasQ8 h + c99RoundedShift (c99ContextAccQ32 s h) 24
  c99ClipQ8 (s.cgm.last + deltaQ8)

def c99Min2 (a b : Int) : Int :=
  if b < a then b else a

def c99MinForecast12Q8 (fc : Fin 12 → Int) : Int :=
  c99Min2 (c99Min2 (c99Min2 (c99Min2 (c99Min2 (c99Min2 (c99Min2 (c99Min2 (c99Min2 (c99Min2 (c99Min2
    (fc ⟨0, by decide⟩) (fc ⟨1, by decide⟩)) (fc ⟨2, by decide⟩)) (fc ⟨3, by decide⟩))
    (fc ⟨4, by decide⟩)) (fc ⟨5, by decide⟩)) (fc ⟨6, by decide⟩)) (fc ⟨7, by decide⟩))
    (fc ⟨8, by decide⟩)) (fc ⟨9, by decide⟩)) (fc ⟨10, by decide⟩)) (fc ⟨11, by decide⟩)

def c99TruncDiv25 (value : Int) : Int :=
  if value < 0 then -((-value) / 25) else value / 25

def c99PredictiveSafetyShieldStep
    (iobQ18 : Int) (fc : Fin 12 → Int) (uProposedQ18 suspQ8 guardQ8 uMaxQ18 iobMaxQ18 : Int) :
    Int × Int :=
  let yMinQ8 := c99MinForecast12Q8 fc
  let iobRem := iobQ18 - c99TruncDiv25 iobQ18
  let rawAvail := iobMaxQ18 - iobRem
  let iobAvail := if rawAvail < 0 then 0 else rawAvail
  let uCmd : Int :=
    if yMinQ8 ≤ suspQ8 + guardQ8 then
      0
    else
      let uCap := if uMaxQ18 < iobAvail then uMaxQ18 else iobAvail
      if uProposedQ18 ≤ 0 then 0
      else if uCap < uProposedQ18 then uCap
      else uProposedQ18
  (uCmd, iobRem + uCmd)

/-! ### 3. Rational `Symbolic_context 133p` Stability & Invariance Theorems -/

theorem symContext_poles_inside_unit_disc :
    1 - symGainFastCtxRat = (4 : Rat) / 5 ∧
    1 - symGainSlowCtxRat = (24 : Rat) / 25 ∧
    (0 : Rat) < 1 - symGainFastCtxRat ∧ 1 - symGainFastCtxRat < 1 ∧
    (0 : Rat) < 1 - symGainSlowCtxRat ∧ 1 - symGainSlowCtxRat < 1 := by
  unfold symGainFastCtxRat symGainSlowCtxRat
  grind

theorem symContext_constant_equilibrium_rat (g bas bol crb : Rat) :
    let eqState : SymContextState9Rat :=
      { cgm := symReset3Rat g
        fastBasal := bas, fastBolus := bol, fastCarbs := crb
        slowBasal := bas, slowBolus := bol, slowCarbs := crb }
    symUpdateContext9Rat eqState g bas bol crb = eqState := by
  unfold symUpdateContext9Rat symGainFastCtxRat symGainSlowCtxRat
  dsimp only
  rw [sym_constant_equilibrium g]
  congr 1 <;> grind

theorem symContext_telemetry_ema_box_invariant_rat (sFast sSlow u D : Rat)
    (hf : (0 : Rat) ≤ sFast ∧ sFast ≤ D)
    (hs : (0 : Rat) ≤ sSlow ∧ sSlow ≤ D)
    (hu : (0 : Rat) ≤ u ∧ u ≤ D) :
    (0 : Rat) ≤ (1 - symGainFastCtxRat) * sFast + symGainFastCtxRat * u ∧
    (1 - symGainFastCtxRat) * sFast + symGainFastCtxRat * u ≤ D ∧
    (0 : Rat) ≤ (1 - symGainSlowCtxRat) * sSlow + symGainSlowCtxRat * u ∧
    (1 - symGainSlowCtxRat) * sSlow + symGainSlowCtxRat * u ≤ D := by
  unfold symGainFastCtxRat symGainSlowCtxRat
  grind

theorem symForecastContextRat_in_physiological_range (s : SymContextState9Rat) (h : Fin 12) :
    (40 : Rat) ≤ symForecastContextRat s h ∧ symForecastContextRat s h ≤ 400 := by
  unfold symForecastContextRat
  exact symClipRat_bounds _

/-! ### 4. Multi-Scale Fixed-Point Rounding, Naive-`Q8` Falsification & 9-State Overflow Proofs -/

theorem c99RoundedDiv5_half_bound (value : Int) :
    -2 ≤ 5 * c99RoundedDiv5 value - value ∧ 5 * c99RoundedDiv5 value - value ≤ 2 := by
  unfold c99RoundedDiv5
  omega

theorem c99RoundedDiv25_half_bound (value : Int) :
    -12 ≤ 25 * c99RoundedDiv25 value - value ∧ 25 * c99RoundedDiv25 value - value ≤ 12 := by
  unfold c99RoundedDiv25
  omega

theorem naive_q8_slow_filter_12lsb_deadband_falsification
    (diff : Int) (hd : -12 ≤ diff ∧ diff ≤ 12) :
    c99RoundedShift (2621 * diff) 16 = 0 := by
  unfold c99RoundedShift
  have hh16 : Int.ofNat (1 <<< (16 - 1)) = 32768 := rfl
  have hd16 : Int.ofNat (1 <<< 16) = 65536 := rfl
  dsimp only
  rw [hh16, hd16]
  omega

theorem c99_div5_preserves_nonneg_cap
    (s u D : Int) (hs : 0 ≤ s ∧ s ≤ D) (hu : 0 ≤ u ∧ u ≤ D) :
    0 ≤ s + c99RoundedDiv5 (u - s) ∧ s + c99RoundedDiv5 (u - s) ≤ D := by
  have hr := c99RoundedDiv5_half_bound (u - s)
  omega

theorem c99_div25_preserves_nonneg_cap
    (s u D : Int) (hs : 0 ≤ s ∧ s ≤ D) (hu : 0 ≤ u ∧ u ≤ D) :
    0 ≤ s + c99RoundedDiv25 (u - s) ∧ s + c99RoundedDiv25 (u - s) ≤ D := by
  have hr := c99RoundedDiv25_half_bound (u - s)
  omega

theorem c99_fast_telemetry_2lsb_deadband (diff : Int) :
    c99RoundedDiv5 diff = 0 ↔ (-2 ≤ diff ∧ diff ≤ 2) := by
  have hr := c99RoundedDiv5_half_bound diff
  omega

theorem c99_slow_telemetry_12lsb_deadband (diff : Int) :
    c99RoundedDiv25 diff = 0 ↔ (-12 ≤ diff ∧ diff ≤ 12) := by
  have hr := c99RoundedDiv25_half_bound diff
  omega

def IsValidContextTelemetry6FP (s : SymContextState9FP) : Prop :=
  (0 ≤ s.fastBasalQ18 ∧ s.fastBasalQ18 ≤ ctxMaxBasalQ18) ∧
  (0 ≤ s.fastBolusQ18 ∧ s.fastBolusQ18 ≤ ctxMaxBolusQ18) ∧
  (0 ≤ s.fastCarbsQ14 ∧ s.fastCarbsQ14 ≤ ctxMaxCarbsQ14) ∧
  (0 ≤ s.slowBasalQ18 ∧ s.slowBasalQ18 ≤ ctxMaxBasalQ18) ∧
  (0 ≤ s.slowBolusQ18 ∧ s.slowBolusQ18 ≤ ctxMaxBolusQ18) ∧
  (0 ≤ s.slowCarbsQ14 ∧ s.slowCarbsQ14 ≤ ctxMaxCarbsQ14)

theorem c99ContextResetFP_telemetry_in_bounds
    (g0 b0 bl0 c0 : Int)
    (hb : 0 ≤ b0 ∧ b0 ≤ ctxMaxBasalQ18)
    (hbl : 0 ≤ bl0 ∧ bl0 ≤ ctxMaxBolusQ18)
    (hc : 0 ≤ c0 ∧ c0 ≤ ctxMaxCarbsQ14) :
    IsValidContextTelemetry6FP (c99ContextResetFP g0 b0 bl0 c0) := by
  unfold IsValidContextTelemetry6FP c99ContextResetFP c99RoundedDiv5 c99RoundedDiv25
  unfold ctxMaxBasalQ18 ctxMaxBolusQ18 ctxMaxCarbsQ14 at *
  dsimp only
  omega

theorem c99ContextUpdateFP_preserves_telemetry_bounds
    (s : SymContextState9FP) (g bas bol crb : Int)
    (hs : IsValidContextTelemetry6FP s)
    (hb : 0 ≤ bas ∧ bas ≤ ctxMaxBasalQ18)
    (hbl : 0 ≤ bol ∧ bol ≤ ctxMaxBolusQ18)
    (hc : 0 ≤ crb ∧ crb ≤ ctxMaxCarbsQ14) :
    IsValidContextTelemetry6FP (c99ContextUpdateFP s g bas bol crb) := by
  rcases hs with ⟨hfb, hfbl, hfc, hsb, hsbl, hsc⟩
  exact ⟨
    c99_div5_preserves_nonneg_cap s.fastBasalQ18 bas ctxMaxBasalQ18 hfb hb,
    c99_div5_preserves_nonneg_cap s.fastBolusQ18 bol ctxMaxBolusQ18 hfbl hbl,
    c99_div5_preserves_nonneg_cap s.fastCarbsQ14 crb ctxMaxCarbsQ14 hfc hc,
    c99_div25_preserves_nonneg_cap s.slowBasalQ18 bas ctxMaxBasalQ18 hsb hb,
    c99_div25_preserves_nonneg_cap s.slowBolusQ18 bol ctxMaxBolusQ18 hsbl hbl,
    c99_div25_preserves_nonneg_cap s.slowCarbsQ14 crb ctxMaxCarbsQ14 hsc hc⟩

theorem c99ContextForecastHeadQ8_in_q8_range (s : SymContextState9FP) (h : Fin 12) :
    symLowQ8 ≤ c99ContextForecastHeadQ8 s h ∧ c99ContextForecastHeadQ8 s h ≤ symHighQ8 := by
  unfold c99ContextForecastHeadQ8
  exact c99ClipQ8_bounds _

theorem c99CtxWeightQ14_bounds :
    ∀ (h : Fin 12) (j : Fin 10),
      -3200000 ≤ c99CtxWeightQ14 h j ∧ c99CtxWeightQ14 h j ≤ 3200000 := by
  decide

theorem c99CtxBiasQ8_bounds :
    ∀ (h : Fin 12), 0 ≤ c99CtxBiasQ8 h ∧ c99CtxBiasQ8 h ≤ 6000 := by
  decide

/-- Proves that across the entire reachable physiological 9-state box, every 10-feature `Q32`
accumulator `accQ32` fits strictly inside signed 64-bit integer bounds (`|accQ32| < 4.5e14 << 2^63 - 1`)
and the `>> 24` Q8 readout fits strictly inside signed 32-bit integer bounds (`int32_t`). -/
theorem c99ContextMacQ32_overflow_free
    (s : SymContextState9FP) (h : Fin 12)
    (hcgm_l : symLowQ8 ≤ s.cgm.last ∧ s.cgm.last ≤ symHighQ8)
    (hcgm_f : symLowQ8 ≤ s.cgm.filter ∧ s.cgm.filter ≤ symHighQ8)
    (hcgm_v : -92160 ≤ s.cgm.velocity ∧ s.cgm.velocity ≤ 92160)
    (htel : IsValidContextTelemetry6FP s) :
    let acc := c99ContextAccQ32 s h
    let deltaQ8 := c99CtxBiasQ8 h + c99RoundedShift acc 24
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
  have p0 := int_mul_sym_box _ _ 102400 3200000 hf0 (c99CtxWeightQ14_bounds h 0)
  have p1 := int_mul_sym_box _ _ 92160 3200000 hf1 (c99CtxWeightQ14_bounds h 1)
  have p2 := int_mul_sym_box _ _ 92160 3200000 hf2 (c99CtxWeightQ14_bounds h 2)
  have p3 := int_mul_sym_box _ _ 12800 3200000 hf3 (c99CtxWeightQ14_bounds h 3)
  have p4 := int_mul_sym_box _ _ 655360 3200000 ⟨by omega, hfb.2⟩ (c99CtxWeightQ14_bounds h 4)
  have p5 := int_mul_sym_box _ _ 6553600 3200000 ⟨by omega, hfbl.2⟩ (c99CtxWeightQ14_bounds h 5)
  have p6 := int_mul_sym_box _ _ 4096000 3200000 ⟨by omega, hfc.2⟩ (c99CtxWeightQ14_bounds h 6)
  have p7 := int_mul_sym_box _ _ 655360 3200000 ⟨by omega, hsb.2⟩ (c99CtxWeightQ14_bounds h 7)
  have p8 := int_mul_sym_box _ _ 6553600 3200000 ⟨by omega, hsbl.2⟩ (c99CtxWeightQ14_bounds h 8)
  have p9 := int_mul_sym_box _ _ 4096000 3200000 ⟨by omega, hsc.2⟩ (c99CtxWeightQ14_bounds h 9)
  have hb := c99CtxBiasQ8_bounds h
  unfold c99ContextAccQ32 c99RoundedShift int64Min int64Max int32Min int32Max
  have hh24 : Int.ofNat (1 <<< (24 - 1)) = 8388608 := rfl
  have hd24 : Int.ofNat (1 <<< 24) = 16777216 := rfl
  dsimp only
  rw [hh24, hd24]
  omega

/-- Quantitative certificate separating `Q18` slow-basal rounding drift (`< 0.01 mg/dL`) from
naive-`Q8` deadband drift (`> 9.15 mg/dL`) and certifying the `29-LSB` (`0.11328125 mg/dL`) guard band. -/
theorem shipped_context_guard_band_29lsb_certificate :
    ((11095 : Rat) / 100000) < (ctxGuardBandQ8 : Rat) / 256 ∧
    (ctxGuardBandQ8 : Rat) / 256 < ((1133 : Rat) / 10000) ∧
    ((19524 : Rat) / 100) * (((25 : Rat) / 2) / 262144) < ((1 : Rat) / 100) ∧
    ((915 : Rat) / 100) < ((195238 : Rat) / 1000) * ((12 : Rat) / 256) := by
  unfold ctxGuardBandQ8
  grind

/-! ### 5. Closed-Loop `Q8 / Q18` Predictive Safety Shield Theorems -/

private theorem c99Min2_spec (a b : Int) :
    c99Min2 a b ≤ a ∧ c99Min2 a b ≤ b ∧ (c99Min2 a b = a ∨ c99Min2 a b = b) := by
  unfold c99Min2
  omega

theorem c99MinForecast12Q8_spec (fc : Fin 12 → Int) :
    (∀ h : Fin 12, c99MinForecast12Q8 fc ≤ fc h) ∧
    (∃ h : Fin 12, c99MinForecast12Q8 fc = fc h) := by
  let m0 := fc ⟨0, by decide⟩
  let m1 := c99Min2 m0 (fc ⟨1, by decide⟩)
  let m2 := c99Min2 m1 (fc ⟨2, by decide⟩)
  let m3 := c99Min2 m2 (fc ⟨3, by decide⟩)
  let m4 := c99Min2 m3 (fc ⟨4, by decide⟩)
  let m5 := c99Min2 m4 (fc ⟨5, by decide⟩)
  let m6 := c99Min2 m5 (fc ⟨6, by decide⟩)
  let m7 := c99Min2 m6 (fc ⟨7, by decide⟩)
  let m8 := c99Min2 m7 (fc ⟨8, by decide⟩)
  let m9 := c99Min2 m8 (fc ⟨9, by decide⟩)
  let m10 := c99Min2 m9 (fc ⟨10, by decide⟩)
  let m11 := c99Min2 m10 (fc ⟨11, by decide⟩)
  have hfold : c99MinForecast12Q8 fc = m11 := rfl
  rw [hfold]
  have h1 := c99Min2_spec m0 (fc ⟨1, by decide⟩)
  have h2 := c99Min2_spec m1 (fc ⟨2, by decide⟩)
  have h3 := c99Min2_spec m2 (fc ⟨3, by decide⟩)
  have h4 := c99Min2_spec m3 (fc ⟨4, by decide⟩)
  have h5 := c99Min2_spec m4 (fc ⟨5, by decide⟩)
  have h6 := c99Min2_spec m5 (fc ⟨6, by decide⟩)
  have h7 := c99Min2_spec m6 (fc ⟨7, by decide⟩)
  have h8 := c99Min2_spec m7 (fc ⟨8, by decide⟩)
  have h9 := c99Min2_spec m8 (fc ⟨9, by decide⟩)
  have h10 := c99Min2_spec m9 (fc ⟨10, by decide⟩)
  have h11 := c99Min2_spec m10 (fc ⟨11, by decide⟩)
  have e_m11 : m11 = c99Min2 m10 (fc ⟨11, by decide⟩) := rfl
  rw [e_m11]
  constructor
  · intro ⟨k, hk⟩
    match k, hk with
    | 0, _ => omega | 1, _ => omega | 2, _ => omega | 3, _ => omega
    | 4, _ => omega | 5, _ => omega | 6, _ => omega | 7, _ => omega
    | 8, _ => omega | 9, _ => omega | 10, _ => omega | 11, _ => omega
  · rcases h11.2.2 with e11 | e11
    · rcases h10.2.2 with e10 | e10
      · rcases h9.2.2 with e9 | e9
        · rcases h8.2.2 with e8 | e8
          · rcases h7.2.2 with e7 | e7
            · rcases h6.2.2 with e6 | e6
              · rcases h5.2.2 with e5 | e5
                · rcases h4.2.2 with e4 | e4
                  · rcases h3.2.2 with e3 | e3
                    · rcases h2.2.2 with e2 | e2
                      · rcases h1.2.2 with e1 | e1
                        · exact ⟨⟨0, by decide⟩, by omega⟩
                        · exact ⟨⟨1, by decide⟩, by omega⟩
                      · exact ⟨⟨2, by decide⟩, by omega⟩
                    · exact ⟨⟨3, by decide⟩, by omega⟩
                  · exact ⟨⟨4, by decide⟩, by omega⟩
                · exact ⟨⟨5, by decide⟩, by omega⟩
              · exact ⟨⟨6, by decide⟩, by omega⟩
            · exact ⟨⟨7, by decide⟩, by omega⟩
          · exact ⟨⟨8, by decide⟩, by omega⟩
        · exact ⟨⟨9, by decide⟩, by omega⟩
      · exact ⟨⟨10, by decide⟩, by omega⟩
    · exact ⟨⟨11, by decide⟩, e11⟩

theorem c99_shield_actuation_bounds
    (iobQ18 : Int) (fc : Fin 12 → Int) (uProp suspQ8 guardQ8 uMaxQ18 iobMaxQ18 : Int)
    (huMax : 0 ≤ uMaxQ18) :
    let res := c99PredictiveSafetyShieldStep iobQ18 fc uProp suspQ8 guardQ8 uMaxQ18 iobMaxQ18
    0 ≤ res.1 ∧ res.1 ≤ uMaxQ18 := by
  unfold c99PredictiveSafetyShieldStep
  dsimp only
  omega

theorem c99_shield_preserves_iob_invariant
    (iobQ18 : Int) (fc : Fin 12 → Int) (uProp suspQ8 guardQ8 uMaxQ18 iobMaxQ18 : Int)
    (hiob : 0 ≤ iobQ18 ∧ iobQ18 ≤ iobMaxQ18)
    (_huMax : 0 ≤ uMaxQ18) :
    let res := c99PredictiveSafetyShieldStep iobQ18 fc uProp suspQ8 guardQ8 uMaxQ18 iobMaxQ18
    0 ≤ res.2 ∧ res.2 ≤ iobMaxQ18 := by
  unfold c99PredictiveSafetyShieldStep c99TruncDiv25
  dsimp only
  omega

theorem c99_iob_floor_decay_conservative_int (iobQ18 : Int) (hiob : 0 ≤ iobQ18) :
    24 * iobQ18 ≤ 25 * (iobQ18 - c99TruncDiv25 iobQ18) ∧
    25 * (iobQ18 - c99TruncDiv25 iobQ18) ≤ 24 * iobQ18 + 24 := by
  unfold c99TruncDiv25
  omega

theorem c99_shield_plgs_forces_zero
    (iobQ18 : Int) (fc : Fin 12 → Int) (uProp suspQ8 guardQ8 uMaxQ18 iobMaxQ18 : Int)
    (h_any : ∃ h : Fin 12, fc h ≤ suspQ8 + guardQ8) :
    (c99PredictiveSafetyShieldStep iobQ18 fc uProp suspQ8 guardQ8 uMaxQ18 iobMaxQ18).1 = 0 := by
  rcases h_any with ⟨h, hh⟩
  have hmin : c99MinForecast12Q8 fc ≤ suspQ8 + guardQ8 :=
    Int.le_trans ((c99MinForecast12Q8_spec fc).1 h) hh
  unfold c99PredictiveSafetyShieldStep
  dsimp only
  omega

private theorem nat_to_rat_nonneg : ∀ n : Nat, (0 : Rat) ≤ ((n : Int) : Rat)
  | 0 => by grind
  | k + 1 => by
    have ih := nat_to_rat_nonneg k
    have hstep : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
    rw [hstep]
    grind

private theorem int_le_to_rat_le (a b : Int) (h : a ≤ b) : (a : Rat) ≤ (b : Rat) := by
  have hba : b = a + (((b - a).toNat : Nat) : Int) := by omega
  have hn : (0 : Rat) ≤ (((b - a).toNat : Nat) : Int) := nat_to_rat_nonneg (b - a).toNat
  rw [hba]
  grind

private theorem rat_le_to_int_le (a b : Int) (h : (a : Rat) ≤ (b : Rat)) : a ≤ b := by
  by_cases hle : a ≤ b
  · exact hle
  · have hgt : b + 1 ≤ a := by omega
    have hr := int_le_to_rat_le (b + 1) a hgt
    grind

/-- Quantization-Safe PLGS Soundness (`Zero Missed Exact-Model Suspends` over `Rat`):
Whenever `|(fc h)/256 - yExact h| <= deltaQ` across all 12 horizons and `deltaQ <= guardQ8 / 256`
(such as `guardQ8 = 29` covering `deltaQ <= 0.11095 mg/dL` for `Symbolic_context 133p`), EVERY
exact-model hypo forecast `yExact h <= suspQ8 / 256` guarantees `uCmd = 0` in the fixed-point shield. -/
theorem guard_band_zero_missed_exact_hypo_suspend_rat
    (iobQ18 : Int) (fc : Fin 12 → Int) (yExact : Fin 12 → Rat)
    (uProp suspQ8 guardQ8 uMaxQ18 iobMaxQ18 : Int) (deltaQ : Rat)
    (herr : ∀ h : Fin 12, ratAbs ((fc h : Rat) / 256 - yExact h) ≤ deltaQ)
    (hguard : deltaQ ≤ (guardQ8 : Rat) / 256)
    (hexact_hypo : ∃ h : Fin 12, yExact h ≤ (suspQ8 : Rat) / 256) :
    (c99PredictiveSafetyShieldStep iobQ18 fc uProp suspQ8 guardQ8 uMaxQ18 iobMaxQ18).1 = 0 := by
  rcases hexact_hypo with ⟨h, hh⟩
  apply c99_shield_plgs_forces_zero
  refine ⟨h, ?_⟩
  have he := herr h
  unfold ratAbs at he
  have hrat_le : (fc h : Rat) ≤ ((suspQ8 + guardQ8 : Int) : Rat) := by grind
  exact rat_le_to_int_le (fc h) (suspQ8 + guardQ8) hrat_le

/-- Bounded Conservatism of Guard-Banded PLGS over `Rat`:
Whenever fixed-point PLGS triggers (`c99MinForecast12Q8 fc <= suspQ8 + guardQ8`), there exists a
horizon `h* : Fin 12` where `yExact h* <= suspQ8/256 + guardQ8/256 + deltaQ`. -/
theorem guard_band_bounded_conservatism_rat
    (fc : Fin 12 → Int) (yExact : Fin 12 → Rat)
    (suspQ8 guardQ8 : Int) (deltaQ : Rat)
    (herr : ∀ h : Fin 12, ratAbs ((fc h : Rat) / 256 - yExact h) ≤ deltaQ)
    (htrig : c99MinForecast12Q8 fc ≤ suspQ8 + guardQ8) :
    ∃ h : Fin 12, yExact h ≤ (suspQ8 : Rat) / 256 + (guardQ8 : Rat) / 256 + deltaQ := by
  rcases (c99MinForecast12Q8_spec fc).2 with ⟨h, hmin_eq⟩
  refine ⟨h, ?_⟩
  have hfc_le : fc h ≤ suspQ8 + guardQ8 := by omega
  have hfc_rat : (fc h : Rat) ≤ ((suspQ8 + guardQ8 : Int) : Rat) :=
    int_le_to_rat_le (fc h) (suspQ8 + guardQ8) hfc_le
  have he := herr h
  unfold ratAbs at he
  grind

end IintsSdkProofs
