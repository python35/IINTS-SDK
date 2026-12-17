/-
IINTS-SDK Formal Verification Suite — Module M4: Glycemic Risk, Trapezoidal TIR, `AR(2)` & MECE Stats
File: IintsSdkProofs/GlycemicAndProtocolMath.lean

Formally verifies the mathematical, control-optimization, and statistical primitives of `IINTS-SDK`
(`src/iints/analysis/glycemic_math.py`, `src/iints/core/algorithms/mpc_qp.py`, and
`src/iints/research/statistics.py`):
1. Kovatchev point-risk non-negativity (`10 * f^2 >= 0`), strict hypoglycemic/hyperglycemic branch
   orthogonality (`r_low(f) * r_high(f) = 0`), and exact `LBGI + HBGI = BGRI` decomposition
   (`r_low(f) + r_high(f) = 10 * f^2`).
2. Continuous-time piecewise-linear `trapezoidal_time_in_bands` conservation theorem: for EVERY
   segment `[g0, g1]` (flat, rising, or falling), all 5 consensus glycemic band fractions
   (`<54`, `[54, 70)`, `[70, 180]`, `(180, 250]`, `>250`) lie in `[0, 1]` and sum to exact `1`
   (`100%` partition of unity).
3. Jury–Schur `AR(2)` stability-triangle projection (`project_ar2_schur_stable`): proves that for
   ALL raw `(reversion, momentum)` and safety margin `0 < eps < 1/2`, the projected `AR(2)` roots
   satisfy all three Jury–Schur unit-disc conditions (`|a_2| < 1`, `1 - a_1 - a_2 > 0`,
   `1 + a_1 - a_2 > 0`).
4. 1-D / Diagonal `BoxQP` projection variational inequality and global quadratic optimality on
   `[lo, hi]`, plus Winkler proper interval score non-negativity and interval-width lower bound.
5. ICH-E9 / Protocol v1.1 6-Category MECE equivalence & superiority partition (`A1, A2, B1, B2, C1, C2`):
   proves mutual exclusivity, joint exhaustiveness, `B1 -> |d| <= delta`, and `B2 -> ¬B1`
   (statistical non-significance never implies equivalence).
-/

import IintsSdkProofs.QuantileTcnAndMcu

namespace IintsSdkProofs

/-! ### 1. Kovatchev Risk Non-Negativity & Orthogonal `LBGI + HBGI = BGRI` Decomposition -/

def kovatchevLowRiskRat (f : Rat) : Rat :=
  let fl := ratMin 0 f
  10 * (fl * fl)

def kovatchevHighRiskRat (f : Rat) : Rat :=
  let fh := ratMax 0 f
  10 * (fh * fh)

def kovatchevTotalRiskRat (f : Rat) : Rat :=
  10 * (f * f)

theorem rat_sq_nonneg (x : Rat) : (0 : Rat) ≤ x * x := by
  by_cases hx : (0 : Rat) ≤ x
  · exact Rat.mul_nonneg hx hx
  · have hnx : (0 : Rat) ≤ -x := by grind
    have hmul : (0 : Rat) ≤ (-x) * (-x) := Rat.mul_nonneg hnx hnx
    grind

theorem kovatchev_risk_nonneg (f : Rat) :
    (0 : Rat) ≤ kovatchevLowRiskRat f ∧
    (0 : Rat) ≤ kovatchevHighRiskRat f ∧
    (0 : Rat) ≤ kovatchevTotalRiskRat f := by
  unfold kovatchevLowRiskRat kovatchevHighRiskRat kovatchevTotalRiskRat
  have h1 := rat_sq_nonneg (ratMin 0 f)
  have h2 := rat_sq_nonneg (ratMax 0 f)
  have h3 := rat_sq_nonneg f
  grind

theorem kovatchev_orthogonal_and_bgri_exact (f : Rat) :
    kovatchevLowRiskRat f * kovatchevHighRiskRat f = 0 ∧
    kovatchevLowRiskRat f + kovatchevHighRiskRat f = kovatchevTotalRiskRat f := by
  unfold kovatchevLowRiskRat kovatchevHighRiskRat kovatchevTotalRiskRat ratMin ratMax
  by_cases hf : f ≤ 0 <;> grind

/-! ### 2. Continuous-Time Piecewise-Linear `trapezoidal_time_in_bands` Partition of Unity -/

/-- Exact normalized crossing coordinate `clamp((thr - g0) / (g1 - g0), 0, 1)` on a sloped segment. -/
def segCrossCoordRat (g0 g1 thr : Rat) : Rat :=
  ratClamp ((thr - g0) / (g1 - g0)) 0 1

/-- Exact finite-band fraction `max(0, min(1, max(u_a, u_b)) - max(0, min(u_a, u_b)))` matching
`glycemic_math.py` lines 169–173 for bounded consensus bands `[lo, hi]`. -/
def slopedFiniteBandFracRat (g0 g1 lo hi : Rat) : Rat :=
  let dg := g1 - g0
  let uA := (lo - g0) / dg
  let uB := (hi - g0) / dg
  let uMin := ratMin uA uB
  let uMax := ratMax uA uB
  ratMax 0 (ratMin 1 uMax - ratMax 0 uMin)

def slopedLowerTailFracRat (g0 g1 hi : Rat) : Rat :=
  let dg := g1 - g0
  let uHi := (hi - g0) / dg
  if (0 : Rat) < dg then
    ratClamp uHi 0 1
  else
    1 - ratClamp uHi 0 1

def slopedUpperTailFracRat (g0 g1 lo : Rat) : Rat :=
  let dg := g1 - g0
  let uLo := (lo - g0) / dg
  if (0 : Rat) < dg then
    1 - ratClamp uLo 0 1
  else
    ratClamp uLo 0 1

/-- Consensus 5-band continuous-time fractions `(<54, [54,70), [70,180], (180,250], >250)` on `[g0, g1]`. -/
def trapBandVLowRat (g0 g1 : Rat) : Rat :=
  if g0 = g1 then (if g0 < 54 then 1 else 0) else slopedLowerTailFracRat g0 g1 54

def trapBandLowRat (g0 g1 : Rat) : Rat :=
  if g0 = g1 then (if (54 : Rat) ≤ g0 ∧ g0 < 70 then 1 else 0) else slopedFiniteBandFracRat g0 g1 54 70

def trapBandTirRat (g0 g1 : Rat) : Rat :=
  if g0 = g1 then (if (70 : Rat) ≤ g0 ∧ g0 ≤ 180 then 1 else 0) else slopedFiniteBandFracRat g0 g1 70 180

def trapBandHighRat (g0 g1 : Rat) : Rat :=
  if g0 = g1 then (if (180 : Rat) < g0 ∧ g0 ≤ 250 then 1 else 0) else slopedFiniteBandFracRat g0 g1 180 250

def trapBandVHighRat (g0 g1 : Rat) : Rat :=
  if g0 = g1 then (if (250 : Rat) < g0 then 1 else 0) else slopedUpperTailFracRat g0 g1 250

theorem rat_div_nonneg_of_pos (a b : Rat) (ha : (0 : Rat) ≤ a) (hb : (0 : Rat) < b) :
    (0 : Rat) ≤ a / b := by
  by_cases ha0 : a = 0
  · subst ha0
    have hz : (0 : Rat) / b = 0 := by grind
    grind
  · by_cases h : (0 : Rat) ≤ a / b
    · exact h
    · have hneg : (0 : Rat) ≤ (-(a / b)) * b := Rat.mul_nonneg (by grind) (by grind)
      have hid : (-(a / b)) * b = -a := by grind
      have hapos : (0 : Rat) < a := by grind
      grind

theorem clamp_interval_telescopes (uA uB : Rat) (h : uA ≤ uB) :
    ratMax 0 (ratMin 1 (ratMax uA uB) - ratMax 0 (ratMin uA uB)) =
      ratClamp uB 0 1 - ratClamp uA 0 1 ∧
    (0 : Rat) ≤ ratClamp uB 0 1 - ratClamp uA 0 1 ∧
    ratClamp uB 0 1 - ratClamp uA 0 1 ≤ 1 := by
  unfold ratClamp ratMin ratMax
  grind

theorem clamp_interval_telescopes_rev (uA uB : Rat) (h : uB ≤ uA) :
    ratMax 0 (ratMin 1 (ratMax uA uB) - ratMax 0 (ratMin uA uB)) =
      ratClamp uA 0 1 - ratClamp uB 0 1 ∧
    (0 : Rat) ≤ ratClamp uA 0 1 - ratClamp uB 0 1 ∧
    ratClamp uA 0 1 - ratClamp uB 0 1 ≤ 1 := by
  unfold ratClamp ratMin ratMax
  grind

theorem slopedFiniteBand_rising_telescopes (g0 g1 lo hi : Rat)
    (hrise : g0 < g1) (hlohi : lo ≤ hi) :
    slopedFiniteBandFracRat g0 g1 lo hi =
      segCrossCoordRat g0 g1 hi - segCrossCoordRat g0 g1 lo ∧
    (0 : Rat) ≤ slopedFiniteBandFracRat g0 g1 lo hi ∧
    slopedFiniteBandFracRat g0 g1 lo hi ≤ 1 := by
  have hdiff : ((hi - g0) / (g1 - g0)) - ((lo - g0) / (g1 - g0)) = (hi - lo) / (g1 - g0) := by
    grind
  have hnonneg : (0 : Rat) ≤ (hi - lo) / (g1 - g0) :=
    rat_div_nonneg_of_pos (hi - lo) (g1 - g0) (by grind) (by grind)
  have huA_le_uB : (lo - g0) / (g1 - g0) ≤ (hi - g0) / (g1 - g0) := by grind
  have htele := clamp_interval_telescopes ((lo - g0) / (g1 - g0)) ((hi - g0) / (g1 - g0)) huA_le_uB
  unfold slopedFiniteBandFracRat segCrossCoordRat
  dsimp only
  grind

theorem slopedFiniteBand_falling_telescopes (g0 g1 lo hi : Rat)
    (hfall : g1 < g0) (hlohi : lo ≤ hi) :
    slopedFiniteBandFracRat g0 g1 lo hi =
      segCrossCoordRat g0 g1 lo - segCrossCoordRat g0 g1 hi ∧
    (0 : Rat) ≤ slopedFiniteBandFracRat g0 g1 lo hi ∧
    slopedFiniteBandFracRat g0 g1 lo hi ≤ 1 := by
  have hdiff : ((lo - g0) / (g1 - g0)) - ((hi - g0) / (g1 - g0)) = (hi - lo) / (g0 - g1) := by
    grind
  have hnonneg : (0 : Rat) ≤ (hi - lo) / (g0 - g1) :=
    rat_div_nonneg_of_pos (hi - lo) (g0 - g1) (by grind) (by grind)
  have huB_le_uA : (hi - g0) / (g1 - g0) ≤ (lo - g0) / (g1 - g0) := by grind
  have htele := clamp_interval_telescopes_rev ((lo - g0) / (g1 - g0)) ((hi - g0) / (g1 - g0)) huB_le_uA
  unfold slopedFiniteBandFracRat segCrossCoordRat
  dsimp only
  grind

/-- Universal continuous-time Time-in-Range partition of unity:
on EVERY segment `[g0, g1]` (flat `g0 = g1`, rising `g0 < g1`, or falling `g1 < g0`), each of the
5 international consensus glycemic band fractions lies in `[0, 1]` and their sum equals `1` (`100%`). -/
theorem trapezoidal_time_in_bands_partition_of_unity (g0 g1 : Rat) :
    (0 : Rat) ≤ trapBandVLowRat g0 g1 ∧ trapBandVLowRat g0 g1 ≤ 1 ∧
    (0 : Rat) ≤ trapBandLowRat g0 g1 ∧ trapBandLowRat g0 g1 ≤ 1 ∧
    (0 : Rat) ≤ trapBandTirRat g0 g1 ∧ trapBandTirRat g0 g1 ≤ 1 ∧
    (0 : Rat) ≤ trapBandHighRat g0 g1 ∧ trapBandHighRat g0 g1 ≤ 1 ∧
    (0 : Rat) ≤ trapBandVHighRat g0 g1 ∧ trapBandVHighRat g0 g1 ≤ 1 ∧
    trapBandVLowRat g0 g1 + trapBandLowRat g0 g1 + trapBandTirRat g0 g1 +
      trapBandHighRat g0 g1 + trapBandVHighRat g0 g1 = 1 := by
  by_cases heq : g0 = g1
  · unfold trapBandVLowRat trapBandLowRat trapBandTirRat trapBandHighRat trapBandVHighRat
    simp [heq]
    grind
  · by_cases hrise : g0 < g1
    · have h1 := slopedFiniteBand_rising_telescopes g0 g1 54 70 hrise (by grind)
      have h2 := slopedFiniteBand_rising_telescopes g0 g1 70 180 hrise (by grind)
      have h3 := slopedFiniteBand_rising_telescopes g0 g1 180 250 hrise (by grind)
      have hc54 := ratClamp_bounds ((54 - g0) / (g1 - g0)) 0 1 (by grind)
      have hc250 := ratClamp_bounds ((250 - g0) / (g1 - g0)) 0 1 (by grind)
      have hdg : (0 : Rat) < g1 - g0 := by grind
      unfold trapBandVLowRat trapBandLowRat trapBandTirRat trapBandHighRat trapBandVHighRat
      unfold slopedLowerTailFracRat slopedUpperTailFracRat segCrossCoordRat at *
      simp [heq, hdg]
      grind
    · have hfall : g1 < g0 := by grind
      have h1 := slopedFiniteBand_falling_telescopes g0 g1 54 70 hfall (by grind)
      have h2 := slopedFiniteBand_falling_telescopes g0 g1 70 180 hfall (by grind)
      have h3 := slopedFiniteBand_falling_telescopes g0 g1 180 250 hfall (by grind)
      have hc54 := ratClamp_bounds ((54 - g0) / (g1 - g0)) 0 1 (by grind)
      have hc250 := ratClamp_bounds ((250 - g0) / (g1 - g0)) 0 1 (by grind)
      have hndg : ¬((0 : Rat) < g1 - g0) := by grind
      unfold trapBandVLowRat trapBandLowRat trapBandTirRat trapBandHighRat trapBandVHighRat
      unfold slopedLowerTailFracRat slopedUpperTailFracRat segCrossCoordRat at *
      simp [heq, hndg]
      grind

/-! ### 3. Jury–Schur `AR(2)` Stability Triangle Projection (`project_ar2_schur_stable`) -/

/-- Exact rational mirror of `glycemic_math.project_ar2_schur_stable`. -/
def projectAr2SchurStableRat (reversion momentum margin : Rat) : Rat × Rat :=
  let m : Rat := ratClamp momentum (-1 + margin) (1 - margin)
  let rMax : Rat := -margin
  let rMin : Rat := -2 * (1 + m) + margin
  let r : Rat := ratClamp reversion (ratMin rMin rMax) rMax
  (r, m)

/-- Universal Jury–Schur unit-disc theorem: for ANY raw `(reversion, momentum)` and any margin
`0 < margin < 1/2`, the projected difference-reversion `AR(2)` coefficients `a1 = 1 + r + m`,
`a2 = -m` strictly satisfy all three Jury–Schur stability triangle inequalities:
`|a2| < 1`, `1 - a1 - a2 > 0`, and `1 + a1 - a2 > 0`. -/
theorem projectAr2_satisfies_jury_schur_triangle (reversion momentum margin : Rat)
    (hm0 : (0 : Rat) < margin) (hm1 : margin < (1 : Rat) / 2) :
    let (r, m) := projectAr2SchurStableRat reversion momentum margin
    let a1 : Rat := 1 + r + m
    let a2 : Rat := -m
    ratAbs a2 < 1 ∧
    (0 : Rat) < 1 - a1 - a2 ∧
    (0 : Rat) < 1 + a1 - a2 := by
  unfold projectAr2SchurStableRat ratClamp ratMin ratAbs
  dsimp only
  grind

/-! ### 4. 1-D / Diagonal `BoxQP` Projection Optimality & Winkler Proper Interval Score -/

/-- For any unconstrained optimum `uUnc`, feasible box `[lo, hi]` (`lo <= hi`), and competing
feasible control `v ∈ [lo, hi]`, the clamped projection `uStar = ratClamp uUnc lo hi` satisfies
the convex variational inequality `0 <= (uStar - uUnc) * (v - uStar)` and strictly minimizes
quadratic control error `(v - uUnc)^2 >= (uStar - uUnc)^2`. -/
theorem boxQp_1d_projection_variational_and_optimal (uUnc lo hi v : Rat)
    (hbox : lo ≤ hi) (hv_lo : lo ≤ v) (hv_hi : v ≤ hi) :
    let uStar := ratClamp uUnc lo hi
    lo ≤ uStar ∧ uStar ≤ hi ∧
    (0 : Rat) ≤ (uStar - uUnc) * (v - uStar) ∧
    (uStar - uUnc) * (uStar - uUnc) ≤ (v - uUnc) * (v - uUnc) := by
  unfold ratClamp
  dsimp only
  by_cases h1 : uUnc < lo
  · simp [h1]
    have hmul : (0 : Rat) ≤ (lo - uUnc) * (v - lo) := Rat.mul_nonneg (by grind) (by grind)
    have hsq1 := rat_sq_nonneg (v - lo)
    grind
  · by_cases h2 : hi < uUnc
    · simp [h1, h2]
      have hmul : (0 : Rat) ≤ (uUnc - hi) * (hi - v) := Rat.mul_nonneg (by grind) (by grind)
      have hsq2 := rat_sq_nonneg (v - hi)
      grind
    · simp [h1, h2]
      have hsq3 := rat_sq_nonneg (v - uUnc)
      grind

/-- Exact rational mirror of `glycemic_math.winkler_interval_score`. -/
def winklerScoreRat (lo hi y alpha : Rat) : Rat :=
  let width := hi - lo
  let penLo := if y < lo then (2 / alpha) * (lo - y) else 0
  let penHi := if hi < y then (2 / alpha) * (y - hi) else 0
  width + penLo + penHi

theorem winklerScore_lower_bounded_by_width (lo hi y alpha : Rat)
    (hlohi : lo ≤ hi) (ha0 : (0 : Rat) < alpha) :
    hi - lo ≤ winklerScoreRat lo hi y alpha ∧
    (0 : Rat) ≤ winklerScoreRat lo hi y alpha ∧
    (lo ≤ y ∧ y ≤ hi → winklerScoreRat lo hi y alpha = hi - lo) := by
  unfold winklerScoreRat
  have h2a : (0 : Rat) ≤ 2 / alpha := rat_div_nonneg_of_pos 2 alpha (by grind) ha0
  by_cases hyl : y < lo
  · have hp : (0 : Rat) ≤ (2 / alpha) * (lo - y) := Rat.mul_nonneg h2a (by grind)
    grind
  · by_cases hyh : hi < y
    · have hp : (0 : Rat) ≤ (2 / alpha) * (y - hi) := Rat.mul_nonneg h2a (by grind)
      grind
    · grind

/-! ### 5. ICH-E9 / Protocol v1.1 6-Category MECE Equivalence & Superiority Partition -/

inductive MeceCategory6 where
  | A1  -- Superior beyond margin (`hi < 0 ∧ d <= -delta`)
  | A2  -- Statistically better within margin (`hi < 0 ∧ -delta < d`)
  | B1  -- Practically equivalent within margin (`lo <= 0 <= hi ∧ -delta <= lo ∧ hi <= delta`)
  | B2  -- Inconclusive / non-significant (`lo <= 0 <= hi ∧ (lo < -delta ∨ delta < hi)`)
  | C1  -- Statistically worse within margin (`0 < lo ∧ d < delta`)
  | C2  -- Inferior beyond margin (`0 < lo ∧ delta <= d`)
  deriving DecidableEq, Repr

/-- Exact rational mirror of `iints.research.statistics.classify_mece_equivalence_outcome`. -/
def classifyMece6Rat (d lo hi delta : Rat) : MeceCategory6 :=
  if hi < 0 then
    if d ≤ -delta then .A1 else .A2
  else if 0 < lo then
    if delta ≤ d then .C2 else .C1
  else
    if -delta ≤ lo ∧ hi ≤ delta then .B1 else .B2

def predA1 (d _lo hi delta : Rat) : Bool := decide (hi < 0 ∧ d ≤ -delta)
def predA2 (d _lo hi delta : Rat) : Bool := decide (hi < 0 ∧ -delta < d)
def predB1 (_d lo hi delta : Rat) : Bool := decide (lo ≤ 0 ∧ 0 ≤ hi ∧ -delta ≤ lo ∧ hi ≤ delta)
def predB2 (_d lo hi delta : Rat) : Bool := decide (lo ≤ 0 ∧ 0 ≤ hi ∧ (lo < -delta ∨ delta < hi))
def predC1 (d lo _hi delta : Rat) : Bool := decide (0 < lo ∧ d < delta)
def predC2 (d lo _hi delta : Rat) : Bool := decide (0 < lo ∧ delta ≤ d)

def boolToNat01 (b : Bool) : Nat := if b then 1 else 0

/-- Universal MECE partition theorem: for EVERY confidence interval `lo <= d <= hi` and margin
`delta > 0`, the 6 predicates `{A1, A2, B1, B2, C1, C2}` are mutually exclusive and jointly
exhaustive (exact indicator sum `= 1`). -/
theorem mece6_mutually_exclusive_and_exhaustive (d lo hi delta : Rat)
    (hlod : lo ≤ d) (hdhi : d ≤ hi) (hdelta : (0 : Rat) < delta) :
    boolToNat01 (predA1 d lo hi delta) +
    boolToNat01 (predA2 d lo hi delta) +
    boolToNat01 (predB1 d lo hi delta) +
    boolToNat01 (predB2 d lo hi delta) +
    boolToNat01 (predC1 d lo hi delta) +
    boolToNat01 (predC2 d lo hi delta) = 1 := by
  unfold predA1 predA2 predB1 predB2 predC1 predC2 boolToNat01
  grind

/-- Exact equivalence characterization: `classifyMece6Rat` outputs `B1` iff the entire CI lies
inside `[-delta, +delta]` while containing `0`, guaranteeing `|d| <= delta`. -/
theorem mece6_B1_characterization_and_point_bound (d lo hi delta : Rat)
    (hlod : lo ≤ d) (hdhi : d ≤ hi) (_hdelta : (0 : Rat) < delta) :
    (classifyMece6Rat d lo hi delta = .B1 ↔
      (lo ≤ 0 ∧ 0 ≤ hi ∧ -delta ≤ lo ∧ hi ≤ delta)) ∧
    (classifyMece6Rat d lo hi delta = .B1 → ratAbs d ≤ delta) := by
  unfold classifyMece6Rat ratAbs
  grind

/-- ICH-E9 / Protocol v1.1 non-equivalence safeguard: an inconclusive non-significant result (`B2`,
where `0 ∈ [lo, hi]`) NEVER satisfies equivalence (`B1`), and strictly violates the equivalence box
`[-delta, +delta]`. -/
theorem mece6_B2_never_implies_equivalence (d lo hi delta : Rat)
    (_hlod : lo ≤ d) (_hdhi : d ≤ hi) (_hdelta : (0 : Rat) < delta) :
    classifyMece6Rat d lo hi delta = .B2 →
      classifyMece6Rat d lo hi delta ≠ .B1 ∧ (lo < -delta ∨ delta < hi) := by
  unfold classifyMece6Rat
  grind

end IintsSdkProofs
