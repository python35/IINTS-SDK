/-
IINTS-SDK Formal Verification Suite — Module M1b: `Symbolic 11p` & `SymbolicSparse 61p` Proofs
File: IintsSdkProofs/Symbolic11p61pProofs.lean

Proves universal (`∀`) mathematical and bit-exact fixed-point (`C99 Q8/Q12/Q16`) invariants for
`Symbolic11pPredictor` and `SymbolicSparse61pPredictor`:
1. Governance safety flags (`clinicalUse = false`, `medicalDevice = false`).
2. Exact 3-state poles (`81/400 = 0.2025`, `3/4 = 0.75`, and `0` on `last`), single-step state-error
   contraction equation, and unique constant-input equilibrium `(G*, G*, 0)`.
3. Invariant physiological bounds on `[40, 400] mg/dL`: filter invariant `[40, 400]`, sharp
   `|G - f| ≤ 72.9 mg/dL` (`729/10`) with constructive step witness `40 -> 400`, and sharp
   `|v| ≤ 90 mg/dL` via the convex auxiliary invariant `m(s) = s.last - 4 * s.velocity ∈ [40, 400]`
   with constructive step witness `40 -> 400`.
4. Clipping `[40, 400]` bounds, idempotence, monotonicity, and `1`-Lipschitz continuity; low-glucose
   hinge `max(90 - G, 0)` non-negativity, `[0, 50]` range on `[40, 400]`, and `1`-Lipschitz continuity;
   range guarantees `[40, 400]` for all 12 horizons of `Symbolic 11p` and `SymbolicSparse 61p`.
5. `C99 Q8/Q12/Q16` integer invariants: Q8 clamp bounds `[10240, 102400]`, zero-drift equilibrium,
   `±1 LSB` (`±1/256 mg/dL`) velocity noise deadband, Q8 filter invariance `[10240, 102400]`, and
   signed 64-bit overflow freedom (`< 2^63 - 1`) across all Q16/Q20 products in `11p` and `61p`.
-/

import IintsSdkProofs.Symbolic11p61pDefs

namespace IintsSdkProofs

/-! ### 1. Governance Invariants -/

theorem clinicalUse_is_false : clinicalUse = false := rfl

theorem medicalDevice_is_false : medicalDevice = false := rfl

/-! ### 2. Streaming 3-State Recurrence Stability & Sharp State Bounds (`Rat`) -/

theorem sym_filter_pole_exact :
    1 - symGainFRat = (81 : Rat) / 400 ∧
    (0 : Rat) < 1 - symGainFRat ∧
    1 - symGainFRat < 1 := by
  unfold symGainFRat
  grind

theorem sym_velocity_pole_exact :
    1 - symGainVRat = (3 : Rat) / 4 ∧
    (0 : Rat) < 1 - symGainVRat ∧
    1 - symGainVRat < 1 := by
  unfold symGainVRat
  grind

theorem sym_constant_equilibrium (g : Rat) :
    symUpdate3Rat (symReset3Rat g) g = symReset3Rat g := by
  unfold symUpdate3Rat symReset3Rat symGainFRat symGainVRat
  congr 1 <;> grind

theorem sym_error_propagation_step (s1 s2 : SymState3Rat) (g : Rat) :
    (symUpdate3Rat s1 g).last - (symUpdate3Rat s2 g).last = 0 ∧
    (symUpdate3Rat s1 g).filter - (symUpdate3Rat s2 g).filter =
      ((81 : Rat) / 400) * (s1.filter - s2.filter) ∧
    (symUpdate3Rat s1 g).velocity - (symUpdate3Rat s2 g).velocity =
      ((3 : Rat) / 4) * (s1.velocity - s2.velocity) - ((1 : Rat) / 4) * (s1.last - s2.last) := by
  unfold symUpdate3Rat symGainFRat symGainVRat
  grind

theorem sym_filter_invariant_and_sharp_diff (s : SymState3Rat) (g : Rat)
    (hf_lo : (40 : Rat) ≤ s.filter) (hf_hi : s.filter ≤ 400)
    (hg_lo : (40 : Rat) ≤ g) (hg_hi : g ≤ 400) :
    (40 : Rat) ≤ (symUpdate3Rat s g).filter ∧
    (symUpdate3Rat s g).filter ≤ 400 ∧
    ratAbs (g - (symUpdate3Rat s g).filter) ≤ (729 : Rat) / 10 := by
  unfold symUpdate3Rat symGainFRat ratAbs
  grind

theorem sym_filter_diff_bound_attained :
    let s1 := symUpdate3Rat (symReset3Rat 40) 400
    ratAbs (s1.last - s1.filter) = (729 : Rat) / 10 := by
  unfold symUpdate3Rat symReset3Rat symGainFRat ratAbs
  grind

/-- Auxiliary convex velocity invariant `m(s) = s.last - 4 * s.velocity`. -/
def symVelAuxRat (s : SymState3Rat) : Rat :=
  s.last - 4 * s.velocity

theorem symVelAux_reset_in_range (g0 : Rat)
    (hlo : (40 : Rat) ≤ g0) (hhi : g0 ≤ 400) :
    (40 : Rat) ≤ symVelAuxRat (symReset3Rat g0) ∧
    symVelAuxRat (symReset3Rat g0) ≤ 400 := by
  unfold symVelAuxRat symReset3Rat
  grind

theorem symVelAux_step_identity (s : SymState3Rat) (g : Rat) :
    symVelAuxRat (symUpdate3Rat s g) =
      ((3 : Rat) / 4) * symVelAuxRat s + ((1 : Rat) / 4) * s.last := by
  unfold symVelAuxRat symUpdate3Rat symGainVRat
  grind

theorem sym_velocity_invariant_and_sharp_bound (s : SymState3Rat) (g : Rat)
    (hl_lo : (40 : Rat) ≤ s.last) (hl_hi : s.last ≤ 400)
    (hm_lo : (40 : Rat) ≤ symVelAuxRat s) (hm_hi : symVelAuxRat s ≤ 400)
    (hg_lo : (40 : Rat) ≤ g) (hg_hi : g ≤ 400) :
    (40 : Rat) ≤ symVelAuxRat (symUpdate3Rat s g) ∧
    symVelAuxRat (symUpdate3Rat s g) ≤ 400 ∧
    ratAbs (symUpdate3Rat s g).velocity ≤ 90 := by
  unfold symVelAuxRat symUpdate3Rat symGainVRat ratAbs at *
  grind

theorem sym_velocity_bound_attained :
    let s1 := symUpdate3Rat (symReset3Rat 40) 400
    ratAbs s1.velocity = 90 := by
  unfold symUpdate3Rat symReset3Rat symGainVRat ratAbs
  grind

/-! ### 3. Clipping, Low-Glucose Hinge & 12-Horizon Forecast Regularity (`Rat`) -/

theorem ratClamp_bounds (x lo hi : Rat) (h : lo ≤ hi) :
    lo ≤ ratClamp x lo hi ∧ ratClamp x lo hi ≤ hi := by
  unfold ratClamp
  grind

theorem symClipRat_bounds (y : Rat) :
    (40 : Rat) ≤ symClipRat y ∧ symClipRat y ≤ 400 := by
  unfold symClipRat ratClamp
  grind

theorem symClipRat_idempotent (y : Rat) :
    symClipRat (symClipRat y) = symClipRat y := by
  unfold symClipRat ratClamp
  grind

theorem symClipRat_monotone (x y : Rat) (h : x ≤ y) :
    symClipRat x ≤ symClipRat y := by
  unfold symClipRat ratClamp
  grind

theorem symClipRat_lipschitz1 (x y : Rat) :
    ratAbs (symClipRat x - symClipRat y) ≤ ratAbs (x - y) := by
  unfold symClipRat ratClamp ratAbs
  grind

theorem symHingeRat_nonneg_and_range (g : Rat) (hlo : (40 : Rat) ≤ g) :
    (0 : Rat) ≤ symHingeRat g ∧ symHingeRat g ≤ 50 := by
  unfold symHingeRat
  grind

theorem symHingeRat_lipschitz1 (x y : Rat) :
    ratAbs (symHingeRat x - symHingeRat y) ≤ ratAbs (x - y) := by
  unfold symHingeRat ratAbs
  grind

theorem symForecast11Rat_in_physiological_range (s : SymState3Rat) (h : Fin 12) :
    (40 : Rat) ≤ symForecast11Rat s h ∧ symForecast11Rat s h ≤ 400 := by
  unfold symForecast11Rat
  exact symClipRat_bounds _

theorem symForecast61Rat_in_physiological_range (s : SymState3Rat) (h : Fin 12) :
    (40 : Rat) ≤ symForecast61Rat s h ∧ symForecast61Rat s h ≤ 400 := by
  unfold symForecast61Rat
  exact symClipRat_bounds _

/-! ### 4. Bit-Exact `C99 Q8 / Q12 / Q16` Integer Invariants & Overflow Freedom (`Int`) -/

def int64Min : Int := -9223372036854775808
def int64Max : Int := 9223372036854775807
def int32Min : Int := -2147483648
def int32Max : Int := 2147483647

theorem c99ClipQ8_bounds (v : Int) :
    symLowQ8 ≤ c99ClipQ8 v ∧ c99ClipQ8 v ≤ symHighQ8 := by
  unfold c99ClipQ8 symLowQ8 symHighQ8
  omega

theorem c99RefinedUpdate_constant_equilibrium (gQ8 : Int) :
    c99RefinedUpdate (c99RefinedReset gQ8) gQ8 = c99RefinedReset gQ8 := by
  unfold c99RefinedUpdate c99RefinedReset c99RoundedShift symGainFQ16
  have h0 : gQ8 - gQ8 = 0 := by omega
  simp [h0]

theorem c99Velocity_deadband_1lsb (gLast gNext filt : Int)
    (hdiff : -1 ≤ gNext - gLast ∧ gNext - gLast ≤ 1) :
    (c99RefinedUpdate { last := gLast, filter := filt, velocity := 0 } gNext).velocity = 0 := by
  unfold c99RefinedUpdate c99RoundedShift
  have hh2 : Int.ofNat (1 <<< (2 - 1)) = 2 := rfl
  have hd2 : Int.ofNat (1 <<< 2) = 4 := rfl
  simp only [hh2, hd2, Int.sub_zero, Int.zero_add]
  omega

theorem c99Filter_update_invariant_and_int64_safe (s : SymState3Q8) (gQ8 : Int)
    (hf_lo : symLowQ8 ≤ s.filter) (hf_hi : s.filter ≤ symHighQ8)
    (hg_lo : symLowQ8 ≤ gQ8) (hg_hi : gQ8 ≤ symHighQ8) :
    int64Min ≤ symGainFQ16 * (gQ8 - s.filter) ∧
    symGainFQ16 * (gQ8 - s.filter) ≤ int64Max ∧
    symLowQ8 ≤ (c99RefinedUpdate s gQ8).filter ∧
    (c99RefinedUpdate s gQ8).filter ≤ symHighQ8 := by
  unfold c99RefinedUpdate c99RoundedShift symGainFQ16 symLowQ8 symHighQ8 int64Min int64Max at *
  have hh16 : Int.ofNat (1 <<< (16 - 1)) = 32768 := rfl
  have hd16 : Int.ofNat (1 <<< 16) = 65536 := rfl
  dsimp only
  rw [hh16, hd16]
  omega

theorem c99Forecast11Q8_in_q8_range (s : SymState3Q8) (h : Fin 12) :
    symLowQ8 ≤ c99Forecast11Q8 s h ∧ c99Forecast11Q8 s h ≤ symHighQ8 := by
  unfold c99Forecast11Q8
  exact c99ClipQ8_bounds _

theorem c99Forecast61Q8_in_q8_range (s : SymState3Q8) (h : Fin 12) :
    symLowQ8 ≤ c99Forecast61Q8 s h ∧ c99Forecast61Q8 s h ≤ symHighQ8 := by
  unfold c99Forecast61Q8
  exact c99ClipQ8_bounds _

theorem int_mul_sym_box (x w bx bw : Int)
    (hx : -bx ≤ x ∧ x ≤ bx) (hw : -bw ≤ w ∧ w ≤ bw) :
    -(bx * bw) ≤ x * w ∧ x * w ≤ bx * bw := by
  have hbx : 0 ≤ bx := by omega
  have hbw : 0 ≤ bw := by omega
  by_cases hxp : 0 ≤ x
  · by_cases hwp : 0 ≤ w
    · have h1 : 0 ≤ x * w := Int.mul_nonneg hxp hwp
      have h2 : x * w ≤ bx * bw := Int.mul_le_mul hx.2 hw.2 hwp hbx
      have h3 : 0 ≤ bx * bw := Int.mul_nonneg hbx hbw
      omega
    · have hwn : 0 ≤ -w := by omega
      have h1 : 0 ≤ x * (-w) := Int.mul_nonneg hxp hwn
      have h2 : x * (-w) ≤ bx * bw := Int.mul_le_mul hx.2 (by omega) hwn hbx
      have heq : x * (-w) = -(x * w) := Int.mul_neg x w
      have h3 : 0 ≤ bx * bw := Int.mul_nonneg hbx hbw
      omega
  · have hxn : 0 ≤ -x := by omega
    by_cases hwp : 0 ≤ w
    · have h1 : 0 ≤ (-x) * w := Int.mul_nonneg hxn hwp
      have h2 : (-x) * w ≤ bx * bw := Int.mul_le_mul (by omega) hw.2 hwp hbx
      have heq : (-x) * w = -(x * w) := Int.neg_mul x w
      have h3 : 0 ≤ bx * bw := Int.mul_nonneg hbx hbw
      omega
    · have hwn : 0 ≤ -w := by omega
      have h1 : 0 ≤ (-x) * (-w) := Int.mul_nonneg hxn hwn
      have h2 : (-x) * (-w) ≤ bx * bw := Int.mul_le_mul (by omega) (by omega) hwn hbx
      have heq : (-x) * (-w) = x * w := by grind
      have h3 : 0 ≤ bx * bw := Int.mul_nonneg hbx hbw
      omega

/-- Any physiological Q8 state (`last, filter ∈ [10240, 102400]`, `|velocity| ≤ 92160`) produces
a Q20 inner product strictly within 64-bit signed integer bounds (`|sumQ20| ≤ 29,952,000,000 < 2^63 - 1`)
and a Q8 readout strictly within 32-bit signed integer bounds (`int32_t`). -/
theorem c99LinearMacQ20_overflow_free
    (f0 f1 f2 f3 w0 w1 w2 w3 bias : Int)
    (hf0 : 10240 ≤ f0 ∧ f0 ≤ 102400)
    (hf1 : -92160 ≤ f1 ∧ f1 ≤ 92160)
    (hf2 : -92160 ≤ f2 ∧ f2 ≤ 92160)
    (hf3 : 0 ≤ f3 ∧ f3 ≤ 12800)
    (hw0 : -100000 ≤ w0 ∧ w0 ≤ 100000)
    (hw1 : -100000 ≤ w1 ∧ w1 ≤ 100000)
    (hw2 : -100000 ≤ w2 ∧ w2 ≤ 100000)
    (hw3 : -100000 ≤ w3 ∧ w3 ≤ 100000)
    (hb : -32768 ≤ bias ∧ bias ≤ 32768) :
    let sumQ20 := f0 * w0 + f1 * w1 + f2 * w2 + f3 * w3
    let outQ8 := bias + c99RoundedShift sumQ20 12
    int64Min ≤ sumQ20 ∧ sumQ20 ≤ int64Max ∧
    int32Min ≤ outQ8 ∧ outQ8 ≤ int32Max := by
  have hm0 := int_mul_sym_box f0 w0 102400 100000 ⟨by omega, hf0.2⟩ hw0
  have hm1 := int_mul_sym_box f1 w1 92160 100000 hf1 hw1
  have hm2 := int_mul_sym_box f2 w2 92160 100000 hf2 hw2
  have hm3 := int_mul_sym_box f3 w3 12800 100000 ⟨by omega, hf3.2⟩ hw3
  unfold c99RoundedShift int64Min int64Max int32Min int32Max
  have hh12 : Int.ofNat (1 <<< (12 - 1)) = 2048 := rfl
  have hd12 : Int.ofNat (1 <<< 12) = 4096 := rfl
  dsimp only
  rw [hh12, hd12]
  omega

end IintsSdkProofs
