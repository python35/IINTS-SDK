/-
IINTS-SDK Formal Verification Suite — Module M1a: Exact `Symbolic 11p` & `SymbolicSparse 61p` Definitions
File: IintsSdkProofs/Symbolic11p61pDefs.lean

Zero-dependency Lean 4 formalization of:
1. Exact rational (`Rat`) 3-state microdynamics recurrence (`gain_f = 319/400`, `gain_v = 1/4`),
   `[40, 400]` clipping, `max(90 - G, 0)` low-glucose hinge, and frozen lossless dyadic readouts
   for `Symbolic 11p` (`11` params, quadratic horizon basis `u = (h+1)/12`) and
   `SymbolicSparse 61p` (`61` params, 12 direct affine heads).
2. Bit-exact `C99 Q8/Q12/Q16` fixed-point integer implementation (`REF_GAIN = 52265`,
   `SCALE_Q8 = 256`, `SCALE_Q12 = 4096`, symmetric-half-away-from-zero `rounded_shift` and
   `rounded_divide_144`).

Scope notice: software/mathematical formalization for pre-clinical research (`clinicalUse = false`,
`medicalDevice = false`).
-/

namespace IintsSdkProofs

/-- Governance constants matching `src/iints/forecasting/models/symbolic_microdynamics.py`. -/
def clinicalUse : Bool := false
def medicalDevice : Bool := false

/-- Exact rational filter gain `319 / 400 = 0.7975` and velocity EMA gain `1 / 4 = 0.25`. -/
def symGainFRat : Rat := (319 : Rat) / 400
def symGainVRat : Rat := (1 : Rat) / 4

/-- Rational absolute value `|q|`. -/
def ratAbs (q : Rat) : Rat :=
  if q < 0 then -q else q

/-- Rational clamp `clamp(x, lo, hi)`. -/
def ratClamp (x lo hi : Rat) : Rat :=
  if x < lo then lo else if hi < x then hi else x

/-- Rational physiological output clamp `[40, 400] mg/dL`. -/
def symClipRat (y : Rat) : Rat :=
  ratClamp y 40 400

/-- Rational low-glucose hinge `max(90 - G, 0)`. -/
def symHingeRat (g : Rat) : Rat :=
  let low : Rat := 90 - g
  if (0 : Rat) < low then low else 0

/-- 3-scalar streaming microdynamics state `(last, filter, velocity)` over `Rat`. -/
structure SymState3Rat where
  last : Rat
  filter : Rat
  velocity : Rat
  deriving DecidableEq, Repr

/-- Segment-start / post-gap reset `(g0, g0, 0)`. -/
def symReset3Rat (g0 : Rat) : SymState3Rat :=
  { last := g0, filter := g0, velocity := 0 }

/-- One-step causal 3-state microdynamics update over `Rat`. -/
def symUpdate3Rat (s : SymState3Rat) (g : Rat) : SymState3Rat :=
  { last := g
    filter := s.filter + symGainFRat * (g - s.filter)
    velocity := s.velocity + symGainVRat * ((g - s.last) - s.velocity) }

/-- Multi-step streaming fold over a contiguous list of rational CGM observations. -/
def symStreamFromRat (s : SymState3Rat) : List Rat → SymState3Rat
  | [] => s
  | g :: gs => symStreamFromRat (symUpdate3Rat s g) gs

/-- 4-feature causal representation `phi(s) = [G, G - f, v, max(90 - G, 0)]`. -/
def symFeatures4Rat (s : SymState3Rat) (j : Fin 4) : Rat :=
  match j.val with
  | 0 => s.last
  | 1 => s.last - s.filter
  | 2 => s.velocity
  | _ => symHingeRat s.last

/-- Exact lossless IEEE-754 binary64 dyadic weights `W_11[2][4]` of `Symbolic 11p`. -/
def symWeight11Rat (h : Fin 2) (j : Fin 4) : Rat :=
  match h.val, j.val with
  | 0, 0 => ((-1762497263386851 : Rat) / 4503599627370496)
  | 0, 1 => ((6466470402472617 : Rat) / 281474976710656)
  | 0, 2 => ((-5202167168723755 : Rat) / 4503599627370496)
  | 0, 3 => ((554656815934575 : Rat) / 140737488355328)
  | 1, 0 => ((1880140211652013 : Rat) / 72057594037927936)
  | 1, 1 => ((-2497281182572063 : Rat) / 140737488355328)
  | 1, 2 => ((-1461963536289377 : Rat) / 1125899906842624)
  | 1, 3 => ((-3187899285690913 : Rat) / 2251799813685248)
  | _, _ => 0

/-- Exact lossless IEEE-754 binary64 dyadic biases `b_11[2]` of `Symbolic 11p`. -/
def symBias11Rat (h : Fin 2) : Rat :=
  match h.val with
  | 0 => ((991403879586193 : Rat) / 17592186044416)
  | 1 => ((-7861955578204607 : Rat) / 2251799813685248)
  | _ => 0

/-- Exact lossless IEEE-754 binary64 dyadic weights `W_61[12][4]` of `SymbolicSparse 61p`. -/
def symWeight61Rat (h : Fin 12) (j : Fin 4) : Rat :=
  match h.val, j.val with
  | 0, 0 => ((-6121383292498177 : Rat) / 288230376151711744)
  | 0, 1 => ((5161689771570963 : Rat) / 2251799813685248)
  | 0, 2 => ((7365406748728783 : Rat) / 576460752303423488)
  | 0, 3 => ((657871675998041 : Rat) / 4503599627370496)
  | 1, 0 => ((-3746615405222037 : Rat) / 72057594037927936)
  | 1, 1 => ((4266584795873901 : Rat) / 1125899906842624)
  | 1, 2 => ((-1791766826617129 : Rat) / 72057594037927936)
  | 1, 3 => ((3131036908161041 : Rat) / 9007199254740992)
  | 2, 0 => ((-12156236101191 : Rat) / 140737488355328)
  | 2, 1 => ((5574514685416445 : Rat) / 1125899906842624)
  | 2, 2 => ((-5678693918143491 : Rat) / 36028797018963968)
  | 2, 3 => ((2887379381708165 : Rat) / 4503599627370496)
  | 3, 0 => ((-8821316777883959 : Rat) / 72057594037927936)
  | 3, 1 => ((3269001381414301 : Rat) / 562949953421312)
  | 3, 2 => ((-3219606506859701 : Rat) / 9007199254740992)
  | 3, 3 => ((277182090294997 : Rat) / 281474976710656)
  | 4, 0 => ((-2850219788008109 : Rat) / 18014398509481984)
  | 4, 1 => ((7253660410505897 : Rat) / 1125899906842624)
  | 4, 2 => ((-5530044422527195 : Rat) / 9007199254740992)
  | 4, 3 => ((1525545001314737 : Rat) / 1125899906842624)
  | 5, 0 => ((-108535351512165 : Rat) / 562949953421312)
  | 5, 1 => ((973282593056319 : Rat) / 140737488355328)
  | 5, 2 => ((-1034781331003915 : Rat) / 1125899906842624)
  | 5, 3 => ((7688914378696711 : Rat) / 4503599627370496)
  | 6, 0 => ((-2030863250290683 : Rat) / 9007199254740992)
  | 6, 1 => ((8141969940107759 : Rat) / 1125899906842624)
  | 6, 2 => ((-5642705991990859 : Rat) / 4503599627370496)
  | 6, 3 => ((8993030457218007 : Rat) / 4503599627370496)
  | 7, 0 => ((-2310166394222403 : Rat) / 9007199254740992)
  | 7, 1 => ((8200239817336701 : Rat) / 1125899906842624)
  | 7, 2 => ((-3521062045590327 : Rat) / 2251799813685248)
  | 7, 3 => ((4949367926390879 : Rat) / 2251799813685248)
  | 8, 0 => ((-2572633028229363 : Rat) / 9007199254740992)
  | 8, 1 => ((7897451142968573 : Rat) / 1125899906842624)
  | 8, 2 => ((-8119267002438589 : Rat) / 4503599627370496)
  | 8, 3 => ((1307305154664145 : Rat) / 562949953421312)
  | 9, 0 => ((-5617986313324285 : Rat) / 18014398509481984)
  | 9, 1 => ((7430032155929261 : Rat) / 1125899906842624)
  | 9, 2 => ((-4465863769812431 : Rat) / 2251799813685248)
  | 9, 3 => ((667805283276491 : Rat) / 281474976710656)
  | 10, 0 => ((-6036247017576681 : Rat) / 18014398509481984)
  | 10, 1 => ((6889286305511587 : Rat) / 1125899906842624)
  | 10, 2 => ((-4752960165198059 : Rat) / 2251799813685248)
  | 10, 3 => ((1331895624426713 : Rat) / 562949953421312)
  | 11, 0 => ((-1602075237619261 : Rat) / 4503599627370496)
  | 11, 1 => ((6354739338552381 : Rat) / 1125899906842624)
  | 11, 2 => ((-2472273771520187 : Rat) / 1125899906842624)
  | 11, 3 => ((5202909989167591 : Rat) / 2251799813685248)
  | _, _ => 0

/-- Exact lossless IEEE-754 binary64 dyadic biases `b_61[12]` of `SymbolicSparse 61p`. -/
def symBias61Rat (h : Fin 12) : Rat :=
  match h.val with
  | 0 => ((216736327613603 : Rat) / 70368744177664)
  | 1 => ((8488421868686039 : Rat) / 1125899906842624)
  | 2 => ((7038491545903893 : Rat) / 562949953421312)
  | 3 => ((2490562833587203 : Rat) / 140737488355328)
  | 4 => ((6430868039802059 : Rat) / 281474976710656)
  | 5 => ((7829361902567367 : Rat) / 281474976710656)
  | 6 => ((4576849794495899 : Rat) / 140737488355328)
  | 7 => ((5208334884862511 : Rat) / 140737488355328)
  | 8 => ((2902227598340481 : Rat) / 70368744177664)
  | 9 => ((3172224009763997 : Rat) / 70368744177664)
  | 10 => ((853068047381681 : Rat) / 17592186044416)
  | 11 => ((3626113528051537 : Rat) / 70368744177664)
  | _ => 0

/-- Latent quadratic readouts `(A(s), B(s))` of `Symbolic 11p` over `Rat`. -/
def symLatent11Rat (s : SymState3Rat) (head : Fin 2) : Rat :=
  symBias11Rat head +
    symFeatures4Rat s 0 * symWeight11Rat head 0 +
    symFeatures4Rat s 1 * symWeight11Rat head 1 +
    symFeatures4Rat s 2 * symWeight11Rat head 2 +
    symFeatures4Rat s 3 * symWeight11Rat head 3

/-- Clipped 12-horizon forecast `y_hat_h(s)` for `Symbolic 11p` (`u = (h+1)/12`). -/
def symForecast11Rat (s : SymState3Rat) (h : Fin 12) : Rat :=
  let a := symLatent11Rat s 0
  let b := symLatent11Rat s 1
  let u : Rat := ((h.val + 1 : Nat) : Rat) / 12
  symClipRat (s.last + (a * u + b * (u * u)))

/-- Unclipped affine readout `delta_h(s)` for `SymbolicSparse 61p`. -/
def symReadout61Rat (s : SymState3Rat) (h : Fin 12) : Rat :=
  symBias61Rat h +
    symFeatures4Rat s 0 * symWeight61Rat h 0 +
    symFeatures4Rat s 1 * symWeight61Rat h 1 +
    symFeatures4Rat s 2 * symWeight61Rat h 2 +
    symFeatures4Rat s 3 * symWeight61Rat h 3

/-- Clipped 12-horizon forecast `y_hat_h(s)` for `SymbolicSparse 61p`. -/
def symForecast61Rat (s : SymState3Rat) (h : Fin 12) : Rat :=
  symClipRat (s.last + symReadout61Rat s h)

/-! ### Bit-Exact C99 `Q8 / Q12 / Q16` Fixed-Point Specification -/

def symScaleQ8 : Int := 256
def symScaleQ12 : Int := 4096
def symGainFQ16 : Int := 52265
def symLowQ8 : Int := 10240
def symHighQ8 : Int := 102400
def symHinge90Q8 : Int := 23040

/-- 12-byte C99 `int32_t` streaming state `(last, filter, velocity)` in Q8. -/
structure SymState3Q8 where
  last : Int
  filter : Int
  velocity : Int
  deriving DecidableEq, Repr

/-- Exact C99 symmetric-half-away-from-zero `rounded_shift(value, bits)` (`bits >= 1`). -/
def c99RoundedShift (value : Int) (bits : Nat) : Int :=
  let half : Int := Int.ofNat (1 <<< (bits - 1))
  let denom : Int := Int.ofNat (1 <<< bits)
  if value < 0 then
    -(((-value) + half) / denom)
  else
    (value + half) / denom

/-- Exact C99 symmetric-half-away-from-zero integer division by `144`. -/
def c99RoundedDivide144 (value : Int) : Int :=
  let mag : Nat := value.natAbs
  let rounded : Int := Int.ofNat ((mag + 72) / 144)
  if value < 0 then -rounded else rounded

/-- Exact C99 Q8 physiological output clamp `[10240, 102400]`. -/
def c99ClipQ8 (value : Int) : Int :=
  if value < symLowQ8 then symLowQ8 else if symHighQ8 < value then symHighQ8 else value

/-- Exact C99 `refined_reset(&state, glucose_q8)`. -/
def c99RefinedReset (gQ8 : Int) : SymState3Q8 :=
  { last := gQ8, filter := gQ8, velocity := 0 }

/-- Exact C99 `refined_update(&state, glucose_q8)`. -/
def c99RefinedUpdate (s : SymState3Q8) (gQ8 : Int) : SymState3Q8 :=
  let filtNext : Int := s.filter + c99RoundedShift (symGainFQ16 * (gQ8 - s.filter)) 16
  let velNext : Int := s.velocity + c99RoundedShift (gQ8 - s.last - s.velocity) 2
  { last := gQ8, filter := filtNext, velocity := velNext }

/-- Exact C99 4-feature vector in Q8. -/
def c99Features4Q8 (s : SymState3Q8) (j : Fin 4) : Int :=
  match j.val with
  | 0 => s.last
  | 1 => s.last - s.filter
  | 2 => s.velocity
  | _ =>
    let low : Int := symHinge90Q8 - s.last
    if 0 < low then low else 0

/-- Exact Q12 quadratic-basis weights `W_11_Q12[2][4]`. -/
def c99RefWeight11Q12 (h : Fin 2) (j : Fin 4) : Int :=
  match h.val, j.val with
  | 0, 0 => -1603
  | 0, 1 => 94100
  | 0, 2 => -4731
  | 0, 3 => 16143
  | 1, 0 => 107
  | 1, 1 => -72680
  | 1, 2 => -5319
  | 1, 3 => -5799
  | _, _ => 0

/-- Exact Q8 quadratic-basis biases `b_11_Q8[2]`. -/
def c99RefBias11Q8 (h : Fin 2) : Int :=
  match h.val with
  | 0 => 14427
  | 1 => -894
  | _ => 0

/-- Exact Q12 direct horizon weights `W_61_Q12[12][4]`. -/
def c99RefWeight61Q12 (h : Fin 12) (j : Fin 4) : Int :=
  match h.val, j.val with
  | 0, 0 => -87   | 0, 1 => 9389  | 0, 2 => 52    | 0, 3 => 598
  | 1, 0 => -213  | 1, 1 => 15522 | 1, 2 => -102  | 1, 3 => 1424
  | 2, 0 => -354  | 2, 1 => 20280 | 2, 2 => -646  | 2, 3 => 2626
  | 3, 0 => -501  | 3, 1 => 23785 | 3, 2 => -1464 | 3, 3 => 4034
  | 4, 0 => -648  | 4, 1 => 26389 | 4, 2 => -2515 | 4, 3 => 5550
  | 5, 0 => -790  | 5, 1 => 28326 | 5, 2 => -3765 | 5, 3 => 6993
  | 6, 0 => -924  | 6, 1 => 29620 | 6, 2 => -5132 | 6, 3 => 8179
  | 7, 0 => -1051 | 7, 1 => 29832 | 7, 2 => -6405 | 7, 3 => 9003
  | 8, 0 => -1170 | 8, 1 => 28731 | 8, 2 => -7384 | 8, 3 => 9512
  | 9, 0 => -1277 | 9, 1 => 27030 | 9, 2 => -8123 | 9, 3 => 9718
  | 10, 0 => -1372 | 10, 1 => 25063 | 10, 2 => -8646 | 10, 3 => 9691
  | 11, 0 => -1457 | 11, 1 => 23118 | 11, 2 => -8994 | 11, 3 => 9464
  | _, _ => 0

/-- Exact Q8 direct horizon biases `b_61_Q8[12]`. -/
def c99RefBias61Q8 (h : Fin 12) : Int :=
  match h.val with
  | 0 => 788   | 1 => 1930  | 2 => 3201  | 3 => 4530
  | 4 => 5849  | 5 => 7121  | 6 => 8325  | 7 => 9474
  | 8 => 10558 | 9 => 11540 | 10 => 12414 | 11 => 13192
  | _ => 0

/-- Exact C99 latent head `readout` for `Symbolic 11p`. -/
def c99Latent11Q8 (s : SymState3Q8) (head : Fin 2) : Int :=
  let sumQ20 : Int :=
    c99Features4Q8 s 0 * c99RefWeight11Q12 head 0 +
    c99Features4Q8 s 1 * c99RefWeight11Q12 head 1 +
    c99Features4Q8 s 2 * c99RefWeight11Q12 head 2 +
    c99Features4Q8 s 3 * c99RefWeight11Q12 head 3
  c99RefBias11Q8 head + c99RoundedShift sumQ20 12

/-- Exact C99 12-horizon forecast for `Symbolic 11p` in Q8. -/
def c99Forecast11Q8 (s : SymState3Q8) (h : Fin 12) : Int :=
  let a : Int := c99Latent11Q8 s 0
  let b : Int := c99Latent11Q8 s 1
  let h1 : Int := Int.ofNat (h.val + 1)
  let numerator : Int := (12 * h1) * a + (h1 * h1) * b
  let offset : Int := c99RoundedDivide144 numerator
  c99ClipQ8 (s.last + offset)

/-- Exact C99 direct head `readout` for `SymbolicSparse 61p` in Q8. -/
def c99Readout61Q8 (s : SymState3Q8) (h : Fin 12) : Int :=
  let sumQ20 : Int :=
    c99Features4Q8 s 0 * c99RefWeight61Q12 h 0 +
    c99Features4Q8 s 1 * c99RefWeight61Q12 h 1 +
    c99Features4Q8 s 2 * c99RefWeight61Q12 h 2 +
    c99Features4Q8 s 3 * c99RefWeight61Q12 h 3
  c99RefBias61Q8 h + c99RoundedShift sumQ20 12

/-- Exact C99 12-horizon forecast for `SymbolicSparse 61p` in Q8. -/
def c99Forecast61Q8 (s : SymState3Q8) (h : Fin 12) : Int :=
  c99ClipQ8 (s.last + c99Readout61Q8 s h)

end IintsSdkProofs
