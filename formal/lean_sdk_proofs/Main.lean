/-
IINTS-SDK Native Differential Verifier (`iints_sdk_lean_verifier`)
File: Main.lean

Executes line-oriented JSON differential verification queries over stdin/stdout against the exact
kernel-verified Lean 4 specifications in `IintsSdkProofs` (`Symbolic 11p`, `SymbolicSparse 61p`,
`trapezoidal_time_in_bands`, `project_ar2_schur_stable`, `classify_mece_equivalence_outcome`, and
`IndependentSupervisor`).
-/

import IintsSdkProofs.ScientificValidityAndPhysioShield

open IintsSdkProofs

def auditedSdkTheoremCountMain : Nat := 118

def parseNatChars : List Char → Nat → Option Nat
  | [], acc => some acc
  | c :: cs, acc =>
    if '0' ≤ c && c ≤ '9' then
      parseNatChars cs (acc * 10 + (c.toNat - '0'.toNat))
    else
      none

def parseIntStrict (s : String) : Option Int :=
  match s.toList with
  | [] => none
  | '-' :: [] => none
  | '-' :: cs => (parseNatChars cs 0).map (fun n => -(Int.ofNat n))
  | cs => (parseNatChars cs 0).map Int.ofNat

def parseRatPair (numStr denStr : String) : Option Rat := do
  let n ← parseIntStrict numStr
  let d ← parseIntStrict denStr
  if d == 0 then none else some ((n : Rat) / (d : Rat))

def parseRatPairs : List String → Option (List Rat)
  | [] => some []
  | _ :: [] => none
  | nStr :: dStr :: rest => do
    let q ← parseRatPair nStr dStr
    let qs ← parseRatPairs rest
    return q :: qs

def splitWhitespaceAux : List Char → List Char → List String → List String
  | [], [], acc => acc.reverse
  | [], cur, acc => (String.ofList cur.reverse :: acc).reverse
  | c :: cs, cur, acc =>
    if c == ' ' || c == '\t' || c == '\n' || c == '\r' then
      match cur with
      | [] => splitWhitespaceAux cs [] acc
      | _ => splitWhitespaceAux cs [] (String.ofList cur.reverse :: acc)
    else
      splitWhitespaceAux cs (c :: cur) acc

def tokenizeLine (s : String) : List String :=
  splitWhitespaceAux s.toList [] []

def joinIntsJson (xs : List Int) : String :=
  "[" ++ String.intercalate "," (xs.map toString) ++ "]"

def joinNatsJson (xs : List Nat) : String :=
  "[" ++ String.intercalate "," (xs.map toString) ++ "]"

def horizonIndices12 : List (Fin 12) :=
  [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩,
   ⟨4, by decide⟩, ⟨5, by decide⟩, ⟨6, by decide⟩, ⟨7, by decide⟩,
   ⟨8, by decide⟩, ⟨9, by decide⟩, ⟨10, by decide⟩, ⟨11, by decide⟩]

def mece6ToString : MeceCategory6 → String
  | .A1 => "A1"
  | .A2 => "A2"
  | .B1 => "B1"
  | .B2 => "B2"
  | .C1 => "C1"
  | .C2 => "C2"

def defaultSupervisorCfg : SupervisorThresholdsRat :=
  { hypoCutoff := 70
    severeHypo := 54
    hypoWarn := 70
    predHypo30 := 60
    trendStop := -2
    maxBolus := 15
    maxIob := 20 }

def evalCommand (tokens : List String) : Except String String := do
  match tokens with
  | ["info"] =>
    return s!"\{\"lean_version\":\"4.36.0\",\"package\":\"iints_sdk_proofs\",\"audited_theorems\":{auditedSdkTheoremCountMain},\"custom_axioms\":0,\"sorries\":0,\"clinical_use\":false,\"medical_device\":false}"
  | ["sym_q8_step", modelStr, resetStr, lastStr, filtStr, velStr, gStr] =>
    match parseIntStrict lastStr, parseIntStrict filtStr, parseIntStrict velStr, parseIntStrict gStr with
    | some lastQ, some filtQ, some velQ, some gQ =>
      let sNext : SymState3Q8 :=
        if resetStr == "1" || resetStr == "true" then
          c99RefinedReset gQ
        else
          c99RefinedUpdate { last := lastQ, filter := filtQ, velocity := velQ } gQ
      let outs : List Int ←
        match modelStr with
        | "11" => pure (horizonIndices12.map (c99Forecast11Q8 sNext))
        | "61" => pure (horizonIndices12.map (c99Forecast61Q8 sNext))
        | _ => throw s!"unknown Q8 model {modelStr}"
      return "{" ++
        "\"state\":" ++ joinIntsJson [sNext.last, sNext.filter, sNext.velocity] ++ "," ++
        "\"out\":" ++ joinIntsJson outs ++
        "}"
    | _, _, _, _ => throw "invalid integer arguments to sym_q8_step"
  | ["sym_rat_step", modelStr, resetStr, lastN, lastD, filtN, filtD, velN, velD, gN, gD] =>
    match parseRatPair lastN lastD, parseRatPair filtN filtD, parseRatPair velN velD, parseRatPair gN gD with
    | some lastR, some filtR, some velR, some gR =>
      let sNext : SymState3Rat :=
        if resetStr == "1" || resetStr == "true" then
          symReset3Rat gR
        else
          symUpdate3Rat { last := lastR, filter := filtR, velocity := velR } gR
      let outs : List Rat ←
        match modelStr with
        | "11" => pure (horizonIndices12.map (symForecast11Rat sNext))
        | "61" => pure (horizonIndices12.map (symForecast61Rat sNext))
        | _ => throw s!"unknown Rat model {modelStr}"
      let stRats := [sNext.last, sNext.filter, sNext.velocity]
      return "{" ++
        "\"state_num\":" ++ joinIntsJson (stRats.map (fun q => q.num)) ++ "," ++
        "\"state_den\":" ++ joinNatsJson (stRats.map (fun q => q.den)) ++ "," ++
        "\"out_num\":" ++ joinIntsJson (outs.map (fun q => q.num)) ++ "," ++
        "\"out_den\":" ++ joinNatsJson (outs.map (fun q => q.den)) ++
        "}"
    | _, _, _, _ => throw "invalid rational arguments to sym_rat_step"
  | ["trap_bands", g0N, g0D, g1N, g1D] =>
    match parseRatPair g0N g0D, parseRatPair g1N g1D with
    | some g0, some g1 =>
      let b0 := trapBandVLowRat g0 g1
      let b1 := trapBandLowRat g0 g1
      let b2 := trapBandTirRat g0 g1
      let b3 := trapBandHighRat g0 g1
      let b4 := trapBandVHighRat g0 g1
      let bs := [b0, b1, b2, b3, b4]
      let exactOne : Bool := decide (b0 + b1 + b2 + b3 + b4 = 1)
      return "{" ++
        "\"num\":" ++ joinIntsJson (bs.map (fun q => q.num)) ++ "," ++
        "\"den\":" ++ joinNatsJson (bs.map (fun q => q.den)) ++ "," ++
        s!"\"sum_exact_one\":{if exactOne then "true" else "false"}" ++
        "}"
    | _, _ => throw "invalid rational arguments to trap_bands"
  | ["mece6", dN, dD, loN, loD, hiN, hiD, delN, delD] =>
    match parseRatPair dN dD, parseRatPair loN loD, parseRatPair hiN hiD, parseRatPair delN delD with
    | some d, some lo, some hi, some del =>
      let cat := classifyMece6Rat d lo hi del
      return "{\"category\":\"" ++ mece6ToString cat ++ "\"}"
    | _, _, _, _ => throw "invalid rational arguments to mece6"
  | ["ar2_proj", rN, rD, mN, mD, marN, marD] =>
    match parseRatPair rN rD, parseRatPair mN mD, parseRatPair marN marD with
    | some rRaw, some mRaw, some mar =>
      let (r, m) := projectAr2SchurStableRat rRaw mRaw mar
      let a1 := 1 + r + m
      let a2 := -m
      let schurOk : Bool := decide (ratAbs a2 < 1 ∧ (0 : Rat) < 1 - a1 - a2 ∧ (0 : Rat) < 1 + a1 - a2)
      return "{" ++
        s!"\"r_num\":{r.num},\"r_den\":{r.den},\"m_num\":{m.num},\"m_den\":{m.den}," ++
        s!"\"schur_ok\":{if schurOk then "true" else "false"}" ++
        "}"
    | _, _, _ => throw "invalid rational arguments to ar2_proj"
  | ["supervisor", propN, propD, gN, gD, p30N, p30D, rateN, rateD, iobN, iobD] =>
    match parseRatPair propN propD, parseRatPair gN gD, parseRatPair p30N p30D,
          parseRatPair rateN rateD, parseRatPair iobN iobD with
    | some prop, some g, some p30, some rate, some iob =>
      let uApp := supervisorApproveRat defaultSupervisorCfg prop g p30 rate iob
      return s!"\{\"approved_num\":{uApp.num},\"approved_den\":{uApp.den}}"
    | _, _, _, _, _ => throw "invalid rational arguments to supervisor"
  | "sym_ctx_rat_step" :: resetStr :: rest =>
    match parseRatPairs rest with
    | some qs =>
      if qs.length != 13 then
        throw s!"sym_ctx_rat_step expects 13 rational pairs (9 state + 4 inputs), got {qs.length}"
      let arr := qs.toArray
      let sPrev : SymContextState9Rat :=
        { cgm := { last := arr.getD 0 0, filter := arr.getD 1 0, velocity := arr.getD 2 0 }
          fastBasal := arr.getD 3 0
          fastBolus := arr.getD 4 0
          fastCarbs := arr.getD 5 0
          slowBasal := arr.getD 6 0
          slowBolus := arr.getD 7 0
          slowCarbs := arr.getD 8 0 }
      let g := arr.getD 9 0
      let basal := arr.getD 10 0
      let bolus := arr.getD 11 0
      let carbs := arr.getD 12 0
      let sNext : SymContextState9Rat :=
        if resetStr == "1" || resetStr == "true" then
          symResetContext9Rat g basal bolus carbs
        else
          symUpdateContext9Rat sPrev g basal bolus carbs
      let outs : List Rat := horizonIndices12.map (symForecastContextRat sNext)
      let stRats : List Rat :=
        [sNext.cgm.last, sNext.cgm.filter, sNext.cgm.velocity,
         sNext.fastBasal, sNext.fastBolus, sNext.fastCarbs,
         sNext.slowBasal, sNext.slowBolus, sNext.slowCarbs]
      return "{" ++
        "\"state_num\":" ++ joinIntsJson (stRats.map (fun q => q.num)) ++ "," ++
        "\"state_den\":" ++ joinNatsJson (stRats.map (fun q => q.den)) ++ "," ++
        "\"out_num\":" ++ joinIntsJson (outs.map (fun q => q.num)) ++ "," ++
        "\"out_den\":" ++ joinNatsJson (outs.map (fun q => q.den)) ++
        "}"
    | none => throw "invalid rational pairs in sym_ctx_rat_step"
  | ["sym_ctx_fp_step", resetStr, lS, fS, vS, fbS, fblS, fcS, sbS, sblS, scS, gS, basS, bolS, crbS] =>
    match parseIntStrict lS, parseIntStrict fS, parseIntStrict vS,
          parseIntStrict fbS, parseIntStrict fblS, parseIntStrict fcS,
          parseIntStrict sbS, parseIntStrict sblS, parseIntStrict scS,
          parseIntStrict gS, parseIntStrict basS, parseIntStrict bolS, parseIntStrict crbS with
    | some lI, some fI, some vI, some fbI, some fblI, some fcI, some sbI, some sblI, some scI,
      some gI, some basI, some bolI, some crbI =>
      let sPrev : SymContextState9FP :=
        { cgm := { last := lI, filter := fI, velocity := vI }
          fastBasalQ18 := fbI, fastBolusQ18 := fblI, fastCarbsQ14 := fcI
          slowBasalQ18 := sbI, slowBolusQ18 := sblI, slowCarbsQ14 := scI }
      let sNext : SymContextState9FP :=
        if resetStr == "1" || resetStr == "true" then
          c99ContextResetFP gI basI bolI crbI
        else
          c99ContextUpdateFP sPrev gI basI bolI crbI
      let outs : List Int := horizonIndices12.map (c99ContextForecastHeadQ8 sNext)
      let stInts : List Int :=
        [sNext.cgm.last, sNext.cgm.filter, sNext.cgm.velocity,
         sNext.fastBasalQ18, sNext.fastBolusQ18, sNext.fastCarbsQ14,
         sNext.slowBasalQ18, sNext.slowBolusQ18, sNext.slowCarbsQ14]
      return "{\"state\":" ++ joinIntsJson stInts ++ ",\"out\":" ++ joinIntsJson outs ++ "}"
    | _, _, _, _, _, _, _, _, _, _, _, _, _ => throw "invalid integer args to sym_ctx_fp_step"
  | "shield_fp_step" :: iobS :: uPropS :: suspS :: gbS :: uMaxS :: iobMaxS :: fcStrs =>
    let parsedFc : Option (List Int) := fcStrs.mapM parseIntStrict
    match parseIntStrict iobS, parseIntStrict uPropS, parseIntStrict suspS,
          parseIntStrict gbS, parseIntStrict uMaxS, parseIntStrict iobMaxS, parsedFc with
    | some iobI, some uPropI, some suspI, some gbI, some uMaxI, some iobMaxI, some fcs =>
      if fcs.length != 12 then
        throw s!"shield_fp_step expects 12 forecast ints, got {fcs.length}"
      let arr := fcs.toArray
      let fcFn : Fin 12 → Int := fun h => arr.getD h.val 0
      let (uCmd, iobNext) := c99PredictiveSafetyShieldStep iobI fcFn uPropI suspI gbI uMaxI iobMaxI
      return s!"\{\"u_cmd\":{uCmd},\"iob_next\":{iobNext}}"
    | _, _, _, _, _, _, _ => throw "invalid integer args to shield_fp_step"
  | "physio_shield_step" :: s1S :: s2S :: gCurS :: velS :: uPropS :: suspS :: gbS :: uMaxS :: iobMaxS :: fcStrs =>
    let parsedFc : Option (List Int) := fcStrs.mapM parseIntStrict
    match parseIntStrict s1S, parseIntStrict s2S, parseIntStrict gCurS, parseIntStrict velS,
          parseIntStrict uPropS, parseIntStrict suspS, parseIntStrict gbS,
          parseIntStrict uMaxS, parseIntStrict iobMaxS, parsedFc with
    | some s1I, some s2I, some gCurI, some velI, some uPropI, some suspI, some gbI, some uMaxI, some iobMaxI, some fcs =>
      if fcs.length != 12 then
        throw s!"physio_shield_step expects 12 forecast ints, got {fcs.length}"
      let arr := fcs.toArray
      let fcFn : Fin 12 → Int := fun h => arr.getD h.val 0
      let (uCmd, s1Next, s2Next) := c99PhysioSafeShieldStep s1I s2I gCurI velI fcFn uPropI suspI gbI uMaxI iobMaxI
      return s!"\{\"u_cmd\":{uCmd},\"s1_next\":{s1Next},\"s2_next\":{s2Next},\"iob_next\":{s1Next + s2Next}}"
    | _, _, _, _, _, _, _, _, _, _ => throw "invalid integer args to physio_shield_step"
  | ["sym_ctx_causal_fp_step", resetStr, lS, fS, vS, fbS, fblS, fcS, sbS, sblS, scS, gS, basS, bolS, crbS] =>
    match parseIntStrict lS, parseIntStrict fS, parseIntStrict vS,
          parseIntStrict fbS, parseIntStrict fblS, parseIntStrict fcS,
          parseIntStrict sbS, parseIntStrict sblS, parseIntStrict scS,
          parseIntStrict gS, parseIntStrict basS, parseIntStrict bolS, parseIntStrict crbS with
    | some lI, some fI, some vI, some fbI, some fblI, some fcI, some sbI, some sblI, some scI,
      some gI, some basI, some bolI, some crbI =>
      let sPrev : SymContextState9FP :=
        { cgm := { last := lI, filter := fI, velocity := vI }
          fastBasalQ18 := fbI, fastBolusQ18 := fblI, fastCarbsQ14 := fcI
          slowBasalQ18 := sbI, slowBolusQ18 := sblI, slowCarbsQ14 := scI }
      let sNext : SymContextState9FP :=
        if resetStr == "1" || resetStr == "true" then
          c99ContextResetFP gI basI bolI crbI
        else
          c99ContextUpdateFP sPrev gI basI bolI crbI
      let outs : List Int := horizonIndices12.map (c99CausalMonoContextForecastHeadQ8 sNext)
      let stInts : List Int :=
        [sNext.cgm.last, sNext.cgm.filter, sNext.cgm.velocity,
         sNext.fastBasalQ18, sNext.fastBolusQ18, sNext.fastCarbsQ14,
         sNext.slowBasalQ18, sNext.slowBolusQ18, sNext.slowCarbsQ14]
      return "{\"state\":" ++ joinIntsJson stInts ++ ",\"out\":" ++ joinIntsJson outs ++ "}"
    | _, _, _, _, _, _, _, _, _, _, _, _, _ => throw "invalid integer args to sym_ctx_causal_fp_step"
  | _ => throw s!"unknown command: {String.intercalate " " tokens}"

partial def runBatchLoop (stdin stdout : IO.FS.Stream) : IO UInt32 := do
  let line ← stdin.getLine
  if line.isEmpty then
    return 0
  let toks := tokenizeLine line
  if toks.isEmpty then
    runBatchLoop stdin stdout
  else
    match evalCommand toks with
    | .ok res =>
      stdout.putStrLn res
      stdout.flush
      runBatchLoop stdin stdout
    | .error err =>
      stdout.putStrLn ("{\"error\":\"" ++ err ++ "\"}")
      stdout.flush
      return 1

def main (args : List String) : IO UInt32 := do
  let stdout ← IO.getStdout
  match args with
  | [] =>
    let stdin ← IO.getStdin
    runBatchLoop stdin stdout
  | _ =>
    match evalCommand args with
    | .ok res =>
      stdout.putStrLn res
      return 0
    | .error err =>
      stdout.putStrLn ("{\"error\":\"" ++ err ++ "\"}")
      return 1
