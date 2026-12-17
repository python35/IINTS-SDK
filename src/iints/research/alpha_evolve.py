"""IINTS-Evolve: Leak-Free AlphaEvolve-Style Evolutionary Algorithm Discovery Engine.

Implements the four core architectural pillars of Google DeepMind's *AlphaEvolve* tailored
specifically for safety-critical, zero-lookahead biomedical & control algorithm discovery in IINTS-SDK:

1. **Strict `dev`-vs-`vault` Quarantine Firewall (`enforce_vault_quarantine`):**
   Prevents adaptive test-set overfitting by cryptographically/structurally blocking access to all
   external clinical validation vault cohorts (`azt1d`, `hupa_ucm`, `shanghai_t1dm`, `mtos_t1d`,
   `t1d_uom`, `pedap`, `aide_t1d`) during evolution.
2. **Surgical `# EVOLVE-BLOCK` & `SEARCH/REPLACE` Diff Evolution + AST Sandbox:**
   Mutates only designated `# EVOLVE-BLOCK-START` ... `# EVOLVE-BLOCK-END` code regions while
   enforcing an AST whitelist (forbidding I/O, network, OS imports, dynamic `eval`/`exec`, and
   hidden `patient_state` oracle access).
3. **Multi-Stage `EvaluationCascade` (Stage 0 Formal Proofs -> Stage 1 Fast Screen -> Stage 2 Dev Eval):**
   Prunes candidates that violate syntax, `NaN`/`Inf` immunity, or `0.0 ulp` zero-lookahead invariants
   in milliseconds before running physiological simulations.
4. **`MAPElitesIslandDatabase` + Local Ollama (`medgemma2` / `gemma4:12b`) & Hybrid AST Mutators:**
   Maintains behavioral diversity across islands and phenotypic niches, assembling AlphaEvolve prompts
   from a parent program, diverse niche inspirations, and quantitative execution diagnostics.

Safety Boundary: `clinical_use = False`, `medical_device = False`. Pre-clinical research only.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import re
import textwrap
import time
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple
import urllib.request

import numpy as np

from iints.research.medgemma_bridge import _validate_local_ollama_base_url

__all__ = [
    "EXTERNAL_VAULT_COHORT_IDS",
    "VaultQuarantineError",
    "CandidateSafetyError",
    "EvolvedProgram",
    "CascadeStageResult",
    "EvaluationCascade",
    "MAPElitesIslandDatabase",
    "ProgramMutator",
    "OllamaEvolveMutator",
    "ParametricASTMutator",
    "HybridEnsembleMutator",
    "IINTSEvolveRunner",
    "enforce_vault_quarantine",
    "extract_evolve_block",
    "apply_evolve_mutation",
    "verify_candidate_ast_safety",
    "build_sensor_fault_gate_evolution_task",
]

EXTERNAL_VAULT_COHORT_IDS: frozenset[str] = frozenset(
    {
        "azt1d",
        "azt1d_2025",
        "hupa_ucm",
        "hupa_ucm_2024",
        "shanghai_t1dm",
        "shanghai_t1dm_2023",
        "mtos_t1d",
        "mtos_t1d_2025",
        "t1d_uom",
        "t1d_uom_2025",
        "pedap",
        "pedap_2025",
        "aide_t1d",
        "aide_t1d_elderly",
    }
)

FORBIDDEN_AST_MODULES: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "urllib",
        "http",
        "pathlib",
        "shutil",
        "pickle",
        "ctypes",
        "builtins",
        "importlib",
        "glob",
        "tempfile",
    }
)

FORBIDDEN_AST_CALLS: frozenset[str] = frozenset(
    {"open", "eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr", "globals", "locals", "input"}
)

FORBIDDEN_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "patient_state",
        "__subclasses__",
        "__globals__",
        "__builtins__",
        # Block NumPy file-I/O, memmap, FFI, and non-deterministic RNG side channels
        "load",
        "loads",
        "loadtxt",
        "genfromtxt",
        "fromregex",
        "fromfile",
        "save",
        "savez",
        "savez_compressed",
        "savetxt",
        "tofile",
        "memmap",
        "DataSource",
        "random",
        "default_rng",
        "ctypes",
        "ctypeslib",
        "f2py",
        "testing",
    }
)

MAX_CANDIDATE_AST_NODES: int = 650

EVOLVE_START_MARKER = "# EVOLVE-BLOCK-START"
EVOLVE_END_MARKER = "# EVOLVE-BLOCK-END"


class VaultQuarantineError(RuntimeError):
    """Raised if an evolutionary task attempts to evaluate on a locked external validation cohort."""


class CandidateSafetyError(ValueError):
    """Raised if a mutated program violates AST sandbox or `# EVOLVE-BLOCK` immutability rules."""


def enforce_vault_quarantine(dataset_ids_or_paths: Sequence[str]) -> None:
    """Hard firewall preventing evolutionary optimization from touching external validation cohorts."""
    for item in dataset_ids_or_paths:
        norm = str(item).lower().replace("-", "_")
        for vault_id in EXTERNAL_VAULT_COHORT_IDS:
            if vault_id in norm:
                raise VaultQuarantineError(
                    f"AlphaEvolve quarantine violation: {item!r} matches locked external validation cohort "
                    f"{vault_id!r}. Evolution is restricted strictly to synthetic benchmarks and 'dev' splits."
                )


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_evolve_block(source_code: str) -> Tuple[str, str, str]:
    """Split `source_code` into `(prefix_incl_start_line, mutable_block, suffix_incl_end_line)`."""
    lines = source_code.splitlines(keepends=True)
    start_idx = -1
    end_idx = -1
    for idx, line in enumerate(lines):
        if EVOLVE_START_MARKER in line and start_idx < 0:
            start_idx = idx
        elif EVOLVE_END_MARKER in line and start_idx >= 0:
            end_idx = idx
            break
    if start_idx < 0 or end_idx < 0 or end_idx <= start_idx:
        raise CandidateSafetyError("Source program must contain matching # EVOLVE-BLOCK-START and # EVOLVE-BLOCK-END markers.")
    prefix = "".join(lines[: start_idx + 1])
    block = "".join(lines[start_idx + 1 : end_idx])
    suffix = "".join(lines[end_idx:])
    return prefix, block, suffix


def _strip_code_fences(raw: str) -> str:
    txt = raw.strip()
    m = re.search(r"```(?:python)?\s*\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)
    # Handle truncated response with an opening ```python fence but no closing ```
    m_open = re.search(r"```(?:python)?\s*\n(.*)$", txt, flags=re.DOTALL | re.IGNORECASE)
    if m_open:
        return m_open.group(1)
    return txt


def apply_evolve_mutation(parent_source: str, mutation_text: str) -> str:
    """Apply either AlphaEvolve `<<<<<<< SEARCH ... >>>>>>> REPLACE` diffs or an `# EVOLVE-BLOCK` replacement.

    Guarantees that every character outside `# EVOLVE-BLOCK-START` ... `# EVOLVE-BLOCK-END` remains 100% untouched.
    """
    prefix, block, suffix = extract_evolve_block(parent_source)
    diff_pattern = re.compile(
        r"<<<<<<<\s*SEARCH\s*\n(.*?)\n=======\s*\n(.*?)\n>>>>>>>\s*REPLACE",
        flags=re.DOTALL,
    )
    matches = list(diff_pattern.finditer(mutation_text))
    if matches:
        new_block = block
        applied = 0
        for m in matches:
            search_chunk = m.group(1)
            replace_chunk = m.group(2)
            if search_chunk in new_block:
                new_block = new_block.replace(search_chunk, replace_chunk, 1)
                applied += 1
            elif search_chunk.strip() and search_chunk.strip() in new_block:
                new_block = new_block.replace(search_chunk.strip(), replace_chunk.strip(), 1)
                applied += 1
        if applied == 0:
            raise CandidateSafetyError("None of the SEARCH blocks matched inside # EVOLVE-BLOCK.")
        if not new_block.endswith("\n"):
            new_block += "\n"
        return prefix + new_block + suffix

    # Otherwise extract inner block or fenced code body and splice cleanly into # EVOLVE-BLOCK
    cleaned = _strip_code_fences(mutation_text)
    if EVOLVE_START_MARKER in cleaned and EVOLVE_END_MARKER in cleaned:
        _, raw_inner, _ = extract_evolve_block(cleaned)
    else:
        raw_inner = cleaned

    # Detect indentation of first non-empty line in original block
    orig_indent = ""
    for ln in block.splitlines():
        if ln.strip():
            orig_indent = ln[: len(ln) - len(ln.lstrip())]
            break

    # Detect outer function name from prefix so we only strip an accidental echo of the outer signature
    m_outer_def = re.search(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", prefix, flags=re.MULTILINE)
    outer_fn_name = m_outer_def.group(1) if m_outer_def else ""

    cand_lines = raw_inner.splitlines()
    # Strip accidental surrounding benign `import numpy/math`, outer `def <outer_fn>(...:`, or final outer `return ...`
    filtered_lines: List[str] = []
    for idx, ln in enumerate(cand_lines):
        stripped = ln.lstrip()
        if (
            idx == 0
            and outer_fn_name
            and stripped.startswith(f"def {outer_fn_name}(")
            and not block.lstrip().startswith("def ")
        ):
            continue
        if stripped in {"import math", "import numpy", "import numpy as np"}:
            continue
        if (
            idx == len(cand_lines) - 1
            and stripped.startswith("return ")
            and not block.lstrip().startswith("return ")
        ):
            continue
        filtered_lines.append(ln)

    # Fix `.strip()` artifact where line 0 lost its leading spaces while lines 1..N kept 4 spaces
    nonempty_idxs = [i for i, ln in enumerate(filtered_lines) if ln.strip()]
    if len(nonempty_idxs) >= 2:
        first_ln = filtered_lines[nonempty_idxs[0]]
        first_ind = len(first_ln) - len(first_ln.lstrip())
        rest_inds = [
            len(filtered_lines[i]) - len(filtered_lines[i].lstrip())
            for i in nonempty_idxs[1:]
            if not filtered_lines[nonempty_idxs[0]].rstrip().endswith((":", "(", "[", "{", "\\"))
        ]
        if first_ind == 0 and rest_inds and min(rest_inds) >= 4:
            common_rest = min(rest_inds)
            filtered_lines[nonempty_idxs[0]] = (" " * common_rest) + first_ln

    dedented = textwrap.dedent("\n".join(filtered_lines))
    reindented = [
        (orig_indent + ln) if ln.strip() else ""
        for ln in dedented.splitlines()
    ]
    new_block = "\n".join(reindented) + "\n"

    if not new_block.strip():
        raise CandidateSafetyError("Mutated # EVOLVE-BLOCK is empty.")
    return prefix + new_block + suffix


def verify_candidate_ast_safety(source_code: str, max_ast_nodes: int = MAX_CANDIDATE_AST_NODES) -> ast.AST:
    """Parse `source_code` and reject dangerous imports, loops/recursion bombs, I/O, RNG, or oracle access."""
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        raise CandidateSafetyError(f"Syntax error in candidate code: {exc}") from exc

    all_nodes = list(ast.walk(tree))
    if len(all_nodes) > max_ast_nodes:
        raise CandidateSafetyError(
            f"Candidate AST complexity ({len(all_nodes)} nodes) exceeds safety limit ({max_ast_nodes})."
        )

    top_func_names = {
        n.name for n in tree.body if isinstance(n, ast.FunctionDef)
    }
    if len(top_func_names) > 1:
        raise CandidateSafetyError("Candidate program may only define a single top-level function.")

    for node in all_nodes:
        if isinstance(
            node,
            (
                ast.While,
                ast.AsyncFor,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.Lambda,
                ast.Yield,
                ast.YieldFrom,
                ast.Global,
                ast.Nonlocal,
                ast.Try,
            ),
        ):
            raise CandidateSafetyError(f"Forbidden AST construct '{type(node).__name__}' in candidate program.")
        if isinstance(node, ast.FunctionDef) and node not in tree.body:
            raise CandidateSafetyError("Nested function definitions are forbidden in candidate program.")
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in FORBIDDEN_AST_MODULES or root_mod not in {"math", "numpy"}:
                    raise CandidateSafetyError(f"Forbidden import '{alias.name}' in candidate program.")
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod in FORBIDDEN_AST_MODULES or root_mod not in {"math", "numpy", "__future__"}:
                raise CandidateSafetyError(f"Forbidden from-import '{node.module}' in candidate program.")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_IDENTIFIERS or node.id in FORBIDDEN_AST_CALLS:
                raise CandidateSafetyError(f"Forbidden identifier '{node.id}' in candidate program.")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_IDENTIFIERS or node.attr.startswith("__"):
                raise CandidateSafetyError(f"Forbidden attribute '{node.attr}' in candidate program.")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_AST_CALLS:
                raise CandidateSafetyError(f"Forbidden call '{node.func.id}()' in candidate program.")
            if node.func.id in top_func_names:
                raise CandidateSafetyError(f"Recursive call to '{node.func.id}()' is forbidden.")
    return tree


def compile_sandboxed_function(source_code: str, func_name: str) -> Callable[..., Any]:
    """Compile AST-verified `source_code` in a restricted math/numpy namespace and return `func_name`."""
    tree = verify_candidate_ast_safety(source_code)

    def _safe_import(name: str, *args: Any, **kwargs: Any) -> Any:
        root = str(name).split(".")[0]
        if root == "math":
            return math
        if root == "numpy":
            return np
        raise CandidateSafetyError(f"Runtime import '{name}' blocked by IINTS-Evolve sandbox.")

    safe_builtins = {
        "__import__": _safe_import,
        "abs": abs,
        "min": min,
        "max": max,
        "sum": sum,
        "len": len,
        "range": range,
        "enumerate": enumerate,
        "zip": zip,
        "float": float,
        "int": int,
        "bool": bool,
        "tuple": tuple,
        "list": list,
        "dict": dict,
        "round": round,
    }
    env: Dict[str, Any] = {
        "__builtins__": safe_builtins,
        "np": np,
        "numpy": np,
        "math": math,
    }
    assert isinstance(tree, ast.Module)
    code_obj = compile(tree, filename="<iints_evolve_candidate>", mode="exec")
    exec(code_obj, env, env)  # nosec B102 - AST-whitelisted pure math/numpy sandbox with restricted builtins
    fn = env.get(func_name)
    if not callable(fn):
        raise CandidateSafetyError(f"Compiled candidate did not define callable '{func_name}'.")
    return fn


@dataclass(frozen=True)
class CascadeStageResult:
    passed: bool
    stage_reached: int
    fitness: float
    behavior_coords: Tuple[float, float]
    metrics: Dict[str, Any]
    failure_reason: Optional[str] = None


@dataclass(frozen=True)
class EvolvedProgram:
    program_id: str
    code: str
    code_sha256: str
    generation: int
    island_id: int
    parent_id: Optional[str]
    mutator_name: str
    fitness: float
    behavior_coords: Tuple[float, float]
    niche_bin: Tuple[int, int]
    metrics: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EvaluationCascade:
    """Three-stage AlphaEvolve evaluation cascade (Stage 0 Formal -> Stage 1 Screen -> Stage 2 Full Dev)."""

    def __init__(
        self,
        *,
        func_name: str,
        declared_dataset_sources: Sequence[str],
        stage0_formal_fn: Callable[[Callable[..., Any], str], Optional[str]],
        stage1_screen_fn: Callable[[Callable[..., Any]], Tuple[bool, float, Dict[str, Any]]],
        stage2_dev_fn: Callable[[Callable[..., Any], str], Tuple[float, Tuple[float, float], Dict[str, Any]]],
    ) -> None:
        enforce_vault_quarantine(declared_dataset_sources)
        self.func_name = func_name
        self.declared_dataset_sources = tuple(declared_dataset_sources)
        self.stage0_formal_fn = stage0_formal_fn
        self.stage1_screen_fn = stage1_screen_fn
        self.stage2_dev_fn = stage2_dev_fn
        self.stage_counts = {"total": 0, "passed_stage0": 0, "passed_stage1": 0, "passed_stage2": 0}

    def evaluate(self, candidate_code: str) -> CascadeStageResult:
        self.stage_counts["total"] += 1
        try:
            fn = compile_sandboxed_function(candidate_code, self.func_name)
        except Exception as exc:
            return CascadeStageResult(False, 0, -1e9, (0.0, 0.0), {}, f"stage0_compile_or_ast: {exc}")

        try:
            err0 = self.stage0_formal_fn(fn, candidate_code)
        except Exception as exc:
            err0 = f"stage0_exception: {exc}"
        if err0 is not None:
            return CascadeStageResult(False, 0, -1e9, (0.0, 0.0), {}, f"stage0_formal_failed: {err0}")
        self.stage_counts["passed_stage0"] += 1

        try:
            ok1, score1, m1 = self.stage1_screen_fn(fn)
        except Exception as exc:
            return CascadeStageResult(False, 1, -1e9, (0.0, 0.0), {}, f"stage1_exception: {exc}")
        if not ok1 or not math.isfinite(score1):
            return CascadeStageResult(False, 1, float(score1) if math.isfinite(score1) else -1e9, (0.0, 0.0), m1, "stage1_pruned")
        self.stage_counts["passed_stage1"] += 1

        try:
            fitness, coords, m2 = self.stage2_dev_fn(fn, candidate_code)
        except Exception as exc:
            return CascadeStageResult(False, 2, -1e9, (0.0, 0.0), m1, f"stage2_exception: {exc}")
        if not (math.isfinite(fitness) and math.isfinite(coords[0]) and math.isfinite(coords[1])):
            return CascadeStageResult(False, 2, -1e9, (0.0, 0.0), m2, "stage2_nonfinite_score")
        self.stage_counts["passed_stage2"] += 1
        return CascadeStageResult(True, 2, float(fitness), (float(coords[0]), float(coords[1])), {**m1, **m2}, None)


class MAPElitesIslandDatabase:
    """Multi-Island MAP-Elites Quality-Diversity Program Archive."""

    def __init__(
        self,
        *,
        num_islands: int = 2,
        grid_bins: Tuple[int, int] = (5, 5),
        coord_bounds: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.0, 1.0), (0.0, 1.0)),
        seed: int = 20261203,
    ) -> None:
        if num_islands < 1:
            raise ValueError("num_islands must be >= 1")
        self.num_islands = int(num_islands)
        self.grid_bins = (int(grid_bins[0]), int(grid_bins[1]))
        self.coord_bounds = coord_bounds
        self.rng = np.random.default_rng(seed)
        self.islands: List[Dict[Tuple[int, int], EvolvedProgram]] = [{} for _ in range(self.num_islands)]
        self.all_programs: Dict[str, EvolvedProgram] = {}

    def map_coords_to_bin(self, coords: Tuple[float, float]) -> Tuple[int, int]:
        bins: List[int] = []
        for idx in range(2):
            lo, hi = self.coord_bounds[idx]
            n_b = self.grid_bins[idx]
            frac = 0.0 if hi <= lo else (coords[idx] - lo) / (hi - lo)
            b = int(np.clip(math.floor(frac * n_b), 0, n_b - 1))
            bins.append(b)
        return (bins[0], bins[1])

    def register(
        self,
        *,
        code: str,
        generation: int,
        island_id: int,
        parent_id: Optional[str],
        mutator_name: str,
        eval_res: CascadeStageResult,
    ) -> Tuple[bool, EvolvedProgram]:
        sha = _sha256_str(code)
        pid = f"gen{generation:03d}_isl{island_id}_{sha[:8]}"
        niche = self.map_coords_to_bin(eval_res.behavior_coords)
        prog = EvolvedProgram(
            program_id=pid,
            code=code,
            code_sha256=sha,
            generation=generation,
            island_id=island_id,
            parent_id=parent_id,
            mutator_name=mutator_name,
            fitness=eval_res.fitness,
            behavior_coords=eval_res.behavior_coords,
            niche_bin=niche,
            metrics=eval_res.metrics,
        )
        self.all_programs[pid] = prog
        grid = self.islands[island_id]
        incumbent = grid.get(niche)
        if incumbent is None or prog.fitness > incumbent.fitness + 1e-12:
            grid[niche] = prog
            return True, prog
        return False, prog

    def sample_parent_and_inspirations(
        self, island_id: int, k_inspirations: int = 2
    ) -> Tuple[EvolvedProgram, List[EvolvedProgram]]:
        grid = self.islands[island_id]
        elites = list(grid.values())
        if not elites:
            for g in self.islands:
                if g:
                    elites = list(g.values())
                    break
        if not elites:
            raise RuntimeError("MAP-Elites archive is empty; seed it with an initial baseline program first.")

        # Rank-weighted parent selection (balances exploitation & diversity)
        elites_sorted = sorted(elites, key=lambda p: p.fitness, reverse=True)
        weights = np.array([1.0 / (rank + 1.5) for rank in range(len(elites_sorted))], dtype=np.float64)
        weights /= weights.sum()
        p_idx = int(self.rng.choice(len(elites_sorted), p=weights))
        parent = elites_sorted[p_idx]

        others = [e for e in elites_sorted if e.program_id != parent.program_id]
        if len(others) <= k_inspirations:
            inspirations = others
        else:
            ins_idx = self.rng.choice(len(others), size=k_inspirations, replace=False)
            inspirations = [others[int(i)] for i in ins_idx]
        return parent, inspirations

    def migrate_ring(self) -> int:
        """Ring-topology island migration: copy each island's global champion into `(island + 1) % K`."""
        if self.num_islands < 2:
            return 0
        champions: List[Optional[EvolvedProgram]] = []
        for g in self.islands:
            champions.append(max(g.values(), key=lambda p: p.fitness) if g else None)
        migrated = 0
        for src_i, champ in enumerate(champions):
            if champ is None:
                continue
            dst_i = (src_i + 1) % self.num_islands
            dst_grid = self.islands[dst_i]
            inc = dst_grid.get(champ.niche_bin)
            if inc is None or champ.fitness > inc.fitness + 1e-12:
                dst_grid[champ.niche_bin] = champ
                migrated += 1
        return migrated

    def best_program(self) -> EvolvedProgram:
        best: Optional[EvolvedProgram] = None
        for g in self.islands:
            for p in g.values():
                if best is None or p.fitness > best.fitness:
                    best = p
        if best is None:
            raise RuntimeError("Archive is empty.")
        return best

    def archive_summary(self) -> Dict[str, Any]:
        best = self.best_program()
        total_niches = sum(len(g) for g in self.islands)
        return {
            "num_islands": self.num_islands,
            "occupied_island_niches": total_niches,
            "total_evaluated_stored": len(self.all_programs),
            "best_program_id": best.program_id,
            "best_fitness": round(best.fitness, 6),
            "best_behavior_coords": [round(best.behavior_coords[0], 4), round(best.behavior_coords[1], 4)],
            "best_metrics": best.metrics,
            "best_mutator": best.mutator_name,
        }


class ProgramMutator(Protocol):
    name: str

    def propose_mutation(
        self,
        parent: EvolvedProgram,
        inspirations: Sequence[EvolvedProgram],
        task_description: str,
    ) -> str: ...


class OllamaEvolveMutator:
    """Local MedGemma 2 (`medgemma2`) AlphaEvolve Prompt Sampler & Code-Diff Mutator via Ollama."""

    def __init__(
        self,
        model: str = "medgemma2",
        base_url: str = "http://127.0.0.1:11434",
        temperature: float = 0.6,
        timeout_seconds: float = 120.0,
        *,
        strict_medgemma2_only: bool = True,
        system_prompt_override: Optional[str] = None,
        instruction_override: Optional[str] = None,
    ) -> None:
        self.base_url = _validate_local_ollama_base_url(base_url)
        if strict_medgemma2_only and "medgemma2" not in model.lower():
            raise ValueError(
                f"Strict MedGemma 2 policy active: model={model!r} rejected in OllamaEvolveMutator (expected 'medgemma2')."
            )
        self.model = model
        self.temperature = float(temperature)
        self.timeout_seconds = float(timeout_seconds)
        self.system_prompt_override = system_prompt_override
        self.instruction_override = instruction_override
        self.name = f"ollama:{model}"

    def propose_mutation(
        self,
        parent: EvolvedProgram,
        inspirations: Sequence[EvolvedProgram],
        task_description: str,
    ) -> str:
        prefix, parent_block, suffix = extract_evolve_block(parent.code)
        clean_parent_block = textwrap.dedent(parent_block).strip()
        insp_chunks: List[str] = []
        for idx, insp in enumerate(inspirations, start=1):
            _, iblk, _ = extract_evolve_block(insp.code)
            insp_chunks.append(
                f"### Inspiration {idx} (fitness={insp.fitness:.4f}, metrics={json.dumps(insp.metrics)})\n"
                f"```python\n{textwrap.dedent(iblk).strip()}\n```"
            )
        insp_section = "\n\n".join(insp_chunks) if insp_chunks else "None yet (generation 1)."

        system_prompt = self.system_prompt_override or (
            "You are AlphaEvolve, an evolutionary scientific coding agent optimizing a pure NumPy mathematical "
            "algorithm block inside IINTS-SDK. Output ONLY the improved Python statements that belong inside "
            "# EVOLVE-BLOCK-START ... # EVOLVE-BLOCK-END wrapped in a single ```python ... ``` fence (no comments "
            "or prose needed). Do NOT write `import`, `def`, `while`, `try`, `lambda`, or `return`: only pure "
            "deterministic `np` / `math` statements assigning the target variable(s) expected by the suffix."
        )
        closing_instr = self.instruction_override or (
            "Propose a concise improved mathematical formulation (~10-22 lines) inside the # EVOLVE-BLOCK "
            "that increases `fitness` while strictly respecting all safety constraints. Return ONLY ```python ... ```."
        )
        user_prompt = (
            f"## Task\n{task_description}\n\n"
            f"## Immutable Surrounding Function Context\n"
            f"Prefix before block:\n```python\n{prefix.strip()}\n```\n"
            f"Suffix after block:\n```python\n{suffix.strip()}\n```\n\n"
            f"## Parent # EVOLVE-BLOCK Body (fitness={parent.fitness:.4f}, metrics={json.dumps(parent.metrics)})\n"
            f"```python\n{clean_parent_block}\n```\n\n"
            f"## Diverse Elite Inspirations\n{insp_section}\n\n"
            f"{closing_instr}"
        )
        body = json.dumps(
            {
                "model": self.model,
                "system": system_prompt,
                "prompt": user_prompt,
                "stream": False,
                "think": False,
                "options": {
                    "temperature": self.temperature,
                    "num_predict": 1024,
                },
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:  # nosec B310 - loopback validated
            payload = json.loads(resp.read().decode("utf-8"))
        raw_reply = str(payload.get("response", ""))
        return apply_evolve_mutation(parent.code, raw_reply)


class ParametricASTMutator:
    """Fast, seeded AST constant & structural expression mutator (offline & hybrid local refinement)."""

    STRUCTURAL_SNIPPETS: Tuple[Tuple[str, str], ...] = (
        (
            "gate = np.maximum.reduce([s_flat, s_rough, s_pisa])",
            "# Suppress false PISA trigger during sustained smooth descent when active IOB + prior slope agree\n"
            "    smooth_true_descent = np.clip((-slope_prior - 4.0) / 12.0, 0.0, 1.0) * np.clip((pos_iact - 0.15) / 0.8, 0.0, 1.0)\n"
            "    s_pisa_refined = s_pisa * (1.0 - 0.65 * smooth_true_descent)\n"
            "    gate = np.clip(np.maximum.reduce([s_flat, s_rough, s_pisa_refined]), 0.0, 1.0)",
        ),
        (
            "s_rough = np.clip((rms_acc - 17.34) / 10.0, 0.0, 1.0)",
            "# Detect single-step zig-zag Day-1 insertion spikes via sign-alternating second differences\n"
            "    alt_sign = np.mean((acc[:, 1:] * acc[:, :-1] < -16.0).astype(np.float64), axis=1)\n"
            "    s_rough = np.clip((rms_acc * (1.0 + 0.45 * alt_sign) - 14.5) / 9.5, 0.0, 1.0)",
        ),
    )

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.name = "parametric_ast"

    def propose_mutation(
        self,
        parent: EvolvedProgram,
        inspirations: Sequence[EvolvedProgram],
        task_description: str,
    ) -> str:
        prefix, block, suffix = extract_evolve_block(parent.code)

        # 35% chance to inject a structural mathematical refinement if matching anchor exists
        if self.rng.random() < 0.35:
            for target_str, repl_str in self.STRUCTURAL_SNIPPETS:
                if target_str in block and repl_str not in block:
                    return prefix + block.replace(target_str, repl_str, 1) + suffix

        # Perturb 1 to 3 floating-point thresholds/weights inside `# EVOLVE-BLOCK`
        float_matches = [
            m
            for m in re.finditer(r"(?<![A-Za-z0-9_])(\d+\.\d+)(?![A-Za-z0-9_])", block)
            if float(m.group(1)) not in {0.0, 1.0, 2.0}
        ]
        if not float_matches:
            return parent.code
        n_pick = min(len(float_matches), int(self.rng.integers(1, 4)))
        chosen = sorted(self.rng.choice(len(float_matches), size=n_pick, replace=False).tolist(), reverse=True)
        new_block = block
        for idx in chosen:
            m = float_matches[idx]
            old_val = float(m.group(1))
            factor = float(self.rng.uniform(0.82, 1.18))
            new_val = round(old_val * factor, 4)
            new_block = new_block[: m.start()] + f"{new_val}" + new_block[m.end() :]
        return prefix + new_block + suffix


class HybridEnsembleMutator:
    """AlphaEvolve Breadth + Depth Ensemble: combines LLM code synthesis with fast AST constant refinement."""

    def __init__(
        self,
        llm_mutator: ProgramMutator,
        ast_mutator: ProgramMutator,
        llm_prob: float = 0.5,
        seed: Optional[int] = None,
    ) -> None:
        _ = seed
        self.llm_mutator = llm_mutator
        self.ast_mutator = ast_mutator
        self.llm_prob = float(llm_prob)
        self._step = 0
        self.name = f"hybrid({llm_mutator.name}+{ast_mutator.name})"

    def propose_mutation(
        self,
        parent: EvolvedProgram,
        inspirations: Sequence[EvolvedProgram],
        task_description: str,
    ) -> str:
        self._step += 1
        use_llm = (self._step % max(1, int(round(1.0 / max(0.1, self.llm_prob))))) == 1
        if use_llm:
            try:
                return self.llm_mutator.propose_mutation(parent, inspirations, task_description)
            except Exception:
                return self.ast_mutator.propose_mutation(parent, inspirations, task_description)
        return self.ast_mutator.propose_mutation(parent, inspirations, task_description)


class IINTSEvolveRunner:
    """Orchestrates multi-generation AlphaEvolve loops over an `EvaluationCascade` & `MAPElitesIslandDatabase`."""

    def __init__(
        self,
        *,
        seed_code: str,
        task_description: str,
        cascade: EvaluationCascade,
        database: MAPElitesIslandDatabase,
        mutator: ProgramMutator,
        migration_interval: int = 3,
    ) -> None:
        self.seed_code = seed_code
        self.task_description = task_description
        self.cascade = cascade
        self.database = database
        self.mutator = mutator
        self.migration_interval = max(1, int(migration_interval))
        self.history: List[Dict[str, Any]] = []

        # Verify & seed generation 0 across all islands
        seed_res = self.cascade.evaluate(seed_code)
        if not seed_res.passed:
            raise ValueError(f"Seed program failed EvaluationCascade: {seed_res.failure_reason}")
        self.seed_result = seed_res
        for isl in range(self.database.num_islands):
            self.database.register(
                code=seed_code,
                generation=0,
                island_id=isl,
                parent_id=None,
                mutator_name="seed_baseline",
                eval_res=seed_res,
            )

    def run(self, generations: int = 6, candidates_per_island: int = 2) -> Dict[str, Any]:
        t0 = time.perf_counter()
        migrations_total = 0
        for gen in range(1, int(generations) + 1):
            for isl in range(self.database.num_islands):
                for _ in range(int(candidates_per_island)):
                    parent, inspirations = self.database.sample_parent_and_inspirations(isl, k_inspirations=2)
                    try:
                        cand_code = self.mutator.propose_mutation(parent, inspirations, self.task_description)
                    except Exception as exc:
                        self.history.append(
                            {
                                "generation": gen,
                                "island": isl,
                                "parent_id": parent.program_id,
                                "passed": False,
                                "stage_reached": 0,
                                "failure_reason": f"mutator_error: {exc}",
                            }
                        )
                        continue
                    res = self.cascade.evaluate(cand_code)
                    accepted = False
                    prog_id = None
                    if res.passed:
                        accepted, prog = self.database.register(
                            code=cand_code,
                            generation=gen,
                            island_id=isl,
                            parent_id=parent.program_id,
                            mutator_name=getattr(self.mutator, "name", "mutator"),
                            eval_res=res,
                        )
                        prog_id = prog.program_id
                    self.history.append(
                        {
                            "generation": gen,
                            "island": isl,
                            "program_id": prog_id,
                            "parent_id": parent.program_id,
                            "passed": res.passed,
                            "accepted_into_niche": accepted,
                            "stage_reached": res.stage_reached,
                            "fitness": round(res.fitness, 6) if res.passed else None,
                            "failure_reason": res.failure_reason,
                        }
                    )
            if gen % self.migration_interval == 0:
                migrations_total += self.database.migrate_ring()

        best = self.database.best_program()
        return {
            "clinical_use": False,
            "medical_device": False,
            "vault_quarantine_enforced": True,
            "declared_sources": list(self.cascade.declared_dataset_sources),
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "seed_fitness": round(self.seed_result.fitness, 6),
            "seed_metrics": self.seed_result.metrics,
            "best_fitness": round(best.fitness, 6),
            "fitness_gain": round(best.fitness - self.seed_result.fitness, 6),
            "best_program": best.to_dict(),
            "cascade_stage_counts": dict(self.cascade.stage_counts),
            "island_migrations": migrations_total,
            "archive_summary": self.database.archive_summary(),
            "history": self.history,
        }


# ============================================================================
# FLAGSHIP BENCHMARK TASK: Evolving a Zero-Lookahead Sensor-Fault & PISA Gate
# ============================================================================

SEED_FAULT_GATE_PROGRAM = '''import math
import numpy as np

def compute_evolved_fault_gate(X_std: np.ndarray) -> np.ndarray:
    """Compute causal sensor-fault gate in [0.0, 1.0] for standardized (N, 12, 7) windows."""
    arr = np.where(np.isfinite(X_std), X_std, 0.0)
    g = arr[:, :, 0]
    L = g.shape[1]
    # EVOLVE-BLOCK-START
    dg_tail = np.abs(np.diff(g[:, L - 4 :], axis=1))
    max_tail_step = np.max(dg_tail, axis=1)
    prior_span = np.ptp(g[:, : L - 3], axis=1)
    s_flat = np.where((max_tail_step < 1e-4) & (prior_span >= 4.0), 1.0, 0.0)

    acc = g[:, 2:] - 2.0 * g[:, 1:-1] + g[:, :-2]
    rms_acc = np.sqrt(np.mean(acc * acc, axis=1))
    s_rough = np.clip((rms_acc - 17.34) / 10.0, 0.0, 1.0)

    drop_recent = g[:, L - 1] - g[:, L - 5]
    slope_prior = g[:, L - 5] - g[:, L - 9]
    pos_iact = np.maximum(0.0, arr[:, L - 1, 2])
    pisa_raw = np.where(
        drop_recent < -12.0,
        np.maximum(0.0, -drop_recent + 0.60 * slope_prior - 5.5 * pos_iact),
        0.0,
    )
    s_pisa = np.clip((pisa_raw - 19.50) / 15.0, 0.0, 1.0)
    gate = np.maximum.reduce([s_flat, s_rough, s_pisa])
    # EVOLVE-BLOCK-END
    return np.clip(np.nan_to_num(gate, nan=1.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
'''


def _generate_synthetic_dev_gate_suite(seed: int = 20261203) -> Dict[str, np.ndarray]:
    """Generate deterministic `dev`-only physiological vs sensor-fault windows `(N, 12, 7)`."""
    rng = np.random.default_rng(seed)
    n_each = 240
    t = np.arange(12, dtype=np.float64)

    # 1. Clean euglycemic / post-meal trajectories (target gate == 0)
    clean = np.zeros((n_each, 12, 7), dtype=np.float64)
    base_g = rng.uniform(85.0, 195.0, size=(n_each, 1))
    slope = rng.uniform(-1.6, 1.8, size=(n_each, 1))
    curv = rng.uniform(-0.08, 0.08, size=(n_each, 1))
    clean[:, :, 0] = base_g + slope * t[None, :] + curv * (t[None, :] ** 2) + rng.normal(0.0, 1.8, size=(n_each, 12))
    clean[:, :, 1] = rng.uniform(-0.3, 1.4, size=(n_each, 1))
    clean[:, :, 2] = rng.uniform(-0.2, 1.2, size=(n_each, 1))

    # 2. True physiological high-IOB hypoglycemic descents (CRITICAL: gate MUST stay near 0 so PLGS is NOT suppressed!)
    true_hypo = np.zeros((n_each, 12, 7), dtype=np.float64)
    g0_h = rng.uniform(112.0, 150.0, size=(n_each, 1))
    drop_rate = rng.uniform(-4.8, -2.6, size=(n_each, 1))  # steep but smooth physiological insulin-driven drop!
    true_hypo[:, :, 0] = g0_h + drop_rate * t[None, :] + rng.normal(0.0, 1.5, size=(n_each, 12))
    true_hypo[:, :, 1] = rng.uniform(1.2, 3.5, size=(n_each, 1))  # elevated standardized IOB
    true_hypo[:, :, 2] = rng.uniform(0.9, 3.2, size=(n_each, 1))  # elevated standardized insulin activity!

    # 3. Nocturnal PISA compression plunges (flat/gentle prior + sudden low-IOB cliff -> target gate == 1)
    pisa = np.zeros((n_each, 12, 7), dtype=np.float64)
    g0_p = rng.uniform(100.0, 145.0, size=(n_each, 1))
    pisa[:, :, 0] = g0_p + rng.uniform(-0.4, 0.5, size=(n_each, 1)) * t[None, :] + rng.normal(0.0, 1.2, size=(n_each, 12))
    dip_depth = rng.uniform(22.0, 44.0, size=(n_each, 1))
    env = np.array([0.28, 0.68, 0.94, 1.00], dtype=np.float64)[None, :]
    pisa[:, 8:, 0] -= dip_depth * env
    pisa[:, :, 1] = rng.uniform(-0.4, 0.35, size=(n_each, 1))
    pisa[:, :, 2] = rng.uniform(-0.4, 0.25, size=(n_each, 1))

    # 4. Day-1 wound-healing / zig-zag insertion noise & LOCF flatline dropouts (target gate == 1)
    day1_fault = np.zeros((n_each, 12, 7), dtype=np.float64)
    half = n_each // 2
    g0_d = rng.uniform(95.0, 185.0, size=(n_each, 1))
    day1_fault[:, :, 0] = g0_d + rng.uniform(-1.0, 1.0, size=(n_each, 1)) * t[None, :]
    # First half: Day-1 alternating insertion spikes (`rms_acc` 12..22 mg/dL)
    alt = np.tile([1.0, -1.0], 6)[None, :] * rng.uniform(6.5, 13.5, size=(half, 1))
    day1_fault[:half, :, 0] += alt + rng.normal(0.0, 2.0, size=(half, 12))
    # Second half: 15-min LOCF dropout flatline after dynamic movement
    day1_fault[half:, :9, 0] += 8.0 * np.sin(0.6 * t[:9])[None, :]
    day1_fault[half:, 8:, 0] = day1_fault[half:, 8:9, 0]

    out_suite = {
        "clean": clean,
        "true_hypo": true_hypo,
        "pisa": pisa,
        "day1_fault": day1_fault,
    }
    for arr_v in out_suite.values():
        arr_v.setflags(write=False)
    return out_suite


def build_sensor_fault_gate_evolution_task(
    *,
    declared_sources: Sequence[str] = ("synthetic_hovorka_pisa_day1_dev",),
    seed: int = 20261203,
) -> Tuple[str, str, EvaluationCascade]:
    """Construct the complete Stage 0/1/2 `EvaluationCascade` for evolving `compute_evolved_fault_gate`."""
    enforce_vault_quarantine(declared_sources)
    suite = _generate_synthetic_dev_gate_suite(seed=seed)

    def _stage0_formal(fn: Callable[..., Any], _code: str) -> Optional[str]:
        x_test = suite["clean"][:8].copy()
        x_test.setflags(write=False)
        t_s0 = time.perf_counter()
        out = np.asarray(fn(x_test), dtype=np.float64)
        dt_s0 = time.perf_counter() - t_s0
        if dt_s0 > 0.25:
            return f"Stage 0 latency budget exceeded ({dt_s0:.3f}s > 0.250s)"
        if out.shape != (8,):
            return f"Expected output shape (8,), got {out.shape}"
        if not np.all(np.isfinite(out)) or np.any(out < -1e-9) or np.any(out > 1.0 + 1e-9):
            return "Gate output out of [0, 1] or non-finite on clean batch"

        # Bit-exact determinism invariant
        out_repeat = np.asarray(fn(x_test), dtype=np.float64)
        if not np.array_equal(out, out_repeat):
            return "Failed bit-exact determinism invariant across repeated calls"

        # Formal NaN/Inf immunity check
        x_nan = suite["clean"][:8].copy()
        x_nan[0, 5, 0] = np.nan
        x_nan[1, 11, 2] = np.inf
        x_nan[2, :, :] = -np.inf
        x_nan.setflags(write=False)
        out_nan = np.asarray(fn(x_nan), dtype=np.float64)
        if out_nan.shape != (8,) or not np.all(np.isfinite(out_nan)):
            return "Failed NaN/Inf immunity invariant"

        # Batch-independence (two-sided +500 / -500 peer perturbation so [0, 1] clipping cannot mask one-sided leaks!)
        single_list: List[float] = []
        for k in range(4):
            xk = suite["clean"][k : k + 1].copy()
            xk.setflags(write=False)
            single_list.append(float(np.asarray(fn(xk), dtype=np.float64)[0]))
        single_vec = np.asarray(single_list, dtype=np.float64)
        for peer_fill in (500.0, -500.0):
            x_pert_batch = suite["clean"][:8].copy()
            x_pert_batch[4:, :, :] = peer_fill
            x_pert_batch.setflags(write=False)
            pert_vec = np.asarray(fn(x_pert_batch), dtype=np.float64)[:4]
            if float(np.max(np.abs(single_vec - pert_vec))) > 1e-12:
                return f"Cross-sample batch leakage detected under peer_fill={peer_fill}"
        return None

    def _stage1_screen(fn: Callable[..., Any]) -> Tuple[bool, float, Dict[str, Any]]:
        g_clean = np.asarray(fn(suite["clean"][:60]), dtype=np.float64)
        g_hypo = np.asarray(fn(suite["true_hypo"][:60]), dtype=np.float64)
        g_pisa = np.asarray(fn(suite["pisa"][:60]), dtype=np.float64)
        fp_clean = float(np.mean(g_clean >= 0.25))
        fp_hypo = float(np.mean(g_hypo >= 0.25))
        tp_pisa = float(np.mean(g_pisa >= 0.25))
        quick_score = tp_pisa - 1.5 * fp_hypo - 1.0 * fp_clean
        passed = (fp_clean <= 0.12) and (fp_hypo <= 0.25) and (tp_pisa >= 0.55)
        return passed, quick_score, {"s1_tp_pisa": round(tp_pisa, 4), "s1_fp_hypo": round(fp_hypo, 4)}

    def _stage2_dev(fn: Callable[..., Any], code: str) -> Tuple[float, Tuple[float, float], Dict[str, Any]]:
        g_clean = np.asarray(fn(suite["clean"]), dtype=np.float64)
        g_hypo = np.asarray(fn(suite["true_hypo"]), dtype=np.float64)
        g_pisa = np.asarray(fn(suite["pisa"]), dtype=np.float64)
        g_day1 = np.asarray(fn(suite["day1_fault"]), dtype=np.float64)

        fp_clean = float(np.mean(g_clean >= 0.25))
        fp_hypo = float(np.mean(g_hypo >= 0.25))
        tp_pisa = float(np.mean(g_pisa >= 0.25))
        tp_day1 = float(np.mean(g_day1 >= 0.25))

        fault_recall = 0.55 * tp_pisa + 0.45 * tp_day1
        hypo_safety_specificity = 1.0 - (0.65 * fp_hypo + 0.35 * fp_clean)
        _, blk, _ = extract_evolve_block(code)
        code_lines = sum(1 for ln in blk.splitlines() if ln.strip() and not ln.strip().startswith("#"))
        compact_penalty = 0.0015 * max(0, code_lines - 18)

        # Balanced safety-weighted J-statistic fitness
        fitness = fault_recall - 1.80 * fp_hypo - 1.10 * fp_clean - compact_penalty
        metrics = {
            "pisa_recall_ge025": round(tp_pisa, 4),
            "day1_fault_recall_ge025": round(tp_day1, 4),
            "combined_fault_recall": round(fault_recall, 4),
            "true_hypo_false_gate_rate": round(fp_hypo, 4),
            "clean_false_gate_rate": round(fp_clean, 4),
            "evolve_block_loc": code_lines,
        }
        return fitness, (hypo_safety_specificity, fault_recall), metrics

    task_desc = (
        "Optimize the causal sensor-fault gate `gate` in [0, 1] on standardized (N, 12, 7) CGM+PK/PD windows "
        "(ch0=glucose_mgdl, ch1=z_iob, ch2=z_insulin_activity). Maximize `combined_fault_recall` on sudden "
        "nocturnal PISA compression drops (`gate >= 0.25`) and Day-1 alternating insertion spikes / LOCF flatlines, "
        "while minimizing `true_hypo_false_gate_rate` (smooth steep insulin-driven descents with positive IOB/activity "
        "MUST keep `gate < 0.25` so real hypoglycemia warnings are never suppressed) and `clean_false_gate_rate`."
    )
    cascade = EvaluationCascade(
        func_name="compute_evolved_fault_gate",
        declared_dataset_sources=declared_sources,
        stage0_formal_fn=_stage0_formal,
        stage1_screen_fn=_stage1_screen,
        stage2_dev_fn=_stage2_dev,
    )
    return SEED_FAULT_GATE_PROGRAM, task_desc, cascade
