"""Retrieve, SHA-256-verify, and summarize OhioT1DM scientific campaign jobs from `jetson-orin-01`.

Usage (from repository root):
    python scripts/retrieve_and_analyze_jetson_campaign.py
    python scripts/retrieve_and_analyze_jetson_campaign.py --offline-only

Security & Integrity Guarantees:
- Uses only the registered `ComputeNodeClient` (`ssh` / `http` / `local`), never bypassing Tailscale/SSH auth.
- Extracts downloaded tarballs into a temporary quarantine directory, verifies `spec_sha256` and every file's
  SHA-256 in `artifact_manifest.json`, and only promotes verified bundles into `results/ohiot1dm_jetson_studies/`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from iints.compute.client import ComputeClientError, _verify_downloaded_manifest, resolve_compute_client  # noqa: E402


@dataclass(frozen=True)
class CampaignJobSpec:
    label: str
    folder: str
    job_id: str
    expected_spec_sha256: str


CAMPAIGN_JOBS: tuple[CampaignJobSpec, ...] = (
    CampaignJobSpec(
        label="Study 1 — Lookback × Horizon Grid (30/60/120m × 15/30/60/90m @ 5m)",
        folder="study1_lookback_horizon",
        job_id="job-20261129T222035Z-43f47e7a",
        expected_spec_sha256="0eec76fd2bb0bd44ffd662b934bd348b9c280dbba95701f5232928a5ba83de54",
    ),
    CampaignJobSpec(
        label="Study 2 — Orthogonal Sampling Cadence Grid (5/10/15m @ 60m)",
        folder="study2_sampling_cadence",
        job_id="job-20261129T230149Z-a0e85bf1",
        expected_spec_sha256="2365b8856e5ae3bf4d97995572f94d66b9924be6965bda2d918cb723366d7415",
    ),
    CampaignJobSpec(
        label="Round 1 — Mondrian Asymmetric & Lag-Safe Causal ACI Conformal Study",
        folder="round1_conformal_aci",
        job_id="job-20261130T000655Z-af1dd908",
        expected_spec_sha256="a5d7c452924ee7f134ebfb4147b3401bd2e706de492ef309d10d6962f7567ffe",
    ),
    CampaignJobSpec(
        label="Round 2 — Multi-Scale SE CausalAttentionTCN & Kovatchev Risk Loss",
        folder="round2_risk_loss_and_atcn",
        job_id="job-20261130T001710Z-81f78f7a",
        expected_spec_sha256="b40a82eb2f3dd7ee49c8c2a7e6b2e60b3c9a0c5bb8e858f5b7470fbb3b2b8d08",
    ),
    CampaignJobSpec(
        label="Round 3 — Causal PK/PD Multivariate Ablation (CGM + IOB + COB + Circadian)",
        folder="round3_multivariate_pkpd_ablation",
        job_id="job-20261130T002334Z-03320ca8",
        expected_spec_sha256="4c3d1422628167c400446823ea1b377bc282b9121bf69c1ca5f61e44f30f5bd9",
    ),
    CampaignJobSpec(
        label="Round 4 — Safety-Gated Per-Participant Personalization (Residual-Ridge & L2-ATCN)",
        folder="round4_patient_personalization",
        job_id="job-20261130T003706Z-faa6543b",
        expected_spec_sha256="c301152a74434ed193f118f0d028bd15f5228956dfb12e08152d7c0439440869",
    ),
    CampaignJobSpec(
        label="Round 5 — 10-Condition Real Sensor Fault Benchmark & TensorRT FP16 Profiling",
        folder="round5_real_fault_robustness_and_trt_fp16",
        job_id="job-20261130T003706Z-7163ac84",
        expected_spec_sha256="7fe283594764d78d18f119619ead787a010916081e81f7f85c29931d5798f832",
    ),
    CampaignJobSpec(
        label="Round 6 — Non-Crossing 7-Quantile SE-TCN, Lag-Safe CQR & Hypo Alert (CGM + PK/PD)",
        folder="round6_quantile_cqr_ohiot1dm",
        job_id="job-20261130T073607Z-c558a92c",
        expected_spec_sha256="cb031d1b3f11c3738a9dccbcfbd9ad4377e5737d8df05c6aa82da2ac3438fdb0",
    ),
    CampaignJobSpec(
        label="Round 7 — Mini Neural Network Pareto, Ensemble Distillation, INT8 PTQ & 2018->2020 Generalization",
        folder="round7_mini_neural_pareto_distillation",
        job_id="job-20261130T094825Z-46f7ab82",
        expected_spec_sha256="b3853137653f1a23ad32571b8d51bd11ec2d8f4fc7769b954576cf91aa482512",
    ),
    CampaignJobSpec(
        label="Round 8 — Fault-Hardened <2 KB INT8 Distillation (Dropout + PISA) & Bare-Metal C99 / no_std Rust MCU",
        folder="round8_fault_hardened_int8_mcu",
        job_id="job-20261130T110647Z-b146347a",
        expected_spec_sha256="61da1290fbc16b8d6456d6c4d5593dbd6186a2844aa3b42242856c86ae8da236",
    ),
    CampaignJobSpec(
        label="Round 9 — Causal Physics-Innovation Gate, Episode Alarm Replay & Lag-Safe Streaming Personalization",
        folder="round9_dual_head_physics_gate_and_episode_replay",
        job_id="job-20261130T170414Z-5e70d264",
        expected_spec_sha256="3bb78a0adbf8f30ae25cc579b05c45823abcfa7dda72f50b48617fd986c64fad",
    ),
)


def _find_existing_verified_bundle(study_dir: Path, job_id: str) -> Optional[Tuple[Path, Dict[str, Any]]]:  # type: ignore[name-defined]
    if not study_dir.is_dir():
        return None
    for cand in sorted(study_dir.iterdir()):
        if cand.is_dir() and job_id in cand.name and (cand / "artifact_manifest.json").is_file():
            ver = _verify_downloaded_manifest(cand)
            if ver.get("verified"):
                return cand, ver
    return None


def _summarize_artifacts(art_dir: Path) -> Dict[str, Any]:
    highlights: Dict[str, Any] = {}
    if not art_dir.is_dir():
        return highlights

    csv_files = sorted(p.name for p in art_dir.glob("*.csv"))
    highlights["csv_tables"] = csv_files

    def _pick(df: pd.DataFrame, cols: list[str]) -> list[dict[str, Any]]:
        present = [c for c in cols if c in df.columns]
        return df[present].to_dict(orient="records") if present else df.head(10).to_dict(orient="records")

    r1 = art_dir / "round1_conformal_methods_summary.csv"
    if r1.is_file():
        df = pd.read_csv(r1)
        tcn30 = df[(df["model_id"] == "iints-tcn-glucose-v1") & (df["horizon_minutes"] == 30)]
        highlights["tcn_30m_conformal"] = _pick(
            tcn30, ["conformal_method", "pooled_coverage_pct", "mean_width_mgdl", "winkler_score", "subject_coverage_mad_from_nominal"]
        )

    r2 = art_dir / "round2_atcn_risk_summary.csv"
    if r2.is_file():
        highlights["round2_models"] = _pick(
            pd.read_csv(r2), ["horizon_minutes", "variant", "model_id", "mae", "kovatchev_risk_rmse", "risk_space_rmse", "hypo_mae"]
        )

    r3 = art_dir / "round3_pkpd_ablation_summary.csv"
    if r3.is_file():
        highlights["round3_pkpd"] = _pick(
            pd.read_csv(r3), ["horizon_minutes", "feature_tier", "variant", "model_id", "mae", "hypo_mae", "risk_space_rmse", "kovatchev_risk_rmse"]
        )

    r4 = art_dir / "round4_personalization_summary.csv"
    if r4.is_file():
        highlights["round4_personalization"] = _pick(
            pd.read_csv(r4), ["horizon_minutes", "strategy", "variant", "mae", "risk_space_rmse", "kovatchev_risk_rmse", "subjects_personalized"]
        )

    r5 = art_dir / "round5_fault_robustness_summary.csv"
    if r5.is_file():
        df = pd.read_csv(r5)
        highlights["round5_fault_conditions"] = int(df["condition_id"].nunique()) if "condition_id" in df.columns else len(df)

    r6 = art_dir / "round6_quantile_cqr_summary.csv"
    if r6.is_file():
        highlights["round6_quantile_cqr"] = _pick(
            pd.read_csv(r6),
            [
                "horizon_minutes",
                "variant",
                "mae",
                "hypo_mae",
                "hypo_pi_cov_pct",
                "winkler_score",
                "hypo_auroc",
                "hypo_sens_at_90spec_pct",
            ],
        )

    r7 = art_dir / "round7_pareto_distillation_summary.csv"
    if r7.is_file():
        highlights["round7_mini_pareto"] = _pick(
            pd.read_csv(r7),
            [
                "horizon_minutes",
                "variant",
                "n_parameters_total",
                "int8_kb",
                "mae",
                "hypo_mae",
                "winkler_score",
                "hypo_auroc",
            ],
        )

    r7e = art_dir / "round7_mini_edge_trt_benchmark.csv"
    if r7e.is_file():
        highlights["round7_mini_edge"] = pd.read_csv(r7e).to_dict(orient="records")

    r8f = art_dir / "round8_fault_hardened_summary.csv"
    if r8f.is_file():
        df8 = pd.read_csv(r8f)
        sub30 = df8[df8["horizon_minutes"] == 30] if "horizon_minutes" in df8.columns else df8
        highlights["round8_fault_30m"] = _pick(
            sub30,
            [
                "condition_id",
                "variant",
                "int8_bytes",
                "mae",
                "hypo_mae",
                "winkler_score",
                "false_hypo_alarm_euglycemic_pct",
            ],
        )

    r8m = art_dir / "round8_mcu_c99_rust_benchmark.csv"
    if r8m.is_file():
        highlights["round8_mcu_c99_rust"] = pd.read_csv(r8m).to_dict(orient="records")

    r9p = art_dir / "round9_dual_head_fault_pareto.csv"
    if r9p.is_file():
        df9p = pd.read_csv(r9p)
        sub9_30 = df9p[df9p["horizon_minutes"] == 30]
        highlights["round9_pareto_30m"] = _pick(
            sub9_30,
            [
                "condition_id",
                "variant",
                "int8_bytes",
                "mean_gate_activation",
                "mae",
                "hypo_mae",
                "false_hypo_alarm_euglycemic_pct",
            ],
        )

    r9e = art_dir / "round9_episode_alarm_replay.csv"
    if r9e.is_file():
        highlights["round9_episode_replay"] = pd.read_csv(r9e).to_dict(orient="records")

    r9s = art_dir / "round9_streaming_online_2018_to_2020.csv"
    if r9s.is_file():
        highlights["round9_streaming_2020"] = pd.read_csv(r9s).to_dict(orient="records")

    return highlights


def run_retrieval(
    *,
    results_root: Path,
    target_node: str = "jetson-orin-01",
    offline_only: bool = False,
) -> Dict[str, Any]:
    results_root.mkdir(parents=True, exist_ok=True)
    report_entries: List[Dict[str, Any]] = []
    ssh_notice: Optional[str] = None
    client = None

    if not offline_only:
        try:
            client = resolve_compute_client(target_node)
        except Exception as exc:
            ssh_notice = f"Could not resolve compute client '{target_node}': {exc}"

    for spec in CAMPAIGN_JOBS:
        sdir = results_root / spec.folder
        found = _find_existing_verified_bundle(sdir, spec.job_id)
        if found is not None:
            bpath, ver = found
            report_entries.append(
                {
                    "label": spec.label,
                    "job_id": spec.job_id,
                    "expected_spec_sha256": spec.expected_spec_sha256,
                    "state": "verified_local",
                    "bundle_dir": str(bpath),
                    "checked_files": ver["checked_files"],
                    "manifest_sha256": ver["manifest_sha256"],
                    "highlights": _summarize_artifacts(bpath / "artifacts"),
                }
            )
            continue

        if offline_only or client is None:
            report_entries.append(
                {
                    "label": spec.label,
                    "job_id": spec.job_id,
                    "expected_spec_sha256": spec.expected_spec_sha256,
                    "state": "pending_remote_retrieval",
                }
            )
            continue

        try:
            jrec = client.status(spec.job_id)
        except ComputeClientError as exc:
            msg = str(exc)
            if "Tailscale SSH requires an additional check" in msg or "timed out" in msg:
                ssh_notice = (
                    "Tailscale SSH periodieke sessiecontrole actief voor `jetson-orin-01`. "
                    "Voer eenmalig `ssh jetson-orin-01` uit in een terminal om via de Tailscale-link "
                    "opnieuw te authenticeren en draai dit script daarna opnieuw."
                )
            else:
                ssh_notice = msg
            client = None
            report_entries.append(
                {
                    "label": spec.label,
                    "job_id": spec.job_id,
                    "expected_spec_sha256": spec.expected_spec_sha256,
                    "state": "blocked_ssh_reauth",
                    "detail": ssh_notice,
                }
            )
            continue

        if jrec.spec_sha256 and jrec.spec_sha256 != spec.expected_spec_sha256:
            raise ComputeClientError(
                f"Spec SHA-256 mismatch for {spec.job_id}: expected {spec.expected_spec_sha256}, got {jrec.spec_sha256}"
            )

        if jrec.status != "succeeded":
            report_entries.append(
                {
                    "label": spec.label,
                    "job_id": spec.job_id,
                    "expected_spec_sha256": spec.expected_spec_sha256,
                    "state": f"remote_{jrec.status}",
                    "progress_pct": jrec.progress_pct,
                    "status_message": getattr(jrec, "error_message", None) or getattr(jrec, "progress_message", ""),
                }
            )
            continue

        # Quarantine download & full per-file SHA-256 verification before promotion
        sdir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=sdir, prefix=".quarantine-") as tmp:
            qdir = Path(tmp) / "bundle"
            dl = client.artifacts(spec.job_id, download_dir=qdir)
            integrity = dl.get("integrity") or {}
            if not integrity.get("verified") or integrity.get("manifest_sha256") != jrec.artifact_manifest_sha256:
                raise ComputeClientError(f"Manifest integrity check failed for {spec.job_id}!")
            final_dir = sdir / f"{target_node}-{spec.job_id}-{jrec.artifact_manifest_sha256[:8]}"
            if final_dir.exists():
                shutil.rmtree(final_dir)
            shutil.move(str(qdir), str(final_dir))

        report_entries.append(
            {
                "label": spec.label,
                "job_id": spec.job_id,
                "expected_spec_sha256": spec.expected_spec_sha256,
                "state": "downloaded_and_verified",
                "bundle_dir": str(final_dir),
                "checked_files": integrity["checked_files"],
                "manifest_sha256": integrity["manifest_sha256"],
                "highlights": _summarize_artifacts(final_dir / "artifacts"),
            }
        )

    out_payload = {
        "clinical_use": False,
        "target_node": target_node,
        "ssh_notice": ssh_notice,
        "jobs": report_entries,
    }
    json_path = results_root / "campaign_retrieval_status.json"
    json_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    md_lines = [
        "# IINTS Real-Data OhioT1DM Jetson Campaign — Manifest & Integrity Status",
        "",
        "> `clinical_use=False` · Alle gedownloade bundels zijn per bestand SHA-256-geverifieerd vanuit quarantaine.",
        "",
    ]
    if ssh_notice:
        md_lines.extend([f"> **Verbindingsstatus:** {ssh_notice}", ""])
    md_lines.extend(
        [
            "| Studie / Ronde | Job ID | Status | Bestanden | `manifest_sha256` (prefix) |",
            "| :--- | :--- | :---: | :---: | :--- |",
        ]
    )
    for item in report_entries:
        msha = str(item.get("manifest_sha256") or "—")
        msha_short = f"`{msha[:16]}…`" if len(msha) > 16 else msha
        md_lines.append(
            f"| {item['label']} | `{item['job_id']}` | **{item['state']}** | "
            f"{item.get('checked_files', '—')} | {msha_short} |"
        )
    (results_root / "CAMPAIGN_RETRIEVAL_SUMMARY.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return out_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieve & SHA-256-verify OhioT1DM Jetson campaign bundles.")
    parser.add_argument("--target", default="jetson-orin-01", help="Registered compute node ID.")
    parser.add_argument(
        "--results-root",
        default=str(REPO_ROOT / "results" / "ohiot1dm_jetson_studies"),
        help="Destination folder for verified study bundles.",
    )
    parser.add_argument("--offline-only", action="store_true", help="Verify & summarize local bundles without SSH.")
    args = parser.parse_args()

    res = run_retrieval(
        results_root=Path(args.results_root),
        target_node=args.target,
        offline_only=bool(args.offline_only),
    )
    for j in res["jobs"]:
        print(f"[{j['state']}] {j['job_id']} — {j['label']}")
    if res.get("ssh_notice"):
        print(f"\nNOTE: {res['ssh_notice']}")


if __name__ == "__main__":
    main()
