from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from iints.cli.cli import app
from iints.research.alphagenome_engine import (
    DIABETES_ALPHAGENOME_LOCI,
    alphagenome_status,
    build_atlas_filter_string,
    build_atlas_layout_items,
    build_atlas_locus_url,
    build_atlas_variant_url,
    classify_avi_phred,
    get_diabetes_gene_atlas_context,
    list_diabetes_alphagenome_loci,
    normalize_genomic_interval,
    normalize_genomic_variant,
    query_alphagenome_variants,
    scan_alphagenome_region,
)


class _FakeAnnData:
    def __init__(
        self,
        X: np.ndarray,
        *,
        layers: dict[str, np.ndarray] | None = None,
        var: pd.DataFrame | None = None,
        obs: pd.DataFrame | None = None,
    ) -> None:
        self.X = X
        self.layers = layers or {}
        self.var = var
        self.obs = obs


class _FakeAtlasClient:
    def query_variant(self, _variant: Any, *, requested_scorers: list[str]) -> dict[str, Any]:
        assert "AVI_SCORE" in requested_scorers
        assert "AVI_SCORE_FEATURE_IMPORTANCE" in requested_scorers
        return {
            "AVI_SCORE": _FakeAnnData(
                np.array([[2.85]]),
                layers={"quantiles": np.array([[0.999]])},  # tail = 0.001 -> Phred = 30.0
            ),
            "AVI_SCORE_FEATURE_IMPORTANCE": _FakeAnnData(
                np.array([[0.75, 0.12, -0.05]]),
                var=pd.DataFrame({"name": ["MERGED_SPLICING", "MAX_ABS_RNA_SEQ", "MAX_ABS_CHIP_TF"]}),
            ),
        }

    def query_interval(self, _interval: Any, *, requested_scorers: list[str]) -> dict[str, Any]:
        assert "AVI_SCORE" in requested_scorers
        return {
            "AVI_SCORE": _FakeAnnData(
                np.array([[1.2], [3.4]]),
                layers={"quantiles": np.array([[0.50], [0.9999]])},  # Phred ~3.01 and ~40.0
                obs=pd.DataFrame({"variant": ["chr11:2160494:C>A", "chr11:2160494:C>T"]}),
            ),
            "AVI_SCORE_FEATURE_IMPORTANCE": _FakeAnnData(
                np.array([[0.05, 0.01], [0.42, 0.88]]),
                var=pd.DataFrame({"name": ["MAX_ABS_DNASE", "MAX_ABS_CHIP_TF"]}),
            ),
        }


def test_normalize_genomic_variant_and_interval() -> None:
    var = normalize_genomic_variant("11:2,160,494:c>t")
    assert var == {
        "variant": "chr11:2160494:C>T",
        "chromosome": "chr11",
        "position": 2160494,
        "ref": "C",
        "alt": "T",
    }

    with pytest.raises(ValueError, match="chr:pos:ref>alt"):
        normalize_genomic_variant("rs12345")

    with pytest.raises(ValueError, match="must differ"):
        normalize_genomic_variant("chr11:2160494:C>C")

    interval = normalize_genomic_interval("chr11:2,159,779-2,161,209")
    assert interval["interval"] == "chr11:2159779-2161209"
    assert interval["start_0_based"] == 2159778
    assert interval["end_0_based_half_open"] == 2161209
    assert interval["width_bp"] == 1431


def test_atlas_filter_enforces_mandatory_assay_group_rule() -> None:
    # When TFs are passed, RNA-seq and DNase must be auto-included so they are not hidden.
    f_str = build_atlas_filter_string(biosample="Pancreas", tfs=["PDX1", "MAFA"])
    assert f_str == (
        "BIOSAMPLE_NAME:Pancreas,"
        "SCORER_MODALITY:RNA-seq,"
        "SCORER_MODALITY:DNase,"
        "ASSAY_TRANSCRIPTOR_FACTOR:PDX1,"
        "ASSAY_TRANSCRIPTOR_FACTOR:MAFA"
    )


def test_atlas_layout_enforces_splicing_and_rnaseq_coplotting() -> None:
    l_items = build_atlas_layout_items(modalities=["SPLICE_JUNCTIONS", "DNASE"])
    assert l_items == "avi,section:RNA_SEQ,section:SPLICE_JUNCTIONS,section:DNASE"


def test_build_atlas_variant_and_locus_urls() -> None:
    var_url = build_atlas_variant_url(
        "chr11:2160494:C>T",
        biosample="Pancreas",
        modalities=["SPLICE_JUNCTIONS"],
        tfs=["PDX1"],
    )
    assert var_url.startswith("https://deepmind.google.com/science/alphagenome/atlas?")
    assert "q=chr11:2160494:C%3ET" in var_url
    assert "m=variant" in var_url
    assert "section:RNA_SEQ" in var_url
    assert "SCORER_MODALITY:RNA-seq" in var_url

    locus_url = build_atlas_locus_url(
        "chr19:7112255-7294034",
        biosample="Muscle_Skeletal",
        viewport_interval="chr19:7125400-7125700",
    )
    assert "q=chr19:7112255-7294034" in locus_url
    assert "m=locus" in locus_url
    assert "i=chr19:7125400-7125700" in locus_url


def test_curated_diabetes_loci_and_phred_classification() -> None:
    cards = list_diabetes_alphagenome_loci()
    genes = {card["gene_symbol"] for card in cards}
    assert {"INS", "INSR", "SLC2A4", "GCGR", "GCK", "HNF1A"}.issubset(genes)
    for card in cards:
        assert card["supports_quantitative_functional_scalar"] is False
        assert str(card["atlas_locus_url"]).startswith("https://deepmind.google.com/science/alphagenome/atlas?")

    ins_ctx = get_diabetes_gene_atlas_context("ins")
    assert ins_ctx is not None
    assert ins_ctx["uniprot_id"] == "P01308"
    assert ins_ctx["interval_0_based_half_open"] == [
        DIABETES_ALPHAGENOME_LOCI["INS"].start_1_based - 1,
        DIABETES_ALPHAGENOME_LOCI["INS"].end_1_based,
    ]

    band, pct = classify_avi_phred(30.0)
    assert band == "very_high_top_0_1pct"
    assert pct == pytest.approx(0.1)


def test_query_alphagenome_variants_live_stub_and_offline_bundle(tmp_path: Path) -> None:
    # 1. Live client stub
    live_res = query_alphagenome_variants(
        "chr11:2160494:C>T",
        tmp_path,
        biosample="Pancreas",
        _client=_FakeAtlasClient(),
    )
    assert live_res.query_mode == "live_api"
    assert live_res.record_count == 1
    assert live_res.records_csv.is_file()
    assert live_res.evidence_json.is_file()
    assert live_res.report_md.is_file()

    payload = json.loads(live_res.evidence_json.read_text(encoding="utf-8"))
    assert payload["research_only"] is True
    assert payload["medical_device"] is False
    assert payload["supports_quantitative_functional_scalar"] is False
    rec = payload["records"][0]
    assert rec["avi_phred"] == pytest.approx(30.0, abs=1e-3)
    assert rec["top_modality"] == "Splicing"
    assert rec["overlapping_diabetes_gene"] == "INS"
    # Splicing top modality automatically co-plots RNA_SEQ and SPLICE_JUNCTIONS in the Atlas URL
    assert "section:SPLICE_JUNCTIONS" in rec["atlas_url"]
    assert "section:RNA_SEQ" in rec["atlas_url"]

    # 2. Offline fallback bundle
    offline_res = query_alphagenome_variants(
        "chr19:7125512:C>T",
        tmp_path,
        offline=True,
    )
    assert offline_res.query_mode == "atlas_link_only"
    offline_payload = json.loads(offline_res.evidence_json.read_text(encoding="utf-8"))
    assert offline_payload["records"][0]["overlapping_diabetes_gene"] == "INSR"
    assert offline_payload["records"][0]["avi_phred"] is None


def test_scan_alphagenome_region_filters_by_min_phred(tmp_path: Path) -> None:
    res = scan_alphagenome_region(
        "chr11:2160490-2160500",
        tmp_path,
        min_phred=20.0,
        top_k=10,
        _client=_FakeAtlasClient(),
    )
    assert res.query_mode == "live_api"
    assert res.record_count == 1
    payload = json.loads(res.evidence_json.read_text(encoding="utf-8"))
    assert payload["records"][0]["variant"] == "chr11:2160494:C>T"
    assert payload["records"][0]["top_modality"] == "ChIP-TF"
    assert payload["context"]["interval_0_based_half_open"] == [2160489, 2160500]


def test_cli_alphagenome_commands(tmp_path: Path) -> None:
    runner = CliRunner()

    status_res = runner.invoke(app, ["research", "alphagenome", "status", "--json"])
    assert status_res.exit_code == 0
    status_data = json.loads(status_res.stdout)
    assert status_data["engine"] == "Google AlphaGenome"
    assert status_data["supports_quantitative_functional_scalar"] is False

    genes_res = runner.invoke(app, ["research", "alphagenome", "genes", "--json"])
    assert genes_res.exit_code == 0
    genes_data = json.loads(genes_res.stdout)
    assert len(genes_data["genes"]) >= 6

    link_res = runner.invoke(app, ["research", "alphagenome", "link", "--gene", "INS"])
    assert link_res.exit_code == 0
    assert "deepmind.google.com/science/alphagenome/atlas" in link_res.stdout

    query_res = runner.invoke(
        app,
        [
            "research",
            "alphagenome",
            "query",
            "--variant",
            "chr11:2160494:C>T",
            "--output-dir",
            str(tmp_path),
            "--offline",
        ],
    )
    assert query_res.exit_code == 0
    assert "atlas_link_only" in query_res.stdout
