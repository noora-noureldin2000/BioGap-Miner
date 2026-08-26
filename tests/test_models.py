"""Unit tests for Pydantic data models in BioGap-Miner."""

from __future__ import annotations

from datetime import date, datetime
import pytest

from src.models import (
    Author,
    Paper,
    GraphNode,
    GraphEdge,
    CommunityInfo,
    GraphSummary,
    TopicCluster,
    TrendStatus,
    TopicTrend,
    ScientometricScore,
    StructuralHole,
    GapType,
    ResearchGap,
    PICOHypothesis,
    PipelineResult,
)


def test_author_model():
    """Test Author model creation and defaults."""
    author = Author(name="Jane Doe", orcid="0000-0002-1825-0097", affiliations=["Harvard Medical School"])
    assert author.name == "Jane Doe"
    assert author.orcid == "0000-0002-1825-0097"
    assert len(author.affiliations) == 1


def test_paper_model_derived_year_and_unique_id():
    """Test Paper model year derivation and unique_id priority."""
    p1 = Paper(
        doi="10.1016/j.cell.2023.01.001",
        title="Sample Paper Title",
        publication_date=date(2023, 5, 15),
    )
    assert p1.publication_year == 2023
    assert p1.unique_id == "10.1016/j.cell.2023.01.001"

    p2 = Paper(
        pmid="12345678",
        title="Sample PMID Paper",
        publication_year=2022,
    )
    assert p2.unique_id == "12345678"

    p3 = Paper(
        openalex_id="https://openalex.org/W123456789",
        title="Sample OpenAlex Paper",
    )
    assert p3.unique_id == "https://openalex.org/W123456789"


def test_community_info_size_computation():
    """Test CommunityInfo automatic size calculation."""
    comm = CommunityInfo(
        community_id=1,
        member_nodes=["mesh:diabetes", "mesh:insulin", "mesh:glucose"],
        internal_density=0.85,
    )
    assert comm.size == 3


def test_topic_trend_model():
    """Test TopicTrend initialization and enum."""
    trend = TopicTrend(
        topic_id=0,
        topic_label="GLP-1 Agonists",
        time_window="2023-2024",
        volume=45,
        velocity=12.5,
        trend_status=TrendStatus.ACCELERATING,
    )
    assert trend.trend_status == TrendStatus.ACCELERATING
    assert trend.velocity == 12.5


def test_scientometric_score_model():
    """Test ScientometricScore model fields."""
    score = ScientometricScore(
        paper_id="10.1038/s41586-021-03819-2",
        disruption_index=0.78,
        sleeping_beauty_coeff=145.2,
        novelty_zscore=2.34,
        interdisciplinarity=0.67,
    )
    assert score.disruption_index == 0.78
    assert score.sleeping_beauty_coeff == 145.2


def test_research_gap_and_pico_hypothesis():
    """Test ResearchGap and PICOHypothesis linkage."""
    gap = ResearchGap(
        gap_id="G1",
        gap_type=GapType.INTERDISCIPLINARY_BRIDGE,
        description="Lack of longitudinal biomarkers connecting GLP-1 therapy with microvascular repair in TBI.",
        evidence_summary="Multiple preclinical models show GLP-1 promotes angiogenesis, but clinical TBI trials lack microvascular perfusion endpoints.",
        supporting_pmids=["34567890", "34567891"],
        novelty_score=8.5,
        feasibility_score=7.8,
        disruption_potential=0.72,
    )
    assert gap.gap_id == "G1"
    assert gap.gap_type == GapType.INTERDISCIPLINARY_BRIDGE

    pico = PICOHypothesis(
        hypothesis_id="H1",
        gap_id="G1",
        population="Adult patients (18-65) with moderate-to-severe traumatic brain injury within 24h of trauma",
        intervention_or_exposure="Subcutaneous Semaglutide (1.0 mg weekly) adjunctive to standard neurocritical care",
        comparator="Standard neurocritical care + Placebo",
        outcome_primary="72h cerebral microvascular flow index measured via dynamic contrast-enhanced MRI (DCE-MRI)",
        outcomes_secondary=["6-month Extended Glasgow Outcome Scale (GOSE)", "Serum GFAP and UCH-L1 clearance rate"],
        study_design="RCT",
        grounded_citations={"34567890": "Shows semaglutide reduces blood-brain barrier permeability in murine stroke models"},
    )
    assert pico.gap_id == "G1"
    assert pico.study_design == "RCT"
    assert len(pico.outcomes_secondary) == 2


def test_pipeline_result_serialization():
    """Test serialization of PipelineResult to JSON."""
    result = PipelineResult(
        query="GLP-1 neurovascular TBI",
        sources_used=["ncbi", "openalex"],
        total_papers_ingested=50,
        total_papers_after_dedup=45,
        run_duration_seconds=12.4,
    )
    json_str = result.model_dump_json()
    assert "GLP-1 neurovascular TBI" in json_str
    assert result.total_papers_after_dedup == 45
