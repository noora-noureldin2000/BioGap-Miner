"""Unit tests for report generation (Markdown, JSON, HTML)."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from src.models import (
    PipelineResult,
    Paper,
    ResearchGap,
    GapType,
    PICOHypothesis,
    TopicTrend,
    TrendStatus,
)
from src.output.report import ReportGenerator


@pytest.fixture
def sample_result() -> PipelineResult:
    """Provides a populated PipelineResult instance."""
    gap = ResearchGap(
        gap_id="G1",
        gap_type=GapType.INTERDISCIPLINARY_BRIDGE,
        description="Preclinical GLP-1 neurovascular effects lack clinical validation in human TBI.",
        evidence_summary="Multiple animal studies show BBB protection, zero Phase 2 clinical trials.",
        supporting_pmids=["30000001"],
        novelty_score=8.5,
        feasibility_score=7.0,
        disruption_potential=0.65,
    )
    pico = PICOHypothesis(
        hypothesis_id="H1",
        gap_id="G1",
        population="Moderate TBI adult patients",
        intervention_or_exposure="Semaglutide 1mg",
        comparator="Placebo",
        outcome_primary="72h DCE-MRI BBB permeability index",
        outcomes_secondary=["6mo GOSE score"],
        study_design="RCT",
        rationale="Semaglutide reduces neuroinflammation and preserves BBB.",
        grounded_citations={"30000001": "Demonstrates BBB preservation in murine trauma model."},
    )
    return PipelineResult(
        query="GLP-1 neurovascular TBI",
        sources_used=["ncbi", "openalex"],
        total_papers_ingested=100,
        total_papers_after_dedup=85,
        papers=[Paper(title="Sample Paper 1", citation_count=20)],
        research_gaps=[gap],
        hypotheses=[pico],
        trends=[
            TopicTrend(topic_id=0, topic_label="GLP-1", time_window="2023", volume=40, velocity=15.0, trend_status=TrendStatus.ACCELERATING)
        ],
        run_duration_seconds=15.2,
    )


def test_markdown_report_generation(sample_result: PipelineResult, tmp_path: Path):
    """Test generating a comprehensive Markdown report."""
    generator = ReportGenerator(output_dir=str(tmp_path))
    md_path = generator.to_markdown(sample_result)
    
    assert Path(md_path).exists()
    content = Path(md_path).read_text(encoding="utf-8")
    
    assert "# BioGap-Miner Analysis Report" in content
    assert "GLP-1 neurovascular TBI" in content
    assert "G1" in content
    assert "H1" in content
    assert "RCT" in content


def test_json_report_generation(sample_result: PipelineResult, tmp_path: Path):
    """Test exporting results to valid JSON."""
    generator = ReportGenerator(output_dir=str(tmp_path))
    json_path = generator.to_json(sample_result)
    
    assert Path(json_path).exists()
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    assert data["query"] == "GLP-1 neurovascular TBI"
    assert len(data["research_gaps"]) == 1
    assert len(data["hypotheses"]) == 1


def test_generate_all(sample_result: PipelineResult, tmp_path: Path):
    """Test generate_all creates all expected outputs."""
    generator = ReportGenerator(output_dir=str(tmp_path))
    outputs = generator.generate_all(sample_result)
    
    assert "markdown" in outputs
    assert "json" in outputs
    assert "html" in outputs or "html_graph" in outputs
    for path in outputs.values():
        assert Path(path).exists()
