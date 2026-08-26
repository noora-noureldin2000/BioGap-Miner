"""End-to-end integration tests for the full BioGap-Miner pipeline."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from src.models import Paper, ResearchGap, GapType, PICOHypothesis
from src.agent.pipeline import Pipeline


@pytest.fixture
def mock_papers() -> list[Paper]:
    """Provides a synthetic corpus of papers for end-to-end testing."""
    return [
        Paper(
            title="GLP-1 receptor activation modulates neuroinflammation and vascular permeability",
            pmid="31000001",
            doi="10.1000/glp1_bbb",
            abstract="Semaglutide administration preserved blood-brain barrier integrity in trauma models.",
            mesh_terms=["Glucagon-Like Peptide-1 Receptor", "Blood-Brain Barrier", "Brain Injuries"],
            keywords=["semaglutide", "neurovascular", "endothelium"],
            citation_count=45,
            source_apis=["pubmed"],
            publication_year=2022,
        ),
        Paper(
            title="Incretin-based therapies in metabolic disorders and secondary brain injury",
            pmid="31000002",
            doi="10.1000/incretin_tbi",
            abstract="Glucagon-like peptides demonstrate significant neuroprotective potential beyond diabetes.",
            mesh_terms=["Glucagon-Like Peptide-1", "Diabetes Mellitus", "Brain Injuries"],
            keywords=["liraglutide", "tbi", "metabolism"],
            citation_count=30,
            source_apis=["pubmed"],
            publication_year=2023,
        ),
        Paper(
            title="Microvascular rarefaction and cognitive decline post-traumatic brain injury",
            pmid="32000001",
            doi="10.1000/tbi_microvasc",
            abstract="Capillary loss leads to persistent cerebral hypoxia and neurodegeneration.",
            mesh_terms=["Blood-Brain Barrier", "Brain Injuries", "Microcirculation"],
            keywords=["endothelium", "tbi", "angiogenesis"],
            citation_count=60,
            source_apis=["pubmed"],
            publication_year=2023,
        ),
        Paper(
            title="Endothelial progenitor cell recruitment during cerebral revascularization",
            pmid="32000002",
            doi="10.1000/endothelial_repair",
            abstract="Vascular endothelial growth factors and tight junction proteins restore flow.",
            mesh_terms=["Endothelium", "Angiogenesis", "Cerebral Ischemia"],
            keywords=["angiogenesis", "vascular repair"],
            citation_count=22,
            source_apis=["openalex"],
            publication_year=2024,
        ),
    ]


@patch("src.agent.synthesizer.Synthesizer.analyze_gaps")
@patch("src.agent.synthesizer.Synthesizer.generate_hypotheses")
@patch("src.agent.synthesizer.Synthesizer.score_feasibility")
def test_pipeline_end_to_end_execution(
    mock_score: MagicMock,
    mock_hyp: MagicMock,
    mock_gaps: MagicMock,
    mock_papers: list[Paper],
    tmp_path: Path,
):
    """Test full pipeline execution through all phases with mocked LLM output."""
    mock_gap = ResearchGap(
        gap_id="G1",
        gap_type=GapType.INTERDISCIPLINARY_BRIDGE,
        description="Absence of clinical trials assessing GLP-1 agonists on microvascular perfusion endpoints in acute TBI.",
        evidence_summary="Preclinical models demonstrate BBB tight junction preservation, yet translation into acute trauma resuscitation protocols remains uninvestigated.",
        supporting_pmids=["31000001", "32000001"],
        novelty_score=8.7,
        feasibility_score=7.5,
        disruption_potential=0.78,
    )
    mock_pico = PICOHypothesis(
        hypothesis_id="H1",
        gap_id="G1",
        population="Adult patients (18-65) with moderate traumatic brain injury within 12h of injury",
        intervention_or_exposure="Subcutaneous Semaglutide 0.5mg loading + 1.0mg weekly",
        comparator="Matching placebo + standard neurocritical care",
        outcome_primary="72h cerebral capillary perfusion index measured by perfusion-weighted MRI",
        outcomes_secondary=["30-day mortality", "6-month Extended Glasgow Outcome Scale"],
        study_design="RCT",
        rationale="Targeting incretin receptors on brain endothelial cells restores microvascular flow and minimizes secondary injury.",
        grounded_citations={"31000001": "Demonstrates BBB tight junction preservation in trauma models."},
    )

    mock_gaps.return_value = [mock_gap]
    mock_score.return_value = [mock_gap]
    mock_hyp.return_value = [mock_pico]

    pipeline = Pipeline(
        sources=["ncbi"],
        skip_scientometrics=False,
    )

    # Mock the ingestion client to return our synthetic corpus
    with patch("src.ingestion.ncbi.NCBIClient.search_and_fetch", return_value=mock_papers):
        result = pipeline.run(
            query="GLP-1 neurovascular remodeling",
            years_back=3,
            max_papers=50,
            output_dir=str(tmp_path),
        )

    # Assertions on pipeline result
    assert result.query == "GLP-1 neurovascular remodeling"
    assert result.total_papers_ingested == 4
    assert result.total_papers_after_dedup == 4
    assert result.graph_summary is not None
    assert result.graph_summary.total_nodes > 0
    assert len(result.research_gaps) == 1
    assert len(result.hypotheses) == 1

    # Verify generated output files
    expected_md = tmp_path / "glp_1_neurovascular_remodeling_report.md"
    expected_json = tmp_path / "glp_1_neurovascular_remodeling_results.json"
    expected_html = tmp_path / "glp_1_neurovascular_remodeling_graph.html"

    assert expected_md.exists()
    assert expected_json.exists()
    assert expected_html.exists()

    md_content = expected_md.read_text(encoding="utf-8")
    assert "# BioGap-Miner Analysis Report" in md_content
    assert "GLP-1 neurovascular remodeling" in md_content
    assert "G1" in md_content
    assert "H1" in md_content
