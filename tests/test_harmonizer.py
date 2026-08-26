"""Unit tests for the Harmonizer deduplication and record merging module."""

from __future__ import annotations

import pytest

from src.models import Author, Paper
from src.ingestion.harmonizer import Harmonizer


@pytest.fixture
def sample_papers() -> list[Paper]:
    """Provides a sample set of overlapping and distinct papers."""
    return [
        Paper(
            doi="10.1038/s41586-023-0001",
            pmid="37000001",
            title="GLP-1 Receptor Agonism Protects the Blood-Brain Barrier in Acute Brain Injury",
            abstract="Preclinical investigation demonstrating semaglutide preserves tight junction proteins.",
            mesh_terms=["Glucagon-Like Peptide-1 Receptor", "Blood-Brain Barrier", "Brain Injuries"],
            mesh_major_topics=["Blood-Brain Barrier"],
            authors=[Author(name="Smith, John")],
            citation_count=45,
            source_apis=["pubmed"],
            referenced_work_ids=["W101", "W102"],
        ),
        Paper(
            doi="10.1038/s41586-023-0001",  # Exact duplicate DOI
            openalex_id="https://openalex.org/W999",
            title="GLP-1 receptor agonism protects the blood-brain barrier in acute brain injury.",
            abstract="Extended abstract: Preclinical investigation demonstrating semaglutide preserves tight junction proteins in murine models.",
            keywords=["semaglutide", "neurovascular unit", "tbi"],
            concepts=[{"name": "Neuroprotection", "score": 0.85, "id": "C01"}],
            authors=[Author(name="Smith, J."), Author(name="Doe, Jane")],
            citation_count=52,  # Higher citation count
            source_apis=["openalex"],
            referenced_work_ids=["W102", "W103"],
        ),
        Paper(
            pmid="38000002",
            title="Neurovascular Coupling and Microglial Activation Post-Trauma",
            abstract="Investigation of neurovascular disruption.",
            mesh_terms=["Microglia", "Cerebrovascular Circulation"],
            citation_count=12,
            source_apis=["pubmed"],
        ),
        Paper(
            # Fuzzy match to the above paper (no DOI, slightly different title formatting)
            title="Neurovascular Coupling and Microglial Activation Post Trauma: A Review",
            abstract="Slightly different title but below threshold or above depending on similarity",
            citation_count=5,
            source_apis=["openalex"],
        ),
    ]


def test_doi_deduplication_and_merging(sample_papers: list[Paper]):
    """Test that papers sharing the exact same DOI are merged into a single comprehensive record."""
    harmonizer = Harmonizer(title_similarity_threshold=0.90)
    harmonized = harmonizer.harmonize(sample_papers[:2])

    assert len(harmonized) == 1
    merged = harmonized[0]
    assert merged.doi == "10.1038/s41586-023-0001"
    assert merged.pmid == "37000001"
    assert merged.openalex_id == "https://openalex.org/W999"
    assert merged.citation_count == 52  # Max taken
    assert "pubmed" in merged.source_apis and "openalex" in merged.source_apis
    assert "Blood-Brain Barrier" in merged.mesh_terms
    assert "semaglutide" in merged.keywords
    assert set(merged.referenced_work_ids) == {"W101", "W102", "W103"}
    assert "Extended abstract" in merged.abstract  # Longest abstract preserved


def test_fuzzy_title_matching():
    """Test fuzzy title matching logic."""
    harmonizer = Harmonizer(title_similarity_threshold=0.88)
    
    p1 = Paper(title="Therapeutic potential of GLP-1 agonists in traumatic brain injury", citation_count=10)
    p2 = Paper(title="Therapeutic Potential of GLP-1 Agonists in Traumatic Brain Injury!", citation_count=15)
    
    deduped = harmonizer.harmonize([p1, p2])
    assert len(deduped) == 1
    assert deduped[0].citation_count == 15


def test_distinct_papers_preserved(sample_papers: list[Paper]):
    """Test that distinct papers are not erroneously merged."""
    harmonizer = Harmonizer()
    harmonized = harmonizer.harmonize([sample_papers[0], sample_papers[2]])
    assert len(harmonized) == 2
