"""Unit tests for the Scientometrics module (Disruption Index, Sleeping Beauty, Rao-Stirling)."""

from __future__ import annotations

import pytest

from src.models import Paper
from src.analytics.scientometrics import ScientometricAnalyzer


def test_disruption_index_fully_disruptive():
    """Test that a paper cited exclusively without citing its prior art scores positive CD."""
    analyzer = ScientometricAnalyzer()
    
    # Focal paper
    focal = Paper(title="Focal Breakthrough Paper", doi="10.1000/focal", referenced_work_ids=["10.1000/prior_art_1"])
    
    # Citing papers that cite ONLY focal (disruptive citations: n_i)
    c1 = Paper(title="Citing Paper 1", doi="10.1000/c1", referenced_work_ids=["10.1000/focal"])
    c2 = Paper(title="Citing Paper 2", doi="10.1000/c2", referenced_work_ids=["10.1000/focal"])
    
    all_papers = [focal, c1, c2]
    cd = analyzer.compute_disruption_index(focal, all_papers)
    
    assert cd == 1.0  # (2 - 0) / (2 + 0 + 0) = 1.0


def test_disruption_index_developmental():
    """Test that a paper always co-cited with its prior art scores negative CD."""
    analyzer = ScientometricAnalyzer()
    
    focal = Paper(title="Focal Incremental Paper", doi="10.1000/focal", referenced_work_ids=["10.1000/prior_art_1"])
    
    # Citing papers that cite BOTH focal AND prior art (developmental: n_j)
    c1 = Paper(title="Citing Paper 1", doi="10.1000/c1", referenced_work_ids=["10.1000/focal", "10.1000/prior_art_1"])
    c2 = Paper(title="Citing Paper 2", doi="10.1000/c2", referenced_work_ids=["10.1000/focal", "10.1000/prior_art_1"])
    
    all_papers = [focal, c1, c2]
    cd = analyzer.compute_disruption_index(focal, all_papers)
    
    assert cd == -1.0  # (0 - 2) / (0 + 2 + 0) = -1.0


def test_sleeping_beauty_coefficient():
    """Test Ke et al. Sleeping Beauty coefficient calculation."""
    analyzer = ScientometricAnalyzer()
    paper = Paper(title="Sleeping Beauty Breakthrough", doi="10.1000/sleeping", publication_year=2000)
    
    # Sleeping beauty trajectory: low citations for years, then sudden explosion
    citation_history = {
        2000: 1,
        2001: 2,
        2002: 1,
        2003: 2,
        2004: 1,
        2010: 100,  # Peak year
    }
    
    b_score = analyzer.compute_sleeping_beauty(paper, citation_history)
    assert b_score > 50.0  # High delayed recognition score


def test_batch_scoring_and_filtering():
    """Test batch paper scoring and disruptive paper finder."""
    analyzer = ScientometricAnalyzer()
    focal = Paper(title="Focal Paper", doi="10.1000/focal", citation_count=5, referenced_work_ids=["10.1000/ref1"])
    c1 = Paper(title="Citing Paper", doi="10.1000/c1", referenced_work_ids=["10.1000/focal"])
    
    scores = analyzer.score_papers([focal, c1])
    assert len(scores) == 2
    
    disruptive = analyzer.find_disruptive_underexplored(scores, [focal, c1], cd_threshold=0.5)
    assert len(disruptive) >= 1
    assert disruptive[0][0].doi == "10.1000/focal"
