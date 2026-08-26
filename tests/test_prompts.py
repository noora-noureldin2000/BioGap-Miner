"""Unit tests for prompt templates and formatting helper functions in prompts.py."""

from __future__ import annotations

import pytest

from src.models import Paper, CommunityInfo, StructuralHole, TopicTrend, TrendStatus
from src.agent.prompts import (
    SYSTEM_PROMPT,
    GAP_ANALYSIS_PROMPT,
    PICO_HYPOTHESIS_PROMPT,
    format_structural_holes,
    format_topic_trends,
    format_papers_context,
)


def test_system_prompt_rules_present():
    """Test that core rules are present in the system prompt."""
    assert "PMID or DOI" in SYSTEM_PROMPT
    assert "Never hallucinate" in SYSTEM_PROMPT
    assert "valid JSON" in SYSTEM_PROMPT


def test_format_structural_holes():
    """Test structural hole text formatting."""
    c1 = CommunityInfo(community_id=0, member_nodes=["glp-1", "semaglutide"], top_terms=["glp-1", "semaglutide"])
    c2 = CommunityInfo(community_id=1, member_nodes=["blood-brain barrier", "tbi"], top_terms=["blood-brain barrier", "tbi"])
    hole = StructuralHole(
        cluster_a=c1,
        cluster_b=c2,
        inter_cluster_edges=0,
        bridge_papers=[Paper(title="Bridge Study", pmid="12345")],
    )
    
    formatted = format_structural_holes([hole])
    assert "Cluster 0" in formatted
    assert "Cluster 1" in formatted
    assert "Bridge Study" in formatted
    assert "12345" in formatted


def test_format_topic_trends():
    """Test topic trends text formatting with status emojis."""
    trend = TopicTrend(
        topic_id=0,
        topic_label="Incretin Therapies",
        time_window="2023",
        volume=50,
        velocity=15.0,
        trend_status=TrendStatus.ACCELERATING,
    )
    formatted = format_topic_trends([trend])
    assert "🚀" in formatted
    assert "Incretin Therapies" in formatted
    assert "50 docs" in formatted


def test_format_papers_context():
    """Test paper context formatting."""
    paper = Paper(
        title="GLP-1 BBB Preservation",
        pmid="33000001",
        doi="10.1000/glp1",
        abstract="Detailed abstract text about blood brain barrier protection.",
        citation_count=42,
    )
    formatted = format_papers_context([paper])
    assert "GLP-1 BBB Preservation" in formatted
    assert "PMID: 33000001" in formatted
    assert "Citations: 42" in formatted
