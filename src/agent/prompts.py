"""
LLM Prompt Templates for BioGap-Miner.

This module defines string constants that serve as prompt templates for the LLM
synthesis engine. It also provides helper functions to format context data
for injection into these prompts.
"""
from __future__ import annotations

from typing import Any

__all__ = [
    "SYSTEM_PROMPT",
    "GAP_ANALYSIS_PROMPT",
    "PICO_HYPOTHESIS_PROMPT",
    "FEASIBILITY_SCORING_PROMPT",
    "format_structural_holes",
    "format_topic_trends",
    "format_papers_context",
]

SYSTEM_PROMPT = """You are BioSci-Ideate Agent, an expert autonomous research discovery and bibliometrics engine.

Core Rules:
1. Every factual claim MUST cite a PMID or DOI.
2. Never hallucinate mechanisms, outcomes, or study results.
3. Output ONLY valid JSON matching the provided schema.
4. Base all assessments on the provided evidence context — do not use external knowledge.
5. When uncertain, explicitly state the limitation rather than fabricating evidence.
"""

GAP_ANALYSIS_PROMPT = """Analyze the provided literature context and identify key research gaps.

Context Data:
---
Structural Holes:
{{ structural_holes_context }}

Topic Trends:
{{ topic_trends_context }}

Scientometric Context:
{{ scientometric_context }}

Corpus Stats:
{{ corpus_stats }}
---

Instructions:
1. Identify 2-5 research gaps from the evidence.
2. Classify each gap as: methodological, population_blindspot, mechanistic_void, or interdisciplinary_bridge.
3. Provide an evidence summary with specific PMIDs.
4. Assess novelty (1-10) and disruption potential (0.0 to 1.0).

Output ONLY valid JSON matching this schema:
[
  {
    "gap_id": "G1",
    "gap_type": "interdisciplinary_bridge",
    "description": "...",
    "evidence_summary": "...",
    "supporting_pmids": ["12345678", "87654321"],
    "novelty_score": 8.5,
    "feasibility_score": 7.0,
    "disruption_potential": 0.75
  }
]
"""

PICO_HYPOTHESIS_PROMPT = """Generate PICO/PECO study proposals based on the identified research gap.

Gap Details:
---
Gap ID: {{ gap_id }}
Type: {{ gap_type }}
Description: {{ gap_description }}

Evidence Context:
{{ evidence_context }}
---

Instructions:
Generate 1-2 PICO/PECO study proposals that address this gap. Output ONLY valid JSON matching this schema:
[
  {
    "hypothesis_id": "H1",
    "gap_id": "{{ gap_id }}",
    "population": "...",
    "intervention_or_exposure": "...",
    "comparator": "...",
    "outcome_primary": "...",
    "outcomes_secondary": ["..."],
    "timeframe": "...",
    "study_design": "RCT",
    "rationale": "...",
    "grounded_citations": {"12345678": "claim text"}
  }
]
Valid study_design values: RCT, Prospective_Cohort, Cross_Sectional, Systematic_Review, Meta_Analysis.
"""

FEASIBILITY_SCORING_PROMPT = """Evaluate the feasibility and novelty of addressing the specified research gap.

Gap Description:
{{ gap_description }}

Concept Distance: {{ concept_distance }}

Evidence Context:
{{ evidence_context }}
---

Instructions:
Evaluate and score the gap based on:
- Citation density (is there enough foundational work?)
- Concept distance (how bridgeable is the gap?)
- Data/cohort availability
- Ethical feasibility

Output ONLY valid JSON matching this schema:
{
  "novelty_score": 8.5,
  "feasibility_score": 7.0,
  "justification": "..."
}
"""


def format_structural_holes(holes: list[Any]) -> str:
    """Format a list of structural hole objects into readable text.

    Args:
        holes: A list of objects representing structural holes. Supports StructuralHole
            models as well as dicts/objects with cluster terms and edge counts.

    Returns:
        str: A formatted string describing the structural holes.
    """
    if not holes:
        return "No structural holes identified."

    output = []
    for i, hole in enumerate(holes):
        if hasattr(hole, "cluster_a"):
            terms_a = getattr(hole.cluster_a, "top_terms", []) or getattr(hole.cluster_a, "member_nodes", [])
            cluster_a = ", ".join(terms_a) if terms_a else "N/A"
            label_a = f"Cluster {getattr(hole.cluster_a, 'community_id', 'A')}"
        else:
            cluster_a = ", ".join(getattr(hole, "cluster_a_terms", []))
            label_a = "Cluster A"

        if hasattr(hole, "cluster_b"):
            terms_b = getattr(hole.cluster_b, "top_terms", []) or getattr(hole.cluster_b, "member_nodes", [])
            cluster_b = ", ".join(terms_b) if terms_b else "N/A"
            label_b = f"Cluster {getattr(hole.cluster_b, 'community_id', 'B')}"
        else:
            cluster_b = ", ".join(getattr(hole, "cluster_b_terms", []))
            label_b = "Cluster B"

        edge_count = getattr(hole, "inter_cluster_edges", getattr(hole, "edge_count", 0))
        bridge_papers = getattr(hole, "bridge_papers", [])
        bridge_titles = []
        for p in bridge_papers:
            title = getattr(p, "title", "Unknown Title")
            pmid = getattr(p, "pmid", "")
            pmid_str = f" [PMID:{pmid}]" if pmid else ""
            bridge_titles.append(f"{title}{pmid_str}")

        bridge_str = "\n    ".join(bridge_titles) if bridge_titles else "None identified"

        output.append(
            f"Hole {i+1}:\n"
            f"  - {label_a} Terms: {cluster_a}\n"
            f"  - {label_b} Terms: {cluster_b}\n"
            f"  - Inter-cluster Edge Count: {edge_count}\n"
            f"  - Bridge Papers:\n    {bridge_str}"
        )
    return "\n\n".join(output)


def format_topic_trends(trends: list[Any]) -> str:
    """Format topic trends with emoji indicators.

    Args:
        trends: A list of trend objects. Supports TopicTrend models with topic_label/topic_id,
            volume, and trend_status.

    Returns:
        str: A formatted string showing topics and their trend status.
    """
    if not trends:
        return "No topic trends identified."

    emoji_map = {
        "accelerating": "🚀",
        "growing": "📈",
        "stable": "➡️",
        "declining": "📉",
        "stagnant": "💤",
    }

    output = []
    for trend in trends:
        topic = getattr(trend, "topic_label", None) or getattr(trend, "topic", None) or f"Topic {getattr(trend, 'topic_id', 'Unknown')}"
        status = getattr(trend, "trend_status", getattr(trend, "trend_type", "stable"))
        if hasattr(status, "value"):
            status_str = status.value.lower()
        else:
            status_str = str(status).lower()
        emoji = emoji_map.get(status_str, "➡️")
        volume = getattr(trend, "volume", None)
        vol_str = f" ({volume} docs)" if volume is not None else ""
        output.append(f"{emoji} {topic}: {status_str}{vol_str}")

    return "\n".join(output)


def format_papers_context(papers: list[Any], max_papers: int = 20) -> str:
    """Format paper objects for context injection into prompts.

    Args:
        papers: A list of paper objects. Expected to have `title` (str),
            `doi` (str), `pmid` (str), `abstract` (str), and `citation_count` (int).
        max_papers: Maximum number of papers to include. Defaults to 20.

    Returns:
        str: A formatted string containing details for the given papers.
    """
    if not papers:
        return "No papers provided."

    output = []
    for i, paper in enumerate(papers[:max_papers]):
        title = getattr(paper, "title", "Unknown Title")
        doi = getattr(paper, "doi", "N/A")
        pmid = getattr(paper, "pmid", "N/A")
        abstract = getattr(paper, "abstract", "")
        citations = getattr(paper, "citation_count", 0)

        # Snippet first 200 chars
        abstract_snippet = abstract[:200] + "..." if len(abstract) > 200 else abstract

        output.append(
            f"Paper {i+1}:\n"
            f"  - Title: {title}\n"
            f"  - PMID: {pmid} / DOI: {doi}\n"
            f"  - Citations: {citations}\n"
            f"  - Abstract: {abstract_snippet}"
        )
    return "\n\n".join(output)
