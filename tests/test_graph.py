"""Unit tests for NetworkX graph construction, centrality, and structural hole detection."""

from __future__ import annotations

import pytest
import networkx as nx

from src.models import Paper, CommunityInfo, StructuralHole
from src.analytics.graph import GraphBuilder, GraphAnalyzer


@pytest.fixture
def graph_papers() -> list[Paper]:
    """Provides a synthetic cluster of papers spanning two distinct domains."""
    return [
        # Cluster A: GLP-1 and Metabolism
        Paper(
            pmid="101",
            title="GLP-1 Receptor Agonists in Glucose Homeostasis",
            mesh_terms=["Glucagon-Like Peptide-1", "Diabetes Mellitus", "Insulin Resistance"],
            keywords=["semaglutide", "metabolism"],
        ),
        Paper(
            pmid="102",
            title="Incretin Hormones and Weight Loss",
            mesh_terms=["Glucagon-Like Peptide-1", "Weight Loss", "Obesity"],
            keywords=["semaglutide", "liraglutide"],
        ),
        # Cluster B: Neurovascular and TBI
        Paper(
            pmid="201",
            title="Blood-Brain Barrier Integrity in Traumatic Brain Injury",
            mesh_terms=["Blood-Brain Barrier", "Brain Injuries", "Neurovascular Unit"],
            keywords=["endothelium", "tbi"],
        ),
        Paper(
            pmid="202",
            title="Microvascular Dysfunction Post-Trauma",
            mesh_terms=["Blood-Brain Barrier", "Cerebral Ischemia", "Angiogenesis"],
            keywords=["endothelium", "microcirculation"],
        ),
        # Bridge Paper: Mentions both clusters
        Paper(
            pmid="301",
            title="Incretin-Based Neuroprotection: Bridging Metabolic Control and BBB Repair",
            mesh_terms=["Glucagon-Like Peptide-1", "Blood-Brain Barrier"],
            keywords=["semaglutide", "tbi"],
        ),
    ]


def test_cooccurrence_graph_construction(graph_papers: list[Paper]):
    """Test that GraphBuilder constructs valid undirected graph with weights and node types."""
    builder = GraphBuilder()
    G = builder.build_cooccurrence_graph(graph_papers, node_types=["mesh", "keyword"])
    
    assert G.number_of_nodes() > 0
    assert G.number_of_edges() > 0
    assert not G.is_directed()
    
    # Check Jaccard weights computation
    builder.compute_jaccard_weights(G)
    for _, _, data in G.edges(data=True):
        assert "jaccard_similarity" in data


def test_community_detection_and_centrality(graph_papers: list[Paper]):
    """Test Louvain community detection and centrality metrics."""
    builder = GraphBuilder()
    G = builder.build_cooccurrence_graph(graph_papers)
    
    analyzer = GraphAnalyzer()
    communities, modularity = analyzer.detect_communities(G)
    
    assert len(communities) >= 1
    assert isinstance(modularity, float)
    
    centralities = analyzer.compute_centrality(G)
    assert len(centralities) == G.number_of_nodes()
    
    # Each node should have all 4 centrality scores
    for node, scores in centralities.items():
        assert "betweenness" in scores
        assert "degree" in scores
        assert "eigenvector" in scores
        assert "pagerank" in scores


def test_structural_hole_and_bridge_detection(graph_papers: list[Paper]):
    """Test identification of structural holes and bridge papers."""
    builder = GraphBuilder()
    G = builder.build_cooccurrence_graph(graph_papers)
    
    analyzer = GraphAnalyzer()
    communities, _ = analyzer.detect_communities(G)
    
    # Compute centrality and Burt's constraint
    analyzer.compute_centrality(G)
    holes = analyzer.find_structural_holes(G, communities)
    
    assert isinstance(holes, list)
    
    # If structural holes exist, test bridge paper search
    for hole in holes:
        bridges = analyzer.find_bridge_papers(graph_papers, hole)
        assert isinstance(bridges, list)
        
    bridge_nodes = analyzer.get_bridge_nodes(G)
    assert isinstance(bridge_nodes, list)
