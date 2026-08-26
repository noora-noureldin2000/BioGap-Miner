"""
NetworkX-based bibliometric graph construction and structural analysis module.
"""
from __future__ import annotations

import itertools
import logging
from typing import Any

import networkx as nx

from src.models import (
    CommunityInfo,
    GraphEdge,
    GraphNode,
    GraphSummary,
    Paper,
    StructuralHole,
)

logger = logging.getLogger(__name__)


class GraphError(Exception):
    """Base exception for graph operations."""


class GraphBuilder:
    """Constructs bibliometric graphs from paper collections."""

    def build_cooccurrence_graph(
        self, papers: list[Paper], node_types: list[str] | None = None
    ) -> nx.Graph:
        """
        Builds a co-occurrence graph of terms from papers.

        Args:
            papers: A list of Paper objects.
            node_types: The types of terms to include (default: ['mesh', 'keyword']).

        Returns:
            A NetworkX undirected graph.

        Raises:
            GraphError: If the input data is invalid.
        """
        if not papers:
            logger.warning("Empty paper list provided to build_cooccurrence_graph.")
            return nx.Graph()

        if node_types is None:
            node_types = ["mesh", "keyword"]

        graph = nx.Graph()
        total_nodes = 0
        total_edges = 0

        try:
            for paper in papers:
                terms_with_types: list[tuple[str, str]] = []
                
                if "mesh" in node_types and getattr(paper, "mesh_terms", None):
                    terms_with_types.extend(
                        (term.lower().strip(), "mesh")
                        for term in paper.mesh_terms
                        if term.strip()
                    )
                
                if "keyword" in node_types and getattr(paper, "keywords", None):
                    terms_with_types.extend(
                        (kw.lower().strip(), "keyword")
                        for kw in paper.keywords
                        if kw.strip()
                    )
                
                if "concept" in node_types and getattr(paper, "concepts", None):
                    terms_with_types.extend(
                        (c["name"].lower().strip(), "concept")
                        for c in paper.concepts
                        if c.get("score", 0) > 0.3 and "name" in c and c["name"].strip()
                    )
                
                # Remove duplicates within the same paper to avoid self-loops and inflated counts
                unique_terms_dict = {term: t_type for term, t_type in terms_with_types}
                unique_terms = list(unique_terms_dict.keys())
                
                if len(unique_terms) < 2:
                    continue

                for term, t_type in unique_terms_dict.items():
                    if not graph.has_node(term):
                        graph.add_node(term, node_type=t_type, paper_count=0)
                        total_nodes += 1
                    graph.nodes[term]["paper_count"] += 1

                for term_u, term_v in itertools.combinations(unique_terms, 2):
                    if graph.has_edge(term_u, term_v):
                        graph[term_u][term_v]["weight"] += 1
                    else:
                        graph.add_edge(term_u, term_v, weight=1)
                        total_edges += 1
                        
            logger.info("Co-occurrence graph built with %d nodes and %d edges.", len(graph.nodes), len(graph.edges))
            return graph
            
        except Exception as err:
            logger.error("Failed to build co-occurrence graph: %s", err)
            raise GraphError("Could not build co-occurrence graph") from err

    def build_citation_graph(self, papers: list[Paper]) -> nx.DiGraph:
        """
        Builds a directed citation graph from papers.

        Args:
            papers: A list of Paper objects.

        Returns:
            A NetworkX directed graph.

        Raises:
            GraphError: If graph construction fails.
        """
        if not papers:
            logger.warning("Empty paper list provided to build_citation_graph.")
            return nx.DiGraph()

        graph = nx.DiGraph()

        try:
            for paper in papers:
                if not getattr(paper, "unique_id", None):
                    continue
                
                graph.add_node(paper.unique_id)
                
                if not getattr(paper, "referenced_work_ids", None):
                    continue
                    
                for ref_id in paper.referenced_work_ids:
                    graph.add_edge(paper.unique_id, ref_id)
                    
            logger.info("Citation graph built with %d nodes and %d edges.", len(graph.nodes), len(graph.edges))
            return graph
        except Exception as err:
            logger.error("Failed to build citation graph: %s", err)
            raise GraphError("Could not build citation graph") from err

    def compute_jaccard_weights(self, G: nx.Graph) -> nx.Graph:
        """
        Computes Jaccard similarity for each edge and adds it as an attribute.

        Args:
            G: The NetworkX graph to process.

        Returns:
            The modified NetworkX graph.
            
        Raises:
            GraphError: If computation fails.
        """
        try:
            for u, v in G.edges():
                neighbors_u = set(G.neighbors(u))
                neighbors_v = set(G.neighbors(v))
                
                intersection = len(neighbors_u.intersection(neighbors_v))
                union = len(neighbors_u.union(neighbors_v))
                
                jaccard = intersection / union if union > 0 else 0.0
                G[u][v]["jaccard_similarity"] = jaccard
                
            return G
        except Exception as err:
            logger.error("Failed to compute Jaccard weights: %s", err)
            raise GraphError("Could not compute Jaccard weights") from err


class GraphAnalyzer:
    """Analyzes bibliometric graphs for communities, centrality, and structural holes."""

    def detect_communities(self, G: nx.Graph) -> tuple[list[CommunityInfo], float]:
        """
        Detects communities in the graph using the Louvain method.

        Args:
            G: The NetworkX graph.

        Returns:
            A tuple containing a list of CommunityInfo objects and the graph's modularity.
            
        Raises:
            GraphError: If detection fails.
        """
        if len(G) <= 1:
            logger.warning("Graph too small for community detection.")
            return [], 0.0

        try:
            import networkx.algorithms.community as nx_comm
            
            communities = nx_comm.louvain_communities(G, resolution=1.0)
            modularity = nx_comm.modularity(G, communities)
            
            community_infos: list[CommunityInfo] = []
            
            for i, comm_nodes in enumerate(communities):
                subgraph = G.subgraph(comm_nodes)
                size = len(comm_nodes)
                
                internal_edges = subgraph.number_of_edges()
                internal_density = (2 * internal_edges) / (size * (size - 1)) if size > 1 else 0.0
                
                # Get top terms by degree centrality within subgraph
                deg_centrality = nx.degree_centrality(subgraph)
                sorted_terms = sorted(deg_centrality.items(), key=lambda item: item[1], reverse=True)
                top_terms = [node for node, _ in sorted_terms[:10]]
                
                # Set community_id attribute
                for node in comm_nodes:
                    G.nodes[node]["community_id"] = i
                    
                community_infos.append(
                    CommunityInfo(
                        community_id=i,
                        size=size,
                        internal_density=internal_density,
                        top_terms=top_terms,
                        member_nodes=list(comm_nodes),
                        label=f"Community {i}"
                    )
                )
                
            return community_infos, modularity
            
        except Exception as err:
            logger.error("Community detection failed: %s", err)
            raise GraphError("Could not detect communities") from err

    def compute_centrality(self, G: nx.Graph) -> dict[str, dict[str, float]]:
        """
        Computes various centrality measures for nodes in the graph.

        Args:
            G: The NetworkX graph.

        Returns:
            A dictionary mapping node IDs to their centrality measures.
            
        Raises:
            GraphError: If computation fails.
        """
        if not G:
            return {}
            
        results: dict[str, dict[str, float]] = {node: {} for node in G.nodes()}

        try:
            betweenness = nx.betweenness_centrality(G)
            degree = nx.degree_centrality(G)
            pagerank = nx.pagerank(G)
            
            try:
                eigenvector = nx.eigenvector_centrality(G, max_iter=1000)
            except nx.PowerIterationFailedConvergence as err:
                logger.warning("Eigenvector centrality failed to converge. Using degree centrality as fallback: %s", err)
                eigenvector = degree
                
            for node in G.nodes():
                results[node] = {
                    "betweenness": betweenness.get(node, 0.0),
                    "degree": degree.get(node, 0.0),
                    "eigenvector": eigenvector.get(node, 0.0),
                    "pagerank": pagerank.get(node, 0.0),
                }
                
                # Store as node attributes
                for metric, val in results[node].items():
                    G.nodes[node][metric] = val
                    
            return results
            
        except Exception as err:
            logger.error("Centrality computation failed: %s", err)
            raise GraphError("Could not compute centrality") from err

    def find_structural_holes(
        self, G: nx.Graph, communities: list[CommunityInfo], max_edges: int = 2
    ) -> list[StructuralHole]:
        """
        Finds structural holes between communities.

        Args:
            G: The NetworkX graph.
            communities: List of communities detected in the graph.
            max_edges: Maximum inter-cluster edges to be considered a hole.

        Returns:
            A sorted list of StructuralHole objects.
            
        Raises:
            GraphError: If finding holes fails.
        """
        try:
            import networkx.algorithms.structuralholes as nx_sh
            
            try:
                constraints = nx_sh.constraint(G)
                effective_sizes = nx_sh.effective_size(G)
                
                for node in G.nodes():
                    G.nodes[node]["constraint"] = constraints.get(node, 0.0)
                    G.nodes[node]["effective_size"] = effective_sizes.get(node, 0.0)
            except Exception as e:
                logger.warning("Could not compute Burt's constraint or effective size: %s", e)
            
            holes: list[StructuralHole] = []
            
            for c_a, c_b in itertools.combinations(communities, 2):
                inter_edges = 0
                for node_a in c_a.member_nodes:
                    for node_b in c_b.member_nodes:
                        if G.has_edge(node_a, node_b):
                            inter_edges += 1
                            
                if inter_edges <= max_edges:
                    holes.append(
                        StructuralHole(
                            cluster_a=c_a,
                            cluster_b=c_b,
                            inter_cluster_edges=inter_edges
                        )
                    )
                    
            holes.sort(key=lambda h: h.inter_cluster_edges)
            
            if not holes:
                logger.info("No structural holes found.")
                
            return holes
            
        except Exception as err:
            logger.error("Failed to find structural holes: %s", err)
            raise GraphError("Could not find structural holes") from err

    def find_bridge_papers(self, papers: list[Paper], hole: StructuralHole) -> list[Paper]:
        """
        Finds papers that bridge two communities representing a structural hole.

        Args:
            papers: List of papers to search.
            hole: The structural hole to bridge.

        Returns:
            A list of bridging Paper objects.
            
        Raises:
            GraphError: If the search fails.
        """
        try:
            bridge_papers: list[Paper] = []
            
            for paper in papers:
                terms = set()
                if getattr(paper, "mesh_terms", None):
                    terms.update(t.lower().strip() for t in paper.mesh_terms if t.strip())
                if getattr(paper, "keywords", None):
                    terms.update(k.lower().strip() for k in paper.keywords if k.strip())
                if getattr(paper, "concepts", None):
                    terms.update(
                        c["name"].lower().strip() for c in paper.concepts 
                        if c.get("score", 0) > 0.3 and c.get("name", "").strip()
                    )
                
                nodes_a = set(getattr(hole.cluster_a, 'member_nodes', []))
                nodes_b = set(getattr(hole.cluster_b, 'member_nodes', []))
                
                if (terms & nodes_a) and (terms & nodes_b):
                    bridge_papers.append(paper)
                    
            return bridge_papers
        except Exception as err:
            logger.error("Failed to find bridge papers: %s", err)
            raise GraphError("Could not find bridge papers") from err

    def get_bridge_nodes(self, G: nx.Graph) -> list[GraphNode]:
        """
        Finds nodes that act as bridges (high betweenness, low constraint).

        Args:
            G: The NetworkX graph.

        Returns:
            A list of GraphNode objects representing bridges.
            
        Raises:
            GraphError: If finding bridge nodes fails.
        """
        try:
            nodes_data = []
            for node, data in G.nodes(data=True):
                btw = data.get("betweenness", 0.0)
                constr = data.get("constraint", 1.0)
                nodes_data.append((node, btw, constr, data))
                
            if not nodes_data:
                return []
                
            # Threshold: top 10% betweenness, bottom 30% constraint
            nodes_data.sort(key=lambda x: x[1], reverse=True) # Sort by betweenness descending
            btw_threshold_idx = max(1, int(len(nodes_data) * 0.1))
            top_btw_nodes = {n[0] for n in nodes_data[:btw_threshold_idx]}
            
            nodes_data.sort(key=lambda x: x[2]) # Sort by constraint ascending
            constr_threshold_idx = max(1, int(len(nodes_data) * 0.3))
            bottom_constr_nodes = {n[0] for n in nodes_data[:constr_threshold_idx]}
            
            bridge_node_ids = top_btw_nodes & bottom_constr_nodes
            
            bridge_nodes: list[GraphNode] = []
            for node_id in bridge_node_ids:
                data = G.nodes[node_id]
                node_type = data.get("node_type", "mesh")
                if node_type not in ("mesh", "keyword", "concept"):
                    node_type = "mesh"
                bridge_nodes.append(
                    GraphNode(
                        id=str(node_id),
                        label=str(node_id),
                        node_type=node_type,
                        community_id=data.get("community_id") if isinstance(data.get("community_id"), int) else None,
                        paper_count=data.get("paper_count", 0),
                        centrality={
                            "betweenness": data.get("betweenness", 0.0),
                            "degree": data.get("degree", 0.0),
                            "eigenvector": data.get("eigenvector", 0.0),
                            "pagerank": data.get("pagerank", 0.0),
                        },
                        burt_constraint=data.get("constraint"),
                        effective_size=data.get("effective_size"),
                    )
                )
                
            return bridge_nodes
        except Exception as err:
            logger.error("Failed to get bridge nodes: %s", err)
            raise GraphError("Could not get bridge nodes") from err

    def export_graph(self, G: nx.Graph, output_path: str, format: str = 'pyvis') -> str:
        """
        Exports the graph to a file.

        Args:
            G: The NetworkX graph.
            output_path: Path to save the file.
            format: Format to save ('pyvis', 'gexf', 'graphml').

        Returns:
            The output path as a string.
            
        Raises:
            GraphError: If export fails.
        """
        try:
            if format == 'pyvis':
                from pyvis.network import Network
                
                if not output_path.endswith('.html'):
                    output_path += '.html'
                    
                net = Network(notebook=False, directed=G.is_directed())
                
                for node, data in G.nodes(data=True):
                    comm_id = data.get("community_id", "0")
                    size = data.get("paper_count", data.get("degree", 1)) * 5
                    
                    net.add_node(
                        str(node), 
                        label=str(node), 
                        title=str(node), 
                        group=str(comm_id), 
                        size=size
                    )
                    
                for u, v, data in G.edges(data=True):
                    weight = data.get("weight", 1)
                    net.add_edge(str(u), str(v), value=weight, title=f"Weight: {weight}")
                    
                net.toggle_physics(True)
                net.save_graph(output_path)
                
            elif format == 'gexf':
                if not output_path.endswith('.gexf'):
                    output_path += '.gexf'
                nx.write_gexf(G, output_path)
                
            elif format == 'graphml':
                if not output_path.endswith('.graphml'):
                    output_path += '.graphml'
                nx.write_graphml(G, output_path)
                
            else:
                raise ValueError(f"Unsupported format: {format}")
                
            return output_path
        except Exception as err:
            logger.error("Failed to export graph to %s: %s", format, err)
            raise GraphError(f"Could not export graph to {format}") from err
