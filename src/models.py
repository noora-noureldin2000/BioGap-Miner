from __future__ import annotations

from datetime import date, datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Author(BaseModel):
    """Represents an author of a paper."""
    model_config = ConfigDict(populate_by_name=True)

    name: str = Field(description="The name of the author.")
    orcid: str | None = Field(default=None, description="The ORCID of the author.")
    affiliations: list[str] = Field(default_factory=list, description="List of author affiliations.")


class Paper(BaseModel):
    """Harmonized paper record from various sources."""
    model_config = ConfigDict(populate_by_name=True)

    doi: str | None = Field(default=None, description="Digital Object Identifier.")
    pmid: str | None = Field(default=None, description="PubMed ID.")
    openalex_id: str | None = Field(default=None, description="OpenAlex ID.")
    title: str = Field(description="Title of the paper.")
    abstract: str = Field(default="", description="Abstract of the paper.")
    authors: list[Author] = Field(default_factory=list, description="List of authors.")
    mesh_terms: list[str] = Field(default_factory=list, description="MeSH descriptor names.")
    mesh_major_topics: list[str] = Field(default_factory=list, description="MeSH terms that are major topics.")
    keywords: list[str] = Field(default_factory=list, description="Author keywords.")
    concepts: list[dict[str, Any]] = Field(default_factory=list, description="OpenAlex concepts with scores.")
    publication_date: date | None = Field(default=None, description="Publication date.")
    publication_year: int | None = Field(default=None, description="Publication year.")
    citation_count: int = Field(default=0, description="Number of citations.")
    referenced_work_ids: list[str] = Field(default_factory=list, description="IDs of cited papers.")
    source_apis: list[str] = Field(default_factory=list, description="APIs that contributed to this record.")
    journal: str | None = Field(default=None, description="Journal name.")
    grant_ids: list[str] = Field(default_factory=list, description="Grant IDs associated with the paper.")

    @model_validator(mode="after")
    def derive_publication_year(self) -> Paper:
        if self.publication_date is not None and self.publication_year is None:
            self.publication_year = self.publication_date.year
        return self

    @property
    def unique_id(self) -> str | None:
        """Returns DOI if available, else PMID, else openalex_id."""
        if self.doi:
            return self.doi
        if self.pmid:
            return self.pmid
        return self.openalex_id


class GraphNode(BaseModel):
    """Represents a node in the knowledge graph."""
    model_config = ConfigDict(populate_by_name=True)

    id: str = Field(description="The normalized term or concept string.")
    label: str = Field(description="Display label.")
    node_type: Literal["mesh", "keyword", "concept"] = Field(description="Type of the node.")
    community_id: int | None = Field(default=None, description="Community ID the node belongs to.")
    paper_count: int = Field(default=0, description="Number of papers containing this term.")
    centrality: dict[str, float] = Field(default_factory=dict, description="Centrality metrics.")
    burt_constraint: float | None = Field(default=None, description="Burt's constraint.")
    effective_size: float | None = Field(default=None, description="Effective network size.")


class GraphEdge(BaseModel):
    """Represents an edge in the knowledge graph."""
    model_config = ConfigDict(populate_by_name=True)

    source: str = Field(description="Source node ID.")
    target: str = Field(description="Target node ID.")
    weight: int = Field(default=1, description="Co-occurrence count.")
    jaccard_similarity: float | None = Field(default=None, description="Jaccard similarity between nodes.")


class CommunityInfo(BaseModel):
    """Information about a community within the graph."""
    model_config = ConfigDict(populate_by_name=True)

    community_id: int = Field(description="ID of the community.")
    member_nodes: list[str] = Field(description="List of node IDs in the community.")
    size: int = Field(default=0, description="Size of the community (computed).")
    internal_density: float = Field(default=0.0, description="Internal edge density.")
    top_terms: list[str] = Field(default_factory=list, description="Top terms by centrality.")
    label: str = Field(default="", description="Human-readable summary label.")

    @model_validator(mode="after")
    def compute_size(self) -> CommunityInfo:
        if self.member_nodes:
            self.size = len(self.member_nodes)
        return self


class GraphSummary(BaseModel):
    """Summary of the knowledge graph."""
    model_config = ConfigDict(populate_by_name=True)

    total_nodes: int = Field(description="Total number of nodes.")
    total_edges: int = Field(description="Total number of edges.")
    communities: list[CommunityInfo] = Field(description="List of communities.")
    modularity: float = Field(default=0.0, description="Graph modularity score.")
    top_bridge_nodes: list[GraphNode] = Field(default_factory=list, description="High betweenness, low constraint nodes.")


class TopicCluster(BaseModel):
    """Represents a topic cluster of documents."""
    model_config = ConfigDict(populate_by_name=True)

    topic_id: int = Field(description="Topic ID.")
    top_terms: list[str] = Field(description="Top terms for this topic.")
    document_count: int = Field(description="Number of documents in the cluster.")
    representative_docs: list[str] = Field(default_factory=list, description="Short abstract snippets.")
    hierarchical_parent_id: int | None = Field(default=None, description="Parent topic ID if hierarchical.")


class TrendStatus(str, Enum):
    """Status of a topic trend over time."""
    ACCELERATING = "accelerating"
    GROWING = "growing"
    STABLE = "stable"
    DECLINING = "declining"
    STAGNANT = "stagnant"


class TopicTrend(BaseModel):
    """Trend analysis for a specific topic."""
    model_config = ConfigDict(populate_by_name=True)

    topic_id: int = Field(description="Topic ID.")
    topic_label: str = Field(default="", description="Label for the topic.")
    time_window: str = Field(description="Time window (e.g. '2021-2022').")
    volume: int = Field(description="Document count in the window.")
    velocity: float = Field(default=0.0, description="Trend velocity.")
    trend_status: TrendStatus = Field(default=TrendStatus.STABLE, description="Current trend status.")


class ScientometricScore(BaseModel):
    """Scientometric scores for a paper."""
    model_config = ConfigDict(populate_by_name=True)

    paper_id: str = Field(description="DOI or PMID of the paper.")
    disruption_index: float | None = Field(default=None, description="CD_t index, range -1 to 1.")
    sleeping_beauty_coeff: float | None = Field(default=None, description="B_t coefficient.")
    novelty_zscore: float | None = Field(default=None, description="Uzzi atypical combinations z-score.")
    interdisciplinarity: float | None = Field(default=None, description="Rao-Stirling interdisciplinarity.")


class StructuralHole(BaseModel):
    """Represents a structural hole between two communities."""
    model_config = ConfigDict(populate_by_name=True)

    cluster_a: CommunityInfo = Field(description="First community.")
    cluster_b: CommunityInfo = Field(description="Second community.")
    inter_cluster_edges: int = Field(default=0, description="Number of edges between clusters.")
    semantic_similarity: float | None = Field(default=None, description="Semantic similarity.")
    bridge_papers: list[Paper] = Field(default_factory=list, description="Papers bridging the hole.")
    concept_distance: float | None = Field(default=None, description="Distance between concepts.")


class GapType(str, Enum):
    """Types of research gaps."""
    METHODOLOGICAL = "methodological"
    POPULATION_BLINDSPOT = "population_blindspot"
    MECHANISTIC_VOID = "mechanistic_void"
    INTERDISCIPLINARY_BRIDGE = "interdisciplinary_bridge"


class ResearchGap(BaseModel):
    """Identified research gap."""
    model_config = ConfigDict(populate_by_name=True)

    gap_id: str = Field(description="Unique ID for the gap.")
    gap_type: GapType = Field(description="Type of the gap.")
    description: str = Field(description="Description of the gap.")
    evidence_summary: str = Field(description="Summary of evidence.")
    supporting_pmids: list[str] = Field(default_factory=list, description="List of supporting PMIDs.")
    novelty_score: float = Field(default=0.0, description="Novelty score (1-10).")
    feasibility_score: float = Field(default=0.0, description="Feasibility score (1-10).")
    disruption_potential: float = Field(default=0.0, description="Disruption potential.")
    related_structural_hole: StructuralHole | None = Field(default=None, description="Related structural hole.")
    related_trends: list[TopicTrend] = Field(default_factory=list, description="Related topic trends.")


class PICOHypothesis(BaseModel):
    """PICO-formatted research hypothesis."""
    model_config = ConfigDict(populate_by_name=True)

    hypothesis_id: str = Field(description="Unique ID for the hypothesis.")
    gap_id: str = Field(description="References ResearchGap ID.")
    population: str = Field(description="Target population.")
    intervention_or_exposure: str = Field(description="Intervention or exposure.")
    comparator: str = Field(description="Comparator.")
    outcome_primary: str = Field(description="Primary outcome.")
    outcomes_secondary: list[str] = Field(default_factory=list, description="Secondary outcomes.")
    timeframe: str = Field(default="", description="Timeframe.")
    study_design: Literal["RCT", "Prospective_Cohort", "Cross_Sectional", "Systematic_Review", "Meta_Analysis"] = Field(description="Proposed study design.")
    rationale: str = Field(default="", description="Rationale for hypothesis.")
    grounded_citations: dict[str, str] = Field(default_factory=dict, description="PMID -> claim text mapping.")


class PipelineResult(BaseModel):
    """Top-level output container for the pipeline."""
    model_config = ConfigDict(populate_by_name=True)

    query: str = Field(description="The search query.")
    sources_used: list[str] = Field(description="Data sources used.")
    total_papers_ingested: int = Field(description="Total papers ingested.")
    total_papers_after_dedup: int = Field(description="Total papers after deduplication.")
    papers: list[Paper] = Field(default_factory=list, description="List of harmonized papers.")
    graph_summary: GraphSummary | None = Field(default=None, description="Graph summary.")
    topics: list[TopicCluster] = Field(default_factory=list, description="Topic clusters.")
    trends: list[TopicTrend] = Field(default_factory=list, description="Topic trends.")
    scientometric_scores: list[ScientometricScore] = Field(default_factory=list, description="Scientometric scores.")
    structural_holes: list[StructuralHole] = Field(default_factory=list, description="Identified structural holes.")
    research_gaps: list[ResearchGap] = Field(default_factory=list, description="Identified research gaps.")
    hypotheses: list[PICOHypothesis] = Field(default_factory=list, description="Generated hypotheses.")
    run_timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc), description="Pipeline run timestamp.")
    run_duration_seconds: float = Field(default=0.0, description="Duration in seconds.")
