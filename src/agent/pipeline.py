"""Main orchestration pipeline for BioGap-Miner.

Coordinates the full research gap discovery workflow: ingestion,
harmonization, graph construction, topic modeling, scientometric
analysis, gap detection, LLM synthesis, and report generation.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

from src.config import settings
from src.models import (
    Paper,
    PipelineResult,
    StructuralHole,
)
from src.ingestion.ncbi import NCBIClient, NCBIError
from src.ingestion.openalex import OpenAlexClient, OpenAlexError
from src.ingestion.sciencedirect import ScienceDirectClient, ScienceDirectError
from src.ingestion.harmonizer import Harmonizer
from src.analytics.graph import GraphBuilder, GraphAnalyzer, GraphError
from src.analytics.topics import TopicModeler, TrendAnalyzer, TopicModelingError
from src.analytics.scientometrics import ScientometricAnalyzer
from src.agent.synthesizer import Synthesizer, SynthesisError
from src.output.report import ReportGenerator

logger = logging.getLogger(__name__)
console = Console()

__all__ = ["Pipeline", "PipelineError"]


class PipelineError(Exception):
    """Raised when the pipeline encounters a fatal error."""


class Pipeline:
    """Orchestrates the full BioGap-Miner research gap discovery workflow.

    The pipeline runs through these phases:
        1. Ingest papers from configured API sources
        2. Harmonize and deduplicate across sources
        3. Build co-occurrence and citation graphs
        4. Detect communities and structural holes
        5. Model topics dynamically over time
        6. Compute scientometric scores (optional)
        7. Synthesize research gaps via LLM
        8. Generate PICO/PECO hypotheses via LLM
        9. Produce output reports (Markdown, JSON, HTML graph)
    """

    def __init__(
        self,
        sources: list[str] | None = None,
        model: str = "",
        embedding_model: str = "",
        skip_scientometrics: bool = False,
    ) -> None:
        """Initialize the pipeline.

        Args:
            sources: API sources to query. Defaults to all configured sources.
            model: LLM model override. Falls back to settings.
            embedding_model: Sentence-transformer override. Falls back to settings.
            skip_scientometrics: If True, skip CD/Bt/RS calculations for speed.
        """
        self._sources = sources or settings.get_active_sources()
        self._model = model
        self._embedding_model = embedding_model
        self._skip_scientometrics = skip_scientometrics
        self._harmonizer = Harmonizer()

    def run(
        self,
        query: str,
        years_back: int | None = None,
        max_papers: int | None = None,
        output_dir: str = "",
    ) -> PipelineResult:
        """Execute the full pipeline for a research query.

        Args:
            query: Research topic to investigate.
            years_back: How many years back to search. Defaults to settings.
            max_papers: Maximum papers per source. Defaults to settings.
            output_dir: Output directory override.

        Returns:
            PipelineResult containing all analysis outputs.

        Raises:
            PipelineError: If a fatal error prevents pipeline completion.
        """
        if not query.strip():
            raise PipelineError("Query cannot be empty.")

        if not self._sources:
            raise PipelineError(
                "No API sources configured. Set at least one API key in your .env file. "
                "Run `copy .env.example .env` and fill in your credentials."
            )

        years = years_back or settings.default_years_back
        max_p = max_papers or settings.default_max_papers
        start_time = time.time()

        console.print(f"\n[bold cyan]BioGap-Miner[/bold cyan] — Analyzing: [bold]{query}[/bold]\n")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            console=console,
        ) as progress:

            # ── Phase 1: Ingestion ───────────────────────────────────
            task_ingest = progress.add_task("Phase 1: Ingesting papers...", total=len(self._sources))
            all_papers: list[Paper] = []

            for source in self._sources:
                papers = self._ingest_source(source, query, max_p, years)
                all_papers.extend(papers)
                progress.advance(task_ingest)

            if not all_papers:
                logger.warning("No papers retrieved from any source.")
                console.print("[yellow]⚠ No papers found. Try broadening your query.[/yellow]")
                return self._empty_result(query, start_time)

            logger.info("Total papers ingested: %d", len(all_papers))

            # ── Phase 2: Harmonization ───────────────────────────────
            progress.add_task("Phase 2: Harmonizing & deduplicating...", total=None)
            harmonized = self._harmonizer.harmonize(all_papers)
            logger.info("Papers after dedup: %d (removed %d duplicates)",
                        len(harmonized), len(all_papers) - len(harmonized))

            if not harmonized:
                console.print("[yellow]⚠ No papers remained after deduplication.[/yellow]")
                return self._empty_result(query, start_time)

            # ── Phase 3: Graph Construction ──────────────────────────
            progress.add_task("Phase 3: Building bibliometric graphs...", total=None)
            graph_builder = GraphBuilder()
            cooccurrence_graph = graph_builder.build_cooccurrence_graph(harmonized)
            citation_graph = graph_builder.build_citation_graph(harmonized)
            graph_builder.compute_jaccard_weights(cooccurrence_graph)

            # ── Phase 4: Network Analysis ────────────────────────────
            progress.add_task("Phase 4: Analyzing network structure...", total=None)
            analyzer = GraphAnalyzer()
            communities, modularity = analyzer.detect_communities(cooccurrence_graph)
            centrality = analyzer.compute_centrality(cooccurrence_graph)
            structural_holes = analyzer.find_structural_holes(cooccurrence_graph, communities)
            bridge_nodes = analyzer.get_bridge_nodes(cooccurrence_graph)

            # Find bridge papers for each structural hole
            for hole in structural_holes:
                hole.bridge_papers = analyzer.find_bridge_papers(harmonized, hole)

            from src.models import GraphSummary, GraphNode
            graph_summary = GraphSummary(
                total_nodes=cooccurrence_graph.number_of_nodes(),
                total_edges=cooccurrence_graph.number_of_edges(),
                communities=communities,
                modularity=modularity,
                top_bridge_nodes=bridge_nodes,
            )

            # ── Phase 5: Topic Modeling ──────────────────────────────
            progress.add_task("Phase 5: Dynamic topic modeling...", total=None)
            topic_modeler = TopicModeler(embedding_model=self._embedding_model)
            try:
                topic_assignments, topic_clusters = topic_modeler.fit(harmonized)
                topics_over_time_raw = topic_modeler.topics_over_time(harmonized)
            except TopicModelingError as e:
                logger.warning("Topic modeling failed, continuing without: %s", e)
                topic_clusters = []
                topics_over_time_raw = []

            # ── Phase 6: Trend Analysis ──────────────────────────────
            progress.add_task("Phase 6: Classifying topic trends...", total=None)
            trend_analyzer = TrendAnalyzer()
            if topics_over_time_raw:
                trends_dict = trend_analyzer.compute_velocity(topics_over_time_raw)
                trends_dict = trend_analyzer.classify_trends(trends_dict)
                all_trends = trend_analyzer.get_all_trends_flat(trends_dict)
            else:
                all_trends = []

            # ── Phase 7: Scientometrics (optional) ───────────────────
            scientometric_scores = []
            if not self._skip_scientometrics:
                progress.add_task("Phase 7: Computing scientometric scores...", total=None)
                try:
                    sci_analyzer = ScientometricAnalyzer()
                    scientometric_scores = sci_analyzer.score_papers(harmonized)
                except Exception as e:
                    logger.warning("Scientometric analysis failed, continuing without: %s", e)
            else:
                logger.info("Scientometric analysis skipped (--skip-scientometrics).")

            # ── Phase 8: LLM Gap Synthesis ───────────────────────────
            progress.add_task("Phase 8: Synthesizing research gaps...", total=None)
            synthesizer = Synthesizer(model=self._model)
            bridge_papers = []
            for hole in structural_holes:
                bridge_papers.extend(hole.bridge_papers)

            corpus_stats = {
                "total_papers": len(harmonized),
                "sources": self._sources,
                "years_back": years,
                "query": query,
            }

            try:
                research_gaps = synthesizer.analyze_gaps(
                    structural_holes=structural_holes,
                    topic_trends=all_trends,
                    scientometric_scores=scientometric_scores,
                    bridge_papers=bridge_papers,
                    corpus_stats=corpus_stats,
                )
            except SynthesisError as e:
                logger.error("Gap synthesis failed: %s", e)
                research_gaps = []

            # ── Phase 9: PICO Hypothesis Generation ──────────────────
            progress.add_task("Phase 9: Generating PICO hypotheses...", total=None)
            hypotheses = []
            if research_gaps:
                try:
                    research_gaps = synthesizer.score_feasibility(research_gaps, harmonized)
                    hypotheses = synthesizer.generate_hypotheses(research_gaps, harmonized)
                except SynthesisError as e:
                    logger.error("Hypothesis generation failed: %s", e)

            # ── Phase 10: Report Generation ──────────────────────────
            progress.add_task("Phase 10: Generating reports...", total=None)
            duration = time.time() - start_time

            result = PipelineResult(
                query=query,
                sources_used=self._sources,
                total_papers_ingested=len(all_papers),
                total_papers_after_dedup=len(harmonized),
                papers=harmonized,
                graph_summary=graph_summary,
                topics=topic_clusters,
                trends=all_trends,
                scientometric_scores=scientometric_scores,
                structural_holes=structural_holes,
                research_gaps=research_gaps,
                hypotheses=hypotheses,
                run_timestamp=datetime.now(timezone.utc),
                run_duration_seconds=round(duration, 2),
            )

            report_gen = ReportGenerator(output_dir=output_dir)
            try:
                output_files = report_gen.generate_all(result, graph=cooccurrence_graph)
                for fmt, path in output_files.items():
                    console.print(f"  [green]✓[/green] {fmt}: {path}")
            except Exception as e:
                logger.error("Report generation failed: %s", e)

        # ── Summary ──────────────────────────────────────────────
        console.print(f"\n[bold green]✓ Pipeline complete[/bold green] in {duration:.1f}s")
        console.print(f"  Papers: {len(harmonized)} | "
                      f"Communities: {len(communities)} | "
                      f"Topics: {len(topic_clusters)} | "
                      f"Gaps: {len(research_gaps)} | "
                      f"Hypotheses: {len(hypotheses)}")

        return result

    def _ingest_source(
        self, source: str, query: str, max_papers: int, years_back: int
    ) -> list[Paper]:
        """Ingest papers from a single source.

        Args:
            source: Source identifier ('ncbi', 'openalex', 'elsevier').
            query: Search query.
            max_papers: Maximum papers to retrieve.
            years_back: Years back to search.

        Returns:
            List of Paper objects from the source.
        """
        if source == "ncbi":
            return self._ingest_ncbi(query, max_papers, years_back)
        if source == "openalex":
            return self._ingest_openalex(query, max_papers, years_back)
        if source == "elsevier":
            return self._ingest_elsevier(query, max_papers)

        logger.warning("Unknown source '%s', skipping.", source)
        return []

    def _ingest_ncbi(self, query: str, max_papers: int, years_back: int) -> list[Paper]:
        """Ingest papers from NCBI PubMed.

        Args:
            query: PubMed search query.
            max_papers: Maximum results.
            years_back: Years back to search.

        Returns:
            List of Paper objects.
        """
        try:
            client = NCBIClient()
            return client.search_and_fetch(query, max_results=max_papers, years_back=years_back)
        except Exception as e:
            logger.error("NCBI ingestion failed: %s", e)
            console.print(f"  [red]✗[/red] NCBI: {e}")
            return []

    def _ingest_openalex(self, query: str, max_papers: int, years_back: int) -> list[Paper]:
        """Ingest papers from OpenAlex.

        Args:
            query: Search query.
            max_papers: Maximum results.
            years_back: Years back to search.

        Returns:
            List of Paper objects.
        """
        from_year = datetime.now().year - years_back
        try:
            with OpenAlexClient() as client:
                return client.search(query, max_results=max_papers, from_year=from_year)
        except OpenAlexError as e:
            logger.error("OpenAlex ingestion failed: %s", e)
            console.print(f"  [red]✗[/red] OpenAlex: {e}")
            return []

    def _ingest_elsevier(self, query: str, max_papers: int) -> list[Paper]:
        """Ingest papers from Elsevier ScienceDirect.

        Args:
            query: Search query.
            max_papers: Maximum results.

        Returns:
            List of Paper objects.
        """
        try:
            client = ScienceDirectClient()
            return client.search_and_fetch(query, max_results=min(max_papers, 100))
        except ScienceDirectError as e:
            logger.error("ScienceDirect ingestion failed: %s", e)
            console.print(f"  [red]✗[/red] ScienceDirect: {e}")
            return []
        finally:
            if "client" in locals():
                client.close()

    def _empty_result(self, query: str, start_time: float) -> PipelineResult:
        """Create an empty PipelineResult when no data is available.

        Args:
            query: The original search query.
            start_time: Pipeline start timestamp.

        Returns:
            PipelineResult with zero data.
        """
        return PipelineResult(
            query=query,
            sources_used=self._sources,
            total_papers_ingested=0,
            total_papers_after_dedup=0,
            run_duration_seconds=round(time.time() - start_time, 2),
        )
