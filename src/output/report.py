from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from src.models import (
    GraphSummary,
    Paper,
    PICOHypothesis,
    PipelineResult,
    ResearchGap,
    StructuralHole,
    TopicTrend,
    TrendStatus,
)

logger = logging.getLogger(__name__)


class ReportError(Exception):
    """Raised when report generation fails."""


class ReportGenerator:
    """Generates output reports in multiple formats from pipeline results.
    
    Attributes:
        output_dir (Path): The directory where reports will be saved.
    """

    def __init__(self, output_dir: str = "") -> None:
        """Initializes the ReportGenerator.
        
        Args:
            output_dir (str, optional): The path to the output directory. 
                Defaults to "output" if not provided (or falls back to settings).
        """
        try:
            from src.config import settings
            default_dir = getattr(settings, "output_dir", "output")
        except ImportError:
            default_dir = "output"

        self.output_dir = Path(output_dir) if output_dir else Path(default_dir)
        
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            logger.info("Output directory initialized at %s", self.output_dir)
        except OSError as e:
            logger.error("Failed to create output directory %s: %s", self.output_dir, e)
            raise ReportError(f"Failed to create output directory: {e}") from e

    def _slugify(self, query: str) -> str:
        """Converts a query to a filesystem-safe slug.
        
        Args:
            query (str): The query string to slugify.
            
        Returns:
            str: The slugified string.
        """
        slug = query.lower()
        slug = re.sub(r'[^a-z0-9]+', '_', slug)
        slug = slug.strip('_')
        return slug[:50] or "report"

    def _trend_emoji(self, status: TrendStatus) -> str:
        """Returns the corresponding emoji for a given trend status.
        
        Args:
            status (TrendStatus): The trend status.
            
        Returns:
            str: An emoji representing the status.
        """
        # Assume TrendStatus is an Enum or similar string-like type
        status_str = str(status).lower()
        if "accelerating" in status_str:
            return "🚀"
        if "growing" in status_str:
            return "📈"
        if "stable" in status_str:
            return "➡️"
        if "declining" in status_str:
            return "📉"
        if "stagnant" in status_str:
            return "💤"
        return "❓"

    def _score_bar(self, score: float, max_score: float = 10.0) -> str:
        """Returns a text progress bar representing a score.
        
        Args:
            score (float): The score to represent.
            max_score (float, optional): The maximum possible score. Defaults to 10.0.
            
        Returns:
            str: The progress bar string.
        """
        if max_score <= 0:
            return f"[?] {score}"
            
        filled_chars = 10
        ratio = max(0.0, min(1.0, score / max_score))
        filled = int(round(ratio * filled_chars))
        empty = filled_chars - filled
        
        bar = "█" * filled + "░" * empty
        return f"[{bar}] {score:.1f}/{max_score:.1f}"

    def to_markdown(self, result: PipelineResult) -> str:
        """Generates a comprehensive Markdown report from the pipeline result.
        
        Args:
            result (PipelineResult): The result from the pipeline.
            
        Returns:
            str: The file path to the generated markdown report.
            
        Raises:
            ReportError: If writing the file fails.
        """
        if not result or not result.query:
            raise ReportError("PipelineResult is invalid or missing query.")

        sources_str = ", ".join(result.sources_used) if result.sources_used else "N/A"
        lines = [
            "# BioGap-Miner Analysis Report",
            "",
            "## 1. Landscape Overview",
            f"- **Query**: {result.query}",
            f"- **Sources**: {sources_str}",
            f"- **Total Papers Ingested**: {result.total_papers_ingested}",
            f"- **Total Papers after Deduplication**: {result.total_papers_after_dedup}",
            f"- **Run Timestamp**: {result.run_timestamp}",
            f"- **Duration**: {result.run_duration_seconds:.1f} seconds",
            ""
        ]

        if result.graph_summary:
            gs = result.graph_summary
            lines.extend([
                "## 2. Bibliometric Network Summary",
                f"- **Total Nodes**: {gs.total_nodes}",
                f"- **Total Edges**: {gs.total_edges}",
                f"- **Modularity**: {gs.modularity:.3f}",
                "",
                "### Communities",
                "| ID | Size | Top Terms | Density |",
                "|---|---|---|---|"
            ])
            if gs.communities:
                for comm in gs.communities:
                    top_terms_str = ", ".join(comm.top_terms) if comm.top_terms else "N/A"
                    lines.append(f"| {comm.community_id} | {comm.size} | {top_terms_str} | {comm.internal_density:.3f} |")
            
            lines.extend([
                "",
                "### Bridge Nodes",
                "| Node | Betweenness | Constraint |",
                "|---|---|---|"
            ])
            if gs.top_bridge_nodes:
                for bn in gs.top_bridge_nodes:
                    btw = bn.centrality.get("betweenness", 0.0) if bn.centrality else 0.0
                    constr = bn.burt_constraint if bn.burt_constraint is not None else 0.0
                    lines.append(f"| {bn.id} | {btw:.3f} | {constr:.3f} |")
            lines.append("")

        if result.topics:
            lines.extend([
                "## 3. Topic Analysis",
                "| ID | Top Terms | Document Count |",
                "|---|---|---|"
            ])
            for t in result.topics:
                lines.append(f"| {t.topic_id} | {', '.join(t.top_terms)} | {t.document_count} |")
            lines.append("")

        if result.trends:
            lines.extend([
                "## 4. Trend Analysis",
                "| Status | Topic | Window | Volume | Velocity |",
                "|---|---|---|---|---|"
            ])
            for trend in result.trends:
                status_val = trend.trend_status.value if hasattr(trend.trend_status, "value") else str(trend.trend_status)
                emoji = self._trend_emoji(status_val)
                lines.append(f"| {emoji} | {trend.topic_label or trend.topic_id} | {trend.time_window} | {trend.volume} | {trend.velocity:.3f} |")
            lines.append("")

        if result.structural_holes:
            lines.extend([
                "## 5. Structural Holes"
            ])
            for idx, hole in enumerate(result.structural_holes, 1):
                terms_a = ", ".join(hole.cluster_a.top_terms) if hole.cluster_a.top_terms else f"Cluster {hole.cluster_a.community_id}"
                terms_b = ", ".join(hole.cluster_b.top_terms) if hole.cluster_b.top_terms else f"Cluster {hole.cluster_b.community_id}"
                lines.append(f"### Hole {idx}")
                lines.append(f"- **Cluster A terms**: {terms_a}")
                lines.append(f"- **Cluster B terms**: {terms_b}")
                lines.append(f"- **Inter-cluster edges**: {hole.inter_cluster_edges}")
                if hole.bridge_papers:
                    titles = [p.title for p in hole.bridge_papers if p.title]
                    lines.append(f"- **Bridge papers**: {', '.join(titles[:5])}")
                lines.append("")

        if result.research_gaps:
            lines.extend([
                "## 6. Research Gaps"
            ])
            for idx, gap in enumerate(result.research_gaps, 1):
                gap_type_str = gap.gap_type.value if hasattr(gap.gap_type, "value") else str(gap.gap_type)
                lines.append(f"### G{idx} ({gap.gap_id}): {gap_type_str}")
                lines.append(f"- **Description**: {gap.description}")
                lines.append(f"- **Evidence**: {gap.evidence_summary}")
                lines.append(f"- **Novelty**: {self._score_bar(gap.novelty_score)}")
                lines.append(f"- **Feasibility**: {self._score_bar(gap.feasibility_score)}")
                if gap.supporting_pmids:
                    lines.append(f"- **Supporting PMIDs**: {', '.join(gap.supporting_pmids)}")
                lines.append("")

        if result.hypotheses:
            lines.extend([
                "## 7. PICO/PECO Hypotheses"
            ])
            for idx, hyp in enumerate(result.hypotheses, 1):
                lines.extend([
                    f"### Hypothesis {idx} ({hyp.hypothesis_id} - Addressing {hyp.gap_id})",
                    "| Field | Value |",
                    "|---|---|",
                    f"| Population | {hyp.population} |",
                    f"| Intervention/Exposure | {hyp.intervention_or_exposure} |",
                    f"| Comparison | {hyp.comparator} |",
                    f"| Primary Outcome | {hyp.outcome_primary} |",
                    f"| Study Design | {hyp.study_design} |",
                    ""
                ])
                if hyp.grounded_citations:
                    citations_str = "; ".join(f"[{pmid}]: {claim}" for pmid, claim in hyp.grounded_citations.items())
                    lines.append(f"**Grounded Citations**: {citations_str}")
                lines.append("")

        lines.extend([
            "## 8. Methodology Notes",
            f"- **Sources**: {sources_str}"
        ])

        content = "\n".join(lines)
        slug = self._slugify(result.query)
        file_path = self.output_dir / f"{slug}_report.md"
        
        try:
            file_path.write_text(content, encoding="utf-8")
            logger.info("Markdown report written to %s", file_path)
            return str(file_path)
        except OSError as e:
            logger.error("Failed to write Markdown report to %s: %s", file_path, e)
            raise ReportError(f"Failed to write Markdown report: {e}") from e

    def to_json(self, result: PipelineResult) -> str:
        """Serializes the pipeline result to JSON and saves it.
        
        Args:
            result (PipelineResult): The result from the pipeline.
            
        Returns:
            str: The file path to the generated JSON report.
            
        Raises:
            ReportError: If writing the file fails.
        """
        if not result or not result.query:
            raise ReportError("PipelineResult is invalid or missing query.")
            
        slug = self._slugify(result.query)
        file_path = self.output_dir / f"{slug}_results.json"
        
        try:
            # Assumes result is a Pydantic model
            json_content = result.model_dump_json(indent=2)
            file_path.write_text(json_content, encoding="utf-8")
            logger.info("JSON results written to %s", file_path)
            return str(file_path)
        except (OSError, AttributeError, TypeError) as e:
            logger.error("Failed to write JSON results to %s: %s", file_path, e)
            raise ReportError(f"Failed to write JSON report: {e}") from e

    def to_html_graph(self, result: PipelineResult, graph: Any = None) -> str:
        """Generates an HTML summary page, optionally with an interactive graph.
        
        Args:
            result (PipelineResult): The result from the pipeline.
            graph (Any, optional): NetworkX graph object. Defaults to None.
            
        Returns:
            str: The file path to the generated HTML page.
            
        Raises:
            ReportError: If writing the file fails.
        """
        if not result or not result.query:
            raise ReportError("PipelineResult is invalid or missing query.")
            
        slug = self._slugify(result.query)
        file_path = self.output_dir / f"{slug}_graph.html"
        
        try:
            if graph:
                # Placeholder for pyvis graph generation
                try:
                    from pyvis.network import Network
                    net = Network(height="750px", width="100%", bgcolor="#222222", font_color="white")
                    net.from_nx(graph)
                    net.save_graph(str(file_path))
                    logger.info("Interactive pyvis graph written to %s", file_path)
                    return str(file_path)
                except ImportError:
                    logger.warning("pyvis not installed. Falling back to simple HTML.")

            # Simple HTML summary fallback
            html_content = f"""<!DOCTYPE html>
<html>
<head>
    <title>BioGap-Miner Graph Summary</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; }}
        table {{ border-collapse: collapse; width: 100%; margin-bottom: 20px; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #f2f2f2; }}
    </style>
</head>
<body>
    <h1>Graph Summary for {result.query}</h1>
    <p>No interactive graph provided. Please review the network summary below.</p>
</body>
</html>"""
            file_path.write_text(html_content, encoding="utf-8")
            logger.info("HTML summary written to %s", file_path)
            return str(file_path)
            
        except OSError as e:
            logger.error("Failed to write HTML graph to %s: %s", file_path, e)
            raise ReportError(f"Failed to write HTML graph: {e}") from e

    def generate_all(self, result: PipelineResult, graph: Any = None) -> dict[str, str]:
        """Generates all output formats (Markdown, JSON, HTML).
        
        Args:
            result (PipelineResult): The result from the pipeline.
            graph (Any, optional): NetworkX graph object. Defaults to None.
            
        Returns:
            dict[str, str]: A dictionary mapping format to file path.
        """
        output_files = {}
        
        try:
            output_files["markdown"] = self.to_markdown(result)
            output_files["json"] = self.to_json(result)
            output_files["html"] = self.to_html_graph(result, graph)
            
            logger.info("Generated all reports successfully: %s", output_files)
        except ReportError as e:
            logger.error("Failed during generate_all: %s", e)
            
        return output_files
