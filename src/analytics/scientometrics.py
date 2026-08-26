from __future__ import annotations

import logging
import statistics
from typing import Any

from src.models import Paper, ScientometricScore
from src.config import settings

logger = logging.getLogger(__name__)

__all__ = [
    "ScientometricError",
    "ScientometricAnalyzer",
]


class ScientometricError(Exception):
    """Raised when scientometric analysis operations fail."""
    pass


class ScientometricAnalyzer:
    """Computes science-of-science metrics for research papers.
    
    Implements:
    - Disruption Index (CD_t) from Wu, Wang & Evans (2019)
    - Sleeping Beauty Coefficient (B_t) from Ke et al. (2015)
    - Rao-Stirling Interdisciplinarity Index
    """

    def compute_disruption_index(self, focal_paper: Paper, all_papers: list[Paper]) -> float:
        """Computes the disruption index (CD_t) for a focal paper.

        Args:
            focal_paper: The paper to compute the disruption index for.
            all_papers: A list of all available papers to build citation context.

        Returns:
            float: Disruption index between -1.0 and 1.0.
            
        Raises:
            ScientometricError: If there's an error during computation.
        """
        try:
            if not focal_paper.referenced_work_ids:
                return 0.0

            citing_papers = [
                p for p in all_papers
                if p.unique_id != focal_paper.unique_id and focal_paper.unique_id in p.referenced_work_ids
            ]

            if not citing_papers:
                return 0.0

            focal_references_set = set(focal_paper.referenced_work_ids)
            
            # n_i: cites focal but NO focal references
            n_i = 0
            # n_j: cites focal AND at least one focal reference
            n_j = 0
            
            for citing in citing_papers:
                citing_references = set(citing.referenced_work_ids)
                if citing_references.isdisjoint(focal_references_set):
                    n_i += 1
                else:
                    n_j += 1
                    
            # n_k: cites focal references but NOT focal
            n_k = 0
            for paper in all_papers:
                if paper.unique_id == focal_paper.unique_id:
                    continue
                paper_refs = set(paper.referenced_work_ids)
                if focal_paper.unique_id not in paper_refs and not paper_refs.isdisjoint(focal_references_set):
                    n_k += 1

            denominator = n_i + n_j + n_k
            if denominator > 0:
                return (n_i - n_j) / denominator
            return 0.0

        except Exception as err:
            logger.error("Failed to compute disruption index for paper %s: %s", focal_paper.unique_id, err)
            raise ScientometricError(f"Disruption index computation failed for {focal_paper.unique_id}") from err

    def compute_sleeping_beauty(self, paper: Paper, citation_counts_by_year: dict[int, int]) -> float:
        """Computes the Sleeping Beauty Coefficient (B_t) for a paper.

        Args:
            paper: The paper to analyze.
            citation_counts_by_year: A dictionary mapping year to citation count in that year.

        Returns:
            float: Sleeping Beauty Coefficient.
            
        Raises:
            ScientometricError: If there's an error during computation.
        """
        try:
            if not citation_counts_by_year:
                return 0.0

            years = sorted(citation_counts_by_year.keys())
            if not years:
                return 0.0

            t_0 = years[0]
            
            max_citations = -1
            t_m = t_0
            for year, count in citation_counts_by_year.items():
                if count > max_citations:
                    max_citations = count
                    t_m = year
            
            if t_m == t_0:
                return 0.0

            c_0 = citation_counts_by_year.get(t_0, 0)
            c_m = max_citations
            
            b_t = 0.0
            for t in range(t_0, t_m + 1):
                c_t = citation_counts_by_year.get(t, 0)
                expected_citations = ((c_m - c_0) / (t_m - t_0)) * (t - t_0) + c_0
                b_t += (expected_citations - c_t) / max(1, c_t)

            return b_t

        except Exception as err:
            logger.error("Failed to compute sleeping beauty coefficient for paper %s: %s", paper.unique_id, err)
            raise ScientometricError(f"Sleeping beauty computation failed for {paper.unique_id}") from err

    def compute_rao_stirling(
        self, 
        paper: Paper, 
        field_assignments: dict[str, str], 
        field_distance_matrix: dict[tuple[str, str], float]
    ) -> float:
        """Computes the Rao-Stirling Interdisciplinarity Index for a paper.

        Args:
            paper: The paper to analyze.
            field_assignments: Dictionary mapping referenced paper IDs to field names.
            field_distance_matrix: Dictionary mapping pairs of fields to their distance.

        Returns:
            float: Rao-Stirling index.
            
        Raises:
            ScientometricError: If there's an error during computation.
        """
        try:
            if not paper.referenced_work_ids:
                return 0.0

            fields = [field_assignments.get(ref_id) for ref_id in paper.referenced_work_ids if field_assignments.get(ref_id)]
            
            if not fields:
                return 0.0

            total_refs = len(fields)
            field_counts = {}
            for f in fields:
                field_counts[f] = field_counts.get(f, 0) + 1

            proportions = {f: count / total_refs for f, count in field_counts.items()}
            
            if len(proportions) <= 1:
                return 0.0

            rs_index = 0.0
            field_list = list(proportions.keys())
            
            for i, field_i in enumerate(field_list):
                for j in range(i + 1, len(field_list)):
                    field_j = field_list[j]
                    
                    distance = field_distance_matrix.get((field_i, field_j))
                    if distance is None:
                        distance = field_distance_matrix.get((field_j, field_i), 1.0)
                        
                    p_i = proportions[field_i]
                    p_j = proportions[field_j]
                    
                    rs_index += distance * p_i * p_j * 2  # Multiply by 2 for all pairs where i != j

            return rs_index

        except Exception as err:
            logger.error("Failed to compute rao-stirling index for paper %s: %s", paper.unique_id, err)
            raise ScientometricError(f"Rao-Stirling index computation failed for {paper.unique_id}") from err

    def score_papers(
        self, 
        papers: list[Paper], 
        all_papers: list[Paper] | None = None, 
        citation_history: dict[str, dict[int, int]] | None = None
    ) -> list[ScientometricScore]:
        """Computes scientometric scores for a batch of papers.

        Args:
            papers: List of papers to score.
            all_papers: List of all papers for context (defaults to papers).
            citation_history: Mapping of paper ID to year-by-year citations.

        Returns:
            list[ScientometricScore]: Computed scores for each paper.
            
        Raises:
            ScientometricError: If a batch scoring error occurs.
        """
        try:
            context_papers = all_papers if all_papers is not None else papers
            scores = []

            for i, paper in enumerate(papers):
                disruption_index = 0.0
                sleeping_beauty = 0.0
                
                try:
                    disruption_index = self.compute_disruption_index(paper, context_papers)
                except ScientometricError as err:
                    logger.warning("Could not compute disruption index for %s: %s", paper.unique_id, err)
                    
                if citation_history and paper.unique_id in citation_history:
                    try:
                        sleeping_beauty = self.compute_sleeping_beauty(paper, citation_history[paper.unique_id])
                    except ScientometricError as err:
                        logger.warning("Could not compute sleeping beauty for %s: %s", paper.unique_id, err)
                        
                scores.append(
                    ScientometricScore(
                        paper_id=paper.unique_id,
                        disruption_index=disruption_index,
                        sleeping_beauty_coeff=sleeping_beauty,
                        rao_stirling_index=0.0
                    )
                )

                if (i + 1) % 100 == 0:
                    logger.info("Scored %d/%d papers", i + 1, len(papers))

            return scores

        except Exception as err:
            logger.error("Batch scoring failed: %s", err)
            raise ScientometricError("Failed to score batch of papers") from err

    def find_disruptive_underexplored(
        self, 
        scores: list[ScientometricScore], 
        papers: list[Paper], 
        cd_threshold: float | None = None
    ) -> list[tuple[Paper, ScientometricScore]]:
        """Finds highly disruptive papers that have low overall citations.

        Args:
            scores: List of computed scores.
            papers: List of corresponding papers.
            cd_threshold: Threshold for disruption index.

        Returns:
            list[tuple[Paper, ScientometricScore]]: Sorted list of disruptive underexplored papers.
            
        Raises:
            ScientometricError: If an error occurs during filtering.
        """
        try:
            threshold = cd_threshold if cd_threshold is not None else getattr(settings, "disruption_cd_threshold", 0.5)
            
            paper_dict = {p.unique_id: p for p in papers}
            valid_scores = [s for s in scores if s.paper_id in paper_dict and s.disruption_index is not None and s.disruption_index > threshold]
            
            if not valid_scores:
                return []
                
            citations = [paper_dict[s.paper_id].citation_count for s in valid_scores if getattr(paper_dict[s.paper_id], "citation_count", None) is not None]
            
            if not citations:
                return []
                
            median_citations = statistics.median(citations)
            
            results = []
            for score in valid_scores:
                paper = paper_dict[score.paper_id]
                cit_count = getattr(paper, "citation_count", 0)
                if cit_count <= median_citations:
                    results.append((paper, score))
                    
            results.sort(key=lambda x: x[1].disruption_index or 0.0, reverse=True)
            return results

        except Exception as err:
            logger.error("Failed to find disruptive underexplored papers: %s", err)
            raise ScientometricError("Failed to filter disruptive papers") from err

    def find_sleeping_beauties(
        self, 
        scores: list[ScientometricScore], 
        papers: list[Paper], 
        beauty_threshold: float = 100.0
    ) -> list[tuple[Paper, ScientometricScore]]:
        """Finds papers exhibiting delayed recognition.

        Args:
            scores: List of computed scores.
            papers: List of corresponding papers.
            beauty_threshold: Minimum Sleeping Beauty coefficient to filter.

        Returns:
            list[tuple[Paper, ScientometricScore]]: Sorted list of sleeping beauties.
            
        Raises:
            ScientometricError: If an error occurs during filtering.
        """
        try:
            paper_dict = {p.unique_id: p for p in papers}
            results = []
            
            for score in scores:
                if score.paper_id in paper_dict and score.sleeping_beauty_coeff is not None and score.sleeping_beauty_coeff > beauty_threshold:
                    results.append((paper_dict[score.paper_id], score))
                    
            results.sort(key=lambda x: x[1].sleeping_beauty_coeff, reverse=True)
            return results

        except Exception as err:
            logger.error("Failed to find sleeping beauties: %s", err)
            raise ScientometricError("Failed to filter sleeping beauties") from err
