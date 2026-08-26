from __future__ import annotations

import difflib
import logging
import re
from collections import defaultdict
from typing import Any

from src.config import settings
from src.models import Paper

logger = logging.getLogger(__name__)


class Harmonizer:
    """Deduplicates and merges paper records from multiple API sources."""

    def __init__(self, title_similarity_threshold: float = 0.90):
        """Initialize the Harmonizer.

        Args:
            title_similarity_threshold: Threshold for fuzzy title matching (0.0 to 1.0).
        """
        self.title_similarity_threshold = getattr(
            settings, "title_similarity_threshold", title_similarity_threshold
        )

    def _normalize_title(self, title: str) -> str:
        """Normalize a title for comparison purposes.

        Args:
            title: The raw title string.

        Returns:
            The normalized title.
        """
        if not title:
            return ""
        # Lowercase
        normalized = title.lower()
        # Remove punctuation and extra whitespace
        normalized = re.sub(r"[^\w\s]", "", normalized)
        normalized = re.sub(r"\s+", " ", normalized).strip()
        return normalized

    def _title_similarity(self, title_a: str, title_b: str) -> float:
        """Calculate the character-level similarity between two normalized titles.

        Args:
            title_a: First title.
            title_b: Second title.

        Returns:
            A float between 0.0 and 1.0 representing the similarity ratio.
        """
        if not title_a or not title_b:
            return 0.0
        matcher = difflib.SequenceMatcher(None, title_a, title_b)
        return matcher.ratio()

    def deduplicate(self, papers: list[Paper]) -> list[list[Paper]]:
        """Group duplicate papers together based on DOI and title similarity.

        Args:
            papers: A list of Paper objects.

        Returns:
            A list of groups, where each group is a list of duplicate Paper objects.
        """
        groups: list[list[Paper]] = []
        
        # Pass 1: Group by DOI
        doi_groups: dict[str, list[Paper]] = defaultdict(list)
        no_doi_papers: list[Paper] = []
        
        for paper in papers:
            if paper.doi:
                doi = paper.doi.strip().lower()
                doi_groups[doi].append(paper)
            else:
                no_doi_papers.append(paper)
                
        groups.extend(doi_groups.values())
        
        # Pass 2: Fuzzy match on title for papers without a DOI
        # (or compare them against existing groups)
        for paper in no_doi_papers:
            norm_title = self._normalize_title(paper.title)
            if not norm_title:
                groups.append([paper])
                continue
                
            matched = False
            for group in groups:
                # Compare with the first paper in the group
                group_title = self._normalize_title(group[0].title)
                if self._title_similarity(norm_title, group_title) >= self.title_similarity_threshold:
                    group.append(paper)
                    matched = True
                    break
                    
            if not matched:
                groups.append([paper])
                
        return groups

    def merge_records(self, duplicates: list[Paper]) -> Paper:
        """Merge a group of duplicate Paper objects into a single Paper.

        Args:
            duplicates: A list of Paper objects representing the same work.

        Returns:
            A single merged Paper object.
        """
        if not duplicates:
            raise ValueError("Cannot merge empty list of duplicates")
            
        if len(duplicates) == 1:
            return duplicates[0]
            
        # Initialize with the first paper's data
        merged = duplicates[0].model_copy(deep=True)
        
        all_mesh_terms = set(merged.mesh_terms or [])
        all_mesh_major = set(merged.mesh_major_topics or [])
        all_keywords = set(merged.keywords or [])
        # Concepts are dicts, deduplicate by id or name
        concepts_map = {}
        for c in (merged.concepts or []):
            if isinstance(c, dict):
                key = c.get("id") or c.get("name")
                if key:
                    concepts_map[key] = c

        all_sources = set(merged.source_apis or [])
        all_ref_ids = set(merged.referenced_work_ids or [])
        all_grants = set(merged.grant_ids or [])
        
        # For authors, we want to deduplicate by name (simple approach)
        author_names = {a.name for a in (merged.authors or []) if a.name}
        merged_authors = list(merged.authors or [])
        
        for paper in duplicates[1:]:
            # Keep the longest abstract
            if paper.abstract and (not merged.abstract or len(paper.abstract) > len(merged.abstract)):
                merged.abstract = paper.abstract
                
            # Prefer non-empty title if current is empty
            if not merged.title and paper.title:
                merged.title = paper.title
                
            # Collect lists
            if paper.mesh_terms:
                all_mesh_terms.update(paper.mesh_terms)
            if paper.mesh_major_topics:
                all_mesh_major.update(paper.mesh_major_topics)
            if paper.keywords:
                all_keywords.update(paper.keywords)
            if paper.concepts:
                for c in paper.concepts:
                    if isinstance(c, dict):
                        key = c.get("id") or c.get("name")
                        if key and key not in concepts_map:
                            concepts_map[key] = c
            if paper.source_apis:
                all_sources.update(paper.source_apis)
            if paper.referenced_work_ids:
                all_ref_ids.update(paper.referenced_work_ids)
            if paper.grant_ids:
                all_grants.update(paper.grant_ids)
                
            # Max citation count
            if paper.citation_count is not None:
                if merged.citation_count is None or paper.citation_count > merged.citation_count:
                    merged.citation_count = paper.citation_count
                    
            # Earliest publication date
            if paper.publication_date:
                if not merged.publication_date or paper.publication_date < merged.publication_date:
                    merged.publication_date = paper.publication_date
                    
            # Prefer DOI from any source
            if not merged.doi and paper.doi:
                merged.doi = paper.doi
                
            # Specific ID preferences
            if "pubmed" in (paper.source_apis or []) and getattr(paper, "pmid", None):
                merged.pmid = paper.pmid
            elif not getattr(merged, "pmid", None) and getattr(paper, "pmid", None):
                merged.pmid = paper.pmid
                
            if "openalex" in (paper.source_apis or []) and getattr(paper, "openalex_id", None):
                merged.openalex_id = paper.openalex_id
            elif not getattr(merged, "openalex_id", None) and getattr(paper, "openalex_id", None):
                merged.openalex_id = paper.openalex_id
                
            # Merge authors
            for author in (paper.authors or []):
                if author.name and author.name not in author_names:
                    merged_authors.append(author)
                    author_names.add(author.name)
                    
        # Apply merged collections back
        merged.mesh_terms = list(all_mesh_terms)
        merged.mesh_major_topics = list(all_mesh_major)
        merged.keywords = list(all_keywords)
        merged.concepts = list(concepts_map.values())
        merged.source_apis = list(all_sources)
        merged.referenced_work_ids = list(all_ref_ids)
        merged.grant_ids = list(all_grants)
        merged.authors = merged_authors
        
        return merged

    def harmonize(self, papers: list[Paper]) -> list[Paper]:
        """Deduplicate and merge a list of papers.

        Args:
            papers: A list of Paper objects from various sources.

        Returns:
            A harmonized list of merged Paper objects.
        """
        input_count = len(papers)
        
        # Deduplicate
        groups = self.deduplicate(papers)
        
        # Merge
        harmonized_papers = [self.merge_records(group) for group in groups]
        output_count = len(harmonized_papers)
        
        logger.info(
            "Harmonization complete: %d input papers -> %d output papers (%d duplicates removed).",
            input_count,
            output_count,
            input_count - output_count
        )
        
        return harmonized_papers
