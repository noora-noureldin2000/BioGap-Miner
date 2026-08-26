from __future__ import annotations

import logging
import time
from typing import Any

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config import settings
from src.models import Author, Paper

logger = logging.getLogger(__name__)


class ScienceDirectError(Exception):
    """Raised when ScienceDirect API requests fail."""


class ScienceDirectClient:
    """Client for fetching papers from the ScienceDirect/Elsevier API."""

    def __init__(self, api_key: str = "", inst_token: str = ""):
        """Initialize the ScienceDirect client.

        Args:
            api_key: The ScienceDirect API key. Falls back to settings.
            inst_token: The institutional token. Falls back to settings.
        """
        self.api_key = api_key or settings.sciencedirect_api_key
        self.inst_token = inst_token or getattr(settings, "elsevier_inst_token", "")
        self.search_url = "https://api.elsevier.com/content/search/sciencedirect"
        self.article_url_base = "https://api.elsevier.com/content/article/doi/"

        headers = {
            "X-ELS-APIKey": self.api_key,
            "Accept": "application/json",
        }
        if self.inst_token:
            headers["X-ELS-Insttoken"] = self.inst_token

        self.client = httpx.Client(headers=headers, timeout=30.0)
        self.rate_limit_delay = 1.0  # seconds between requests to avoid rate limits

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self.client.close()

    @retry(
        retry=retry_if_exception_type((httpx.HTTPError, ScienceDirectError)),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _make_request(
        self, url: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None
    ) -> dict[str, Any]:
        """Make an HTTP GET request to the ScienceDirect API with retries.

        Args:
            url: The endpoint URL.
            params: Query parameters.
            headers: Optional additional headers.

        Returns:
            The parsed JSON response.

        Raises:
            ScienceDirectError: If the request fails or the API returns an error.
        """
        try:
            response = self.client.get(url, params=params, headers=headers)
            if response.status_code in {429, 500, 502, 503}:
                raise ScienceDirectError(f"Temporary error {response.status_code} from API")
            
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as e:
            logger.error("HTTP error during ScienceDirect API request to %s: %s", url, e)
            raise ScienceDirectError(f"HTTP request failed: {e}") from e
        except Exception as e:
            logger.error("Unexpected error during ScienceDirect API request to %s: %s", url, e)
            raise ScienceDirectError(f"Request failed: {e}") from e

    def _parse_search_entry(self, entry: dict[str, Any]) -> Paper:
        """Parse a single search result entry into a Paper model.

        Args:
            entry: A dictionary containing the search result data.

        Returns:
            A Paper model.
        """
        title = entry.get("dc:title", "")
        doi = entry.get("prism:doi", "")
        
        authors = []
        author_list = entry.get("authors", {}).get("author", [])
        if isinstance(author_list, dict):
            author_list = [author_list]
            
        for auth in author_list:
            if isinstance(auth, dict) and "$|#text" in auth:
                authors.append(Author(name=auth["$|#text"]))
            elif isinstance(auth, dict) and "author-name" in auth:
                authors.append(Author(name=auth["author-name"]))
            elif isinstance(auth, str):
                authors.append(Author(name=auth))
                
        return Paper(
            title=title,
            doi=doi,
            authors=authors,
            source_apis=["sciencedirect"],
            abstract="",
            publication_date=entry.get("prism:coverDate"),
        )

    def _parse_article(self, data: dict[str, Any]) -> Paper:
        """Parse full article data into a Paper model.

        Args:
            data: A dictionary containing the article data.

        Returns:
            A Paper model.
        """
        coredata = data.get("full-text-retrieval-response", {}).get("coredata", {})
        title = coredata.get("dc:title", "")
        doi = coredata.get("prism:doi", "")
        abstract = coredata.get("dc:description", "")
        pub_date = coredata.get("prism:coverDate")
        
        keywords = []
        subjects = coredata.get("dc:subject", [])
        if isinstance(subjects, list):
            for subj in subjects:
                if isinstance(subj, dict) and "$" in subj:
                    keywords.append(subj["$"])
                elif isinstance(subj, str):
                    keywords.append(subj)
        elif isinstance(subjects, str):
            keywords.append(subjects)
            
        authors = []
        auth_data = coredata.get("dc:creator", [])
        if isinstance(auth_data, list):
            for auth in auth_data:
                if isinstance(auth, dict) and "$" in auth:
                    authors.append(Author(name=auth["$"]))
                elif isinstance(auth, str):
                    authors.append(Author(name=auth))
        elif isinstance(auth_data, str):
            authors.append(Author(name=auth_data))
            
        return Paper(
            title=title,
            doi=doi,
            abstract=abstract,
            authors=authors,
            keywords=keywords,
            publication_date=pub_date,
            source_apis=["sciencedirect"]
        )

    def search(self, query: str, max_results: int = 100) -> list[Paper]:
        """Search for papers using the ScienceDirect API.

        Args:
            query: The search query string.
            max_results: Maximum number of results to fetch.

        Returns:
            A list of Paper objects.
        """
        papers: list[Paper] = []
        start = 0
        count = 25
        
        while len(papers) < max_results:
            params = {
                "qs": query,
                "start": start,
                "count": min(count, max_results - len(papers))
            }
            
            try:
                data = self._make_request(self.search_url, params=params)
                entries = data.get("search-results", {}).get("entry", [])
                
                if not entries:
                    break
                    
                for entry in entries:
                    papers.append(self._parse_search_entry(entry))
                    
                start += len(entries)
                time.sleep(self.rate_limit_delay)
                
            except ScienceDirectError as e:
                logger.error("Failed to fetch search results for query '%s': %s", query, e)
                break
                
        return papers

    def get_article(self, doi: str) -> Paper | None:
        """Fetch full metadata and abstract for a specific article by DOI.

        Args:
            doi: The DOI of the article.

        Returns:
            A Paper object if found, or None if the request fails (e.g., 404).
        """
        url = f"{self.article_url_base}{doi}"
        
        try:
            # Try with full view first
            data = self._make_request(url, params={"view": "FULL"})
            return self._parse_article(data)
        except ScienceDirectError as e:
            if "403" in str(e) or "401" in str(e):
                logger.warning("Access denied for FULL view of %s, falling back to META_ABS", doi)
                try:
                    data = self._make_request(url, params={"view": "META_ABS"})
                    return self._parse_article(data)
                except ScienceDirectError as fallback_err:
                    logger.error("Failed to fetch article %s even with META_ABS view: %s", doi, fallback_err)
            else:
                logger.error("Failed to fetch article %s: %s", doi, e)
                
        return None

    def search_and_fetch(self, query: str, max_results: int = 100) -> list[Paper]:
        """Search for papers and enrich them with full metadata.

        Args:
            query: The search query string.
            max_results: Maximum number of results to fetch.

        Returns:
            A list of enriched Paper objects.
        """
        search_results = self.search(query, max_results=max_results)
        enriched_papers: list[Paper] = []
        
        for paper in search_results:
            if not paper.doi:
                enriched_papers.append(paper)
                continue
                
            time.sleep(self.rate_limit_delay)
            full_paper = self.get_article(paper.doi)
            
            if full_paper:
                # Merge the enriched data if needed, or just use the full_paper
                enriched_papers.append(full_paper)
            else:
                enriched_papers.append(paper)
                
        return enriched_papers
