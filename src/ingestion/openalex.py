"""OpenAlex REST client for BioGap-Miner."""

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

__all__ = ["OpenAlexClient", "OpenAlexError"]


class OpenAlexError(Exception):
    """Base exception for OpenAlex API errors."""


def _is_retryable_error(exception: BaseException) -> bool:
    """Check if the exception is retryable."""
    if isinstance(exception, httpx.HTTPStatusError):
        return exception.response.status_code in {429, 500, 502, 503, 504}
    return isinstance(exception, httpx.RequestError)


class OpenAlexClient:
    """Client for querying the OpenAlex API.
    
    Attributes:
        api_key (str): The API key for OpenAlex.
    """

    def __init__(self, api_key: str = ""):
        """Initialize the OpenAlex client.
        
        Args:
            api_key: Optional API key. Falls back to settings.openalex_api_key.
        """
        self.api_key = api_key or settings.openalex_api_key
        self._client = httpx.Client(
            base_url="https://api.openalex.org",
            timeout=30.0,
            headers={"User-Agent": "BioGap-Miner (mailto:contact@example.com)"}
        )
        self.rate_limit = 10.0  # requests per second

    def __enter__(self) -> OpenAlexClient:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    @retry(
        retry=retry_if_exception_type((httpx.HTTPStatusError, httpx.RequestError)),
        wait=wait_exponential(multiplier=1, min=0.5, max=30),
        stop=stop_after_attempt(5),
    )
    def _make_request(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        """Make a GET request to the OpenAlex API.
        
        Args:
            endpoint: The API endpoint path.
            params: Query parameters.
            
        Returns:
            The JSON response as a dictionary.
            
        Raises:
            OpenAlexError: If the request fails permanently.
            httpx.HTTPStatusError: If a retryable HTTP error occurs.
        """
        if self.api_key:
            params["api_key"] = self.api_key
            
        try:
            response = self._client.get(endpoint, params=params)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            if _is_retryable_error(e):
                logger.warning(
                    "Retryable error from %s: HTTP %s", 
                    e.request.url, e.response.status_code
                )
                raise
            
            if e.response.status_code == 404:
                return {}
                
            logger.error("HTTP error from %s: %s", e.request.url, e)
            raise OpenAlexError(f"HTTP error {e.response.status_code}") from e
        except httpx.RequestError as e:
            logger.error("Request error while requesting %s: %s", e.request.url, e)
            raise

    def _reconstruct_abstract(self, inverted_index: dict[str, list[int]] | None) -> str:
        """Reconstruct abstract from inverted index format.
        
        Args:
            inverted_index: Dictionary mapping words to lists of positions.
            
        Returns:
            The reconstructed abstract string.
        """
        if not inverted_index:
            return ""
            
        word_positions = []
        for word, positions in inverted_index.items():
            for pos in positions:
                word_positions.append((pos, word))
                
        word_positions.sort()
        return " ".join(word for _, word in word_positions)

    def _parse_work(self, work: dict[str, Any]) -> Paper:
        """Parse an OpenAlex work into a Paper model.
        
        Args:
            work: The OpenAlex work dictionary.
            
        Returns:
            A parsed Paper object.
        """
        # Parse authors
        authors = []
        for authorship in work.get("authorships", []):
            author_data = authorship.get("author", {})
            institutions = authorship.get("institutions", [])
            affiliations = [inst.get("display_name") for inst in institutions if inst.get("display_name")]
            
            authors.append(Author(
                name=author_data.get("display_name", "Unknown"),
                email=None,
                orcid=author_data.get("orcid"),
                affiliations=affiliations
            ))
            
        # Parse concepts/keywords
        concepts = []
        keywords = []
        for topic in work.get("topics", []):
            score = topic.get("score", 0.0)
            name = topic.get("display_name", "")
            topic_id = topic.get("id", "")
            
            concepts.append({
                "name": name,
                "score": score,
                "id": topic_id
            })
            
            if score > 0.5 and name:
                keywords.append(name)
                
        doi = work.get("doi", "")
        if doi and doi.startswith("https://doi.org/"):
            doi = doi.replace("https://doi.org/", "")
            
        return Paper(
            openalex_id=work.get("id", ""),
            title=work.get("title") or "",
            abstract=self._reconstruct_abstract(work.get("abstract_inverted_index")),
            authors=authors,
            publication_year=work.get("publication_year"),
            doi=doi,
            citation_count=work.get("cited_by_count", 0),
            referenced_work_ids=[url for url in work.get("referenced_works", [])],
            keywords=keywords,
            source_apis=["openalex"],
            metadata={"concepts": concepts}
        )

    def search(self, query: str, max_results: int = 500, from_year: int | None = None) -> list[Paper]:
        """Search for works in OpenAlex.
        
        Args:
            query: The search query string.
            max_results: Maximum number of results to return.
            from_year: Optional minimum publication year.
            
        Returns:
            A list of matching Paper objects.
        """
        filters = ["has_abstract:true"]
        if from_year is not None:
            filters.append(f"publication_year:>={from_year}")
            
        params = {
            "search": query,
            "filter": ",".join(filters),
            "select": "id,doi,title,publication_year,cited_by_count,topics,referenced_works,authorships,abstract_inverted_index",
            "per_page": min(200, max_results),
            "cursor": "*"
        }
        
        results = []
        
        while params["cursor"] and len(results) < max_results:
            try:
                data = self._make_request("/works", params)
            except OpenAlexError as e:
                logger.error("Search failed: %s", e)
                break
                
            works = data.get("results", [])
            if not works:
                break
                
            for work in works:
                if len(results) >= max_results:
                    break
                results.append(self._parse_work(work))
                
            params["cursor"] = data.get("meta", {}).get("next_cursor")
            
            if params["cursor"]:
                time.sleep(1.0 / self.rate_limit)
                
        return results

    def get_work(self, openalex_id: str) -> Paper | None:
        """Get a specific work by its OpenAlex ID.
        
        Args:
            openalex_id: The OpenAlex ID of the work.
            
        Returns:
            The Paper object if found, else None.
        """
        try:
            work = self._make_request(f"/works/{openalex_id}", {})
            if not work or "id" not in work:
                return None
            return self._parse_work(work)
        except OpenAlexError as e:
            logger.error("Failed to fetch work %s: %s", openalex_id, e)
            return None

    def get_cited_by(self, work_id: str, max_results: int = 100) -> list[Paper]:
        """Get works that cite the given work.
        
        Args:
            work_id: The OpenAlex ID of the work.
            max_results: Maximum number of citing works to return.
            
        Returns:
            A list of Paper objects that cite the given work.
        """
        params = {
            "filter": f"cites:{work_id}",
            "select": "id,doi,title,publication_year,cited_by_count,topics,referenced_works,authorships,abstract_inverted_index",
            "per_page": min(200, max_results),
            "cursor": "*"
        }
        
        results = []
        
        while params["cursor"] and len(results) < max_results:
            try:
                data = self._make_request("/works", params)
            except OpenAlexError as e:
                logger.error("Failed to fetch cited_by for %s: %s", work_id, e)
                break
                
            works = data.get("results", [])
            if not works:
                break
                
            for work in works:
                if len(results) >= max_results:
                    break
                results.append(self._parse_work(work))
                
            params["cursor"] = data.get("meta", {}).get("next_cursor")
            
            if params["cursor"]:
                time.sleep(1.0 / self.rate_limit)
                
        return results
