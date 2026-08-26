from __future__ import annotations

import logging
import time
import urllib.error
from datetime import date, timedelta
from typing import Any

from Bio import Entrez
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.models import Author, Paper
from src.config import settings

logger = logging.getLogger(__name__)

__all__ = ["NCBIClient", "NCBIError"]


class NCBIError(Exception):
    """Custom domain exception for NCBI PubMed client errors."""
    pass


class NCBIClient:
    """Client for querying NCBI PubMed via Bio.Entrez."""

    def __init__(self, api_key: str = "", email: str = ""):
        """Initialize the NCBI client.
        
        Args:
            api_key: NCBI API key. Falls back to settings.ncbi_api_key.
            email: Email address for NCBI. Falls back to settings.ncbi_email.
            
        Raises:
            ValueError: If email is not provided.
        """
        self.api_key = api_key or settings.ncbi_api_key
        self.email = email or settings.ncbi_email
        
        if not self.email:
            logger.warning("NCBI_EMAIL is not set. Using default 'biogapminer@ncbi.nlm.nih.gov'. Please set NCBI_EMAIL in .env.")
            self.email = "biogapminer@ncbi.nlm.nih.gov"
            
        Entrez.email = self.email
        Entrez.api_key = self.api_key
        Entrez.tool = "BioGapMiner"
        
        # NCBI rate limits: 10/sec with API key, 3/sec without
        self.rate_limit = 10.0 if self.api_key else 3.0

    @retry(
        wait=wait_exponential(multiplier=1, min=0.1, max=10),
        stop=stop_after_attempt(5),
        retry=retry_if_exception_type((urllib.error.HTTPError, IOError)),
        reraise=True,
    )
    def _execute_search(self, query: str, mindate: str, maxdate: str) -> tuple[str, str, int]:
        """Execute the esearch query with retries.
        
        Args:
            query: The search term.
            mindate: Minimum date (YYYY/MM/DD).
            maxdate: Maximum date (YYYY/MM/DD).
            
        Returns:
            Tuple of (WebEnv, QueryKey, Count).
            
        Raises:
            NCBIError: If the API call fails.
        """
        try:
            handle = Entrez.esearch(
                db="pubmed",
                term=query,
                mindate=mindate,
                maxdate=maxdate,
                datetype="pdat",
                usehistory="y"
            )
            result = Entrez.read(handle)
            handle.close()
            return result.get("WebEnv", ""), result.get("QueryKey", ""), int(result.get("Count", 0))
        except Exception as e:
            logger.error(f"Error executing PubMed search for query '{query}': {e}")
            raise NCBIError(f"Failed to execute PubMed search: {e}") from e

    def search(self, query: str, max_results: int = 500, years_back: int = 5) -> list[str]:
        """Search PubMed for a query and return PMIDs.
        
        Args:
            query: The search query string.
            max_results: Maximum number of results to return.
            years_back: Number of years back to search.
            
        Returns:
            A list of PubMed IDs (PMIDs).
            
        Raises:
            NCBIError: If the search fails.
        """
        today = date.today()
        start_date = today - timedelta(days=365 * years_back)
        maxdate = today.strftime("%Y/%m/%d")
        mindate = start_date.strftime("%Y/%m/%d")

        logger.info(f"Searching PubMed for '{query}' from {mindate} to {maxdate}")

        webenv, query_key, count = self._execute_search(query, mindate, maxdate)

        if count == 0:
            logger.info("No results found for query.")
            return []

        fetch_count = min(count, max_results)
        logger.info(f"Found {count} results, fetching {fetch_count} PMIDs")

        pmids = []
        batch_size = 10000  # Max retmax for esearch
        
        for start in range(0, fetch_count, batch_size):
            retmax = min(batch_size, fetch_count - start)
            try:
                handle = Entrez.esearch(
                    db="pubmed",
                    term=query,
                    retstart=start,
                    retmax=retmax,
                    webenv=webenv,
                    query_key=query_key
                )
                result = Entrez.read(handle)
                handle.close()
                pmids.extend(result.get("IdList", []))
                time.sleep(1.0 / self.rate_limit)
            except Exception as e:
                logger.error(f"Error fetching PMIDs for query '{query}': {e}")
                raise NCBIError(f"Failed to fetch PMIDs: {e}") from e

        return pmids[:max_results]

    @retry(
        wait=wait_exponential(multiplier=1, min=0.1, max=10),
        stop=stop_after_attempt(5),
        retry=retry_if_exception_type((urllib.error.HTTPError, IOError)),
        reraise=True,
    )
    def _execute_fetch(self, pmids_batch: list[str]) -> list[dict[str, Any]]:
        """Execute the efetch query with retries.
        
        Args:
            pmids_batch: List of PMIDs to fetch.
            
        Returns:
            List of PubmedArticle dictionary objects.
            
        Raises:
            NCBIError: If the API call fails.
        """
        try:
            handle = Entrez.efetch(
                db="pubmed",
                id=",".join(pmids_batch),
                rettype="xml",
                retmode="xml"
            )
            result = Entrez.read(handle)
            handle.close()
            return result.get("PubmedArticle", [])
        except Exception as e:
            logger.error(f"Error fetching article details for batch: {e}")
            raise NCBIError(f"Failed to fetch article details: {e}") from e

    def fetch_details(self, pmids: list[str], batch_size: int = 200) -> list[Paper]:
        """Fetch full details for a list of PMIDs.
        
        Args:
            pmids: List of PubMed IDs.
            batch_size: Number of records to fetch per batch.
            
        Returns:
            A list of Paper models.
            
        Raises:
            NCBIError: If fetching details fails.
        """
        if not pmids:
            return []

        logger.info(f"Fetching details for {len(pmids)} PMIDs in batches of {batch_size}")
        papers = []

        for i in range(0, len(pmids), batch_size):
            batch = pmids[i:i + batch_size]
            records = self._execute_fetch(batch)
            for record in records:
                try:
                    paper = self._parse_article(record)
                    papers.append(paper)
                except Exception as e:
                    logger.warning(f"Failed to parse article {record.get('MedlineCitation', {}).get('PMID')}: {e}")
            
            if i + batch_size < len(pmids):
                time.sleep(1.0 / self.rate_limit)

        return papers

    def search_and_fetch(self, query: str, max_results: int = 500, years_back: int = 5) -> list[Paper]:
        """Search PubMed and fetch full details for the results.
        
        Args:
            query: The search query string.
            max_results: Maximum number of results to return.
            years_back: Number of years back to search.
            
        Returns:
            A list of Paper models.
        """
        pmids = self.search(query, max_results=max_results, years_back=years_back)
        return self.fetch_details(pmids)

    def _parse_article(self, article: dict[str, Any]) -> Paper:
        """Parse a single PubmedArticle dictionary into a Paper model.
        
        Args:
            article: The dictionary containing PubMed article data.
            
        Returns:
            A populated Paper model.
        """
        medline_citation = article.get("MedlineCitation", {})
        pubmed_data = article.get("PubmedData", {})
        article_info = medline_citation.get("Article", {})

        pmid = str(medline_citation.get("PMID", ""))
        title = article_info.get("ArticleTitle", "")
        abstract_text = self._extract_abstract(article_info.get("Abstract", {}))
        
        journal_info = article_info.get("Journal", {})
        journal_title = journal_info.get("Title", "")
        pub_date = self._parse_pub_date(journal_info.get("JournalIssue", {}).get("PubDate", {}))

        # Extract Authors
        authors = []
        author_list = article_info.get("AuthorList", [])
        for auth in author_list:
            if "LastName" in auth and "ForeName" in auth:
                name = f"{auth['ForeName']} {auth['LastName']}"
            elif "LastName" in auth:
                name = auth["LastName"]
            elif "CollectiveName" in auth:
                name = auth["CollectiveName"]
            else:
                continue

            affiliations = []
            for affil in auth.get("AffiliationInfo", []):
                affil_str = affil.get("Affiliation", "")
                if affil_str:
                    affiliations.append(str(affil_str))

            authors.append(Author(name=name, affiliations=affiliations))

        # Extract MeSH terms
        mesh_terms = []
        for mesh in medline_citation.get("MeshHeadingList", []):
            desc = mesh.get("DescriptorName", "")
            if not desc:
                continue
            desc_str = str(desc)
            
            # Identify if it is a major topic
            is_major = getattr(desc, "attributes", {}).get("MajorTopicYN") == "Y"
            if is_major:
                mesh_terms.append(f"*{desc_str}")
            else:
                mesh_terms.append(desc_str)
            
            # Extract Qualifiers
            for qual in mesh.get("QualifierName", []):
                qual_str = str(qual)
                is_qual_major = getattr(qual, "attributes", {}).get("MajorTopicYN") == "Y"
                if is_qual_major:
                    mesh_terms.append(f"{desc_str}/*{qual_str}")
                else:
                    mesh_terms.append(f"{desc_str}/{qual_str}")

        # Extract DOI
        doi = None
        for article_id in pubmed_data.get("ArticleIdList", []):
            if getattr(article_id, "attributes", {}).get("IdType") == "doi":
                doi = str(article_id)
                break

        # Extract Grant IDs
        grant_ids = []
        for grant in article_info.get("GrantList", []):
            grant_id = grant.get("GrantID", "")
            if grant_id:
                grant_ids.append(str(grant_id))

        return Paper(
            pmid=pmid,
            doi=doi,
            title=title,
            abstract=abstract_text,
            authors=authors,
            publication_date=pub_date,
            journal=journal_title,
            mesh_terms=mesh_terms,
            grant_ids=grant_ids,
            source_apis=["pubmed"]
        )

    def _parse_pub_date(self, pub_date: dict[str, Any]) -> date | None:
        """Parse publication date from PubMed format.
        
        Args:
            pub_date: Dictionary containing pub date fields.
            
        Returns:
            Parsed date or None if parsing fails.
        """
        if not pub_date:
            return None

        year_str = pub_date.get("Year")
        month_str = pub_date.get("Month", "Jan")
        day_str = pub_date.get("Day", "1")

        if year_str:
            try:
                # Handle 3-letter month abbreviations
                month_map = {
                    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
                    "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12
                }
                if not str(month_str).isdigit():
                    month = month_map.get(str(month_str)[:3].capitalize(), 1)
                else:
                    month = int(month_str)
                    
                return date(int(year_str), month, int(day_str))
            except (ValueError, TypeError):
                pass
        
        medline_date = pub_date.get("MedlineDate")
        if medline_date:
            try:
                # e.g., '2023 Jan-Feb', '2023 Spring'
                parts = str(medline_date).split()
                if parts:
                    year = int(parts[0][:4])
                    return date(year, 1, 1)
            except (ValueError, TypeError):
                pass
                
        return None

    def _extract_abstract(self, abstract_data: dict[str, Any]) -> str:
        """Extract abstract text from abstract data.
        
        Args:
            abstract_data: Dictionary containing abstract text list.
            
        Returns:
            Concatenated abstract text or empty string.
        """
        if not abstract_data:
            return ""
            
        abstract_texts = abstract_data.get("AbstractText", [])
        if not abstract_texts:
            return ""

        parts = []
        for text in abstract_texts:
            label = getattr(text, "attributes", {}).get("Label")
            if label and label != "UNLABELLED":
                parts.append(f"{label}: {text}")
            else:
                parts.append(str(text))
                
        return " ".join(parts).strip()
