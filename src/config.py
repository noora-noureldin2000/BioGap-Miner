from __future__ import annotations

import logging
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

__all__ = ["Settings", "settings"]


class Settings(BaseSettings):
    """Configuration settings for BioGap-Miner.

    Loads from environment variables and `.env` file.
    """

    # API Credentials
    ncbi_api_key: str = ""
    ncbi_email: str = ""
    openalex_api_key: str = ""
    sciencedirect_api_key: str = ""
    elsevier_inst_token: str = ""
    elsevier_inst_email: str = ""
    elsevier_inst_password: str = ""

    # LLM Configuration
    llm_model: str = "ollama/llama3.1"
    llm_api_base: str = "http://localhost:11434"
    llm_api_key: str = ""
    llm_temperature: float = 0.0

    # Embedding Model
    # Alternative for domain specific tasks: "pritamdeka/S-PubMedBert-MS-MARCO"
    embedding_model: str = "all-MiniLM-L6-v2"

    # Rate Limits
    ncbi_rate_limit: int = 10
    openalex_rate_limit: int = 10
    elsevier_rate_limit: int = 5

    # Pipeline Defaults
    default_years_back: int = 5
    default_max_papers: int = 500
    topic_time_bin: str = "yearly"
    output_dir: Path = Path("output")

    # Gap Detection Thresholds
    structural_hole_max_edges: int = 2
    disruption_cd_threshold: float = 0.6
    velocity_threshold: float = 5.0
    title_similarity_threshold: float = 0.90

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    def has_ncbi_credentials(self) -> bool:
        """Check if valid NCBI credentials are provided.

        Returns:
            bool: True if both API key and email are set.
        """
        return bool(self.ncbi_api_key and self.ncbi_email)

    def has_openalex_credentials(self) -> bool:
        """Check if OpenAlex credentials are provided.

        Returns:
            bool: True if OpenAlex API key is set.
        """
        return bool(self.openalex_api_key)

    def has_elsevier_credentials(self) -> bool:
        """Check if Elsevier/ScienceDirect credentials are provided.

        Returns:
            bool: True if ScienceDirect API key is set.
        """
        return bool(self.sciencedirect_api_key)

    def has_llm_cloud_key(self) -> bool:
        """Check if LLM cloud provider API key is provided.

        Returns:
            bool: True if LLM API key is set.
        """
        return bool(self.llm_api_key)

    def get_active_sources(self) -> list[str]:
        """Get a list of data sources with active credentials.

        Returns:
            list[str]: List of active source names (e.g., 'ncbi', 'openalex', 'elsevier').
        """
        sources = []
        if self.has_ncbi_credentials():
            sources.append("ncbi")
        if self.has_openalex_credentials():
            sources.append("openalex")
        if self.has_elsevier_credentials():
            sources.append("elsevier")
        return sources

    def validate_minimum_config(self) -> None:
        """Validate that minimum required configuration is present.

        Warns via logging if no data source API keys are configured.
        """
        if not self.get_active_sources():
            logger.warning(
                "No API keys configured for data sources. "
                "BioGap-Miner requires at least one data source credential "
                "(NCBI, OpenAlex, or ScienceDirect) to function optimally."
            )
        if not self.has_llm_cloud_key() and not self.llm_api_base:
            logger.warning("No LLM cloud API key or local API base configured.")


settings = Settings()
