#!/usr/bin/env python3
"""BioGap-Miner CLI entrypoint.

Autonomous research gap discovery and literature intelligence pipeline.
Ingests academic metadata, constructs bibliometric graphs, runs dynamic
topic modeling, and uses LLM reasoning to output validated research gaps
with PICO/PECO hypotheses.

Usage:
    python main.py --query "GLP-1 agonists traumatic brain injury"
    python main.py --query "CRISPR gene therapy" --sources pubmed openalex --years 5
    python main.py --batch queries.txt --output-dir ./results/
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler


def setup_logging(verbose: bool = False) -> None:
    """Configure structured logging with rich handler.

    Args:
        verbose: If True, set DEBUG level. Otherwise, INFO.
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, show_path=verbose)],
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser.

    Returns:
        Configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        prog="biogap-miner",
        description=(
            "BioGap-Miner: Autonomous Research Gap Discovery Engine. "
            "Ingests academic literature, builds bibliometric graphs, "
            "runs topic modeling, and generates PICO/PECO hypotheses."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py --query \"GLP-1 agonists neurovascular remodeling\"\n"
            "  python main.py --query \"CRISPR gene therapy\" --sources pubmed openalex\n"
            "  python main.py --batch queries.txt --output-dir ./results/\n"
            "\n"
            "Environment variables (set in .env file):\n"
            "  NCBI_API_KEY          PubMed API key (get from NCBI)\n"
            "  NCBI_EMAIL            Required email for NCBI API\n"
            "  OPENALEX_API_KEY      OpenAlex API key (free at openalex.org)\n"
            "  SCIENCEDIRECT_API_KEY Elsevier API key (from dev.elsevier.com)\n"
            "  LLM_MODEL             LLM model (default: ollama/llama3.1)\n"
            "  LLM_API_KEY           API key for cloud LLM providers\n"
        ),
    )

    # Required (one of --query or --batch)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--query", "-q",
        type=str,
        help="Research topic to investigate.",
    )
    group.add_argument(
        "--batch", "-b",
        type=str,
        help="Path to a text file with one query per line for batch processing.",
    )

    # Data source options
    parser.add_argument(
        "--sources", "-s",
        nargs="+",
        choices=["pubmed", "openalex", "sciencedirect"],
        default=None,
        help="API sources to query. Maps to: ncbi, openalex, elsevier. "
             "Default: all sources with configured API keys.",
    )
    parser.add_argument(
        "--years", "-y",
        type=int,
        default=None,
        help="Years back to search (default: 5).",
    )
    parser.add_argument(
        "--max-papers", "-n",
        type=int,
        default=None,
        help="Maximum papers per source (default: 500).",
    )

    # Output options
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="",
        help="Output directory for reports (default: ./output/).",
    )

    # Model overrides
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="",
        help="LLM model override (e.g., claude-3-opus-20240229, gemini/gemini-pro).",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="",
        help="Sentence-transformer model override "
             "(default: all-MiniLM-L6-v2, recommended: pritamdeka/S-PubMedBert-MS-MARCO).",
    )

    # Feature flags
    parser.add_argument(
        "--skip-scientometrics",
        action="store_true",
        help="Skip Disruption Index / Sleeping Beauty calculations (faster).",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose/debug logging.",
    )

    return parser


def _map_source_names(sources: list[str] | None) -> list[str] | None:
    """Map CLI source names to internal source identifiers.

    Args:
        sources: CLI source names (pubmed, openalex, sciencedirect).

    Returns:
        Mapped internal names (ncbi, openalex, elsevier), or None.
    """
    if sources is None:
        return None

    mapping = {
        "pubmed": "ncbi",
        "openalex": "openalex",
        "sciencedirect": "elsevier",
    }
    return [mapping.get(s, s) for s in sources]


def run_single_query(args: argparse.Namespace) -> None:
    """Run the pipeline for a single query.

    Args:
        args: Parsed CLI arguments.
    """
    from src.agent.pipeline import Pipeline

    pipeline = Pipeline(
        sources=_map_source_names(args.sources),
        model=args.model,
        embedding_model=args.embedding_model,
        skip_scientometrics=args.skip_scientometrics,
    )

    pipeline.run(
        query=args.query,
        years_back=args.years,
        max_papers=args.max_papers,
        output_dir=args.output_dir,
    )


def run_batch(args: argparse.Namespace) -> None:
    """Run the pipeline for multiple queries from a file.

    Args:
        args: Parsed CLI arguments with --batch pointing to a query file.

    Raises:
        FileNotFoundError: If the batch file does not exist.
    """
    batch_path = Path(args.batch)
    if not batch_path.exists():
        raise FileNotFoundError(f"Batch file not found: {batch_path}")

    queries = [
        line.strip()
        for line in batch_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    if not queries:
        Console().print("[yellow]⚠ Batch file is empty or contains only comments.[/yellow]")
        return

    console = Console()
    console.print(f"\n[bold cyan]BioGap-Miner Batch Mode[/bold cyan] — {len(queries)} queries\n")

    from src.agent.pipeline import Pipeline

    pipeline = Pipeline(
        sources=_map_source_names(args.sources),
        model=args.model,
        embedding_model=args.embedding_model,
        skip_scientometrics=args.skip_scientometrics,
    )

    for i, query in enumerate(queries, 1):
        console.print(f"\n[bold]━━━ Query {i}/{len(queries)}: {query} ━━━[/bold]")
        try:
            pipeline.run(
                query=query,
                years_back=args.years,
                max_papers=args.max_papers,
                output_dir=args.output_dir,
            )
        except Exception as e:
            logging.getLogger(__name__).error("Query '%s' failed: %s", query, e)
            console.print(f"  [red]✗ Failed:[/red] {e}")
            continue

    console.print(f"\n[bold green]✓ Batch complete[/bold green] — processed {len(queries)} queries.")


def main() -> None:
    """Main CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args()

    setup_logging(verbose=args.verbose)
    logger = logging.getLogger(__name__)

    # Validate config on startup
    from src.config import settings
    settings.validate_minimum_config()

    try:
        if args.query:
            run_single_query(args)
        else:
            run_batch(args)
    except KeyboardInterrupt:
        Console().print("\n[yellow]Interrupted by user.[/yellow]")
        sys.exit(130)
    except Exception as e:
        logger.error("Fatal error: %s", e, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
