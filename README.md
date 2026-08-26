# BioGap-Miner 🔬🕳️

**Autonomous Research Gap Discovery & Literature Intelligence Pipeline**

BioGap-Miner ingests academic metadata from multiple APIs (NCBI PubMed, OpenAlex, Elsevier ScienceDirect), constructs bibliometric co-occurrence and citation graphs, runs dynamic topic modeling to detect emerging trajectories and structural holes, and uses LLM reasoning to output validated research gaps with testable PICO/PECO hypotheses.

---

## Architecture

```
                      ┌───────────────────────────┐
                      │   Academic API Adapters   │
                      │ (NCBI, Elsevier, OpenAlex)│
                      └─────────────┬─────────────┘
                                    │
                                    ▼
                      ┌───────────────────────────┐
                      │   Ingestion & Harmonizer  │
                      │ (Deduplication, MeSH/Text)│
                      └─────────────┬─────────────┘
                                    │
                ┌───────────────────┴───────────────────┐
                ▼                                       ▼
   ┌────────────────────────┐              ┌────────────────────────┐
   │   Bibliometric Graph   │              │ Dynamic Topic Modeling │
   │  (NetworkX / pyBibX)   │              │   & Temporal Trends    │
   │   - Co-occurrence      │              │       (BERTopic)       │
   │   - Citation Networks  │              │  - Growth Velocity     │
   │   - Structural Holes   │              │  - Cluster Drift       │
   └────────────┬───────────┘              └────────────┬───────────┘
                │                                       │
                └───────────────────┬───────────────────┘
                                    │
                                    ▼
                      ┌───────────────────────────┐
                      │   Gap Detection Engine    │
                      │ (Link Prediction Analysis)│
                      └─────────────┬─────────────┘
                                    │
                                    ▼
                      ┌───────────────────────────┐
                      │ LLM Synthesis & Ideation  │
                      │   (PICO/PECO Hypotheses)  │
                      └───────────────────────────┘
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Keys

Copy the example environment file and fill in your credentials:

```bash
copy .env.example .env
```

> ⚠️ **Required:** You need at least one academic API key. Get them free:
> - **NCBI/PubMed:** [ncbi.nlm.nih.gov/account](https://www.ncbi.nlm.nih.gov/account/) (also set `NCBI_EMAIL`)
> - **OpenAlex:** [openalex.org/settings/api](https://openalex.org/settings/api)
> - **Elsevier:** [dev.elsevier.com](https://dev.elsevier.com/)

### 3. Run a Query

```bash
# Single query
python main.py --query "GLP-1 agonists traumatic brain injury"

# With specific sources and time range
python main.py --query "CRISPR gene therapy" --sources pubmed openalex --years 5

# Batch mode (one query per line in file)
python main.py --batch queries.txt --output-dir ./results/

# Using a cloud LLM instead of local Ollama
python main.py --query "immunotherapy melanoma" --model claude-3-opus-20240229
```

---

## Project Structure

```
├── src/
│   ├── config.py               # Settings (API keys, rate limits, thresholds)
│   ├── models.py               # Pydantic v2 schemas (Paper, Gap, PICO, etc.)
│   ├── ingestion/
│   │   ├── ncbi.py             # NCBI PubMed client (Bio.Entrez)
│   │   ├── openalex.py         # OpenAlex REST client (cursor pagination)
│   │   ├── sciencedirect.py    # Elsevier ScienceDirect client
│   │   └── harmonizer.py       # Cross-source deduplication & merging
│   ├── analytics/
│   │   ├── graph.py            # NetworkX co-occurrence & structural holes
│   │   ├── topics.py           # BERTopic dynamic temporal modeling
│   │   └── scientometrics.py   # Disruption Index, Sleeping Beauty, Rao-Stirling
│   ├── agent/
│   │   ├── prompts.py          # LLM prompt templates (gap analysis, PICO)
│   │   ├── synthesizer.py      # LLM synthesis engine (LiteLLM)
│   │   └── pipeline.py         # Main orchestration runner
│   └── output/
│       ├── report.py           # Markdown/JSON/HTML report generation
│       └── templates/          # Jinja2 report templates
├── output/                     # Generated reports and visualizations
├── main.py                     # CLI entrypoint
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Pipeline Phases

| Phase | Description |
|-------|-------------|
| **1. Ingest** | Query PubMed, OpenAlex, and ScienceDirect APIs |
| **2. Harmonize** | Deduplicate by DOI/title similarity, merge cross-source metadata |
| **3. Build Graphs** | Co-occurrence graph (MeSH + keywords) and citation graph |
| **4. Analyze Network** | Louvain community detection, centrality metrics, structural holes |
| **5. Model Topics** | BERTopic fit with dynamic topics over time |
| **6. Classify Trends** | Compute velocity, label topics (🚀 accelerating → 💤 stagnant) |
| **7. Scientometrics** | Disruption Index (CD_t), Sleeping Beauty (B_t), Rao-Stirling |
| **8. Detect Gaps** | Cross-reference structural holes × topic trends × scientometrics |
| **9. Synthesize** | LLM generates gap descriptions and classifies gap types |
| **10. Hypothesize** | LLM generates PICO/PECO study proposals per gap |

---

## LLM Configuration

BioGap-Miner uses [LiteLLM](https://docs.litellm.ai/) to support 100+ LLM providers:

| Provider | `LLM_MODEL` Value | `LLM_API_KEY` |
|----------|-------------------|---------------|
| **Ollama (local)** | `ollama/llama3.1` | Not needed |
| **Anthropic Claude** | `claude-3-opus-20240229` | Your Anthropic key |
| **Google Gemini** | `gemini/gemini-pro` | Your Google AI key |
| **OpenAI** | `gpt-4` | Your OpenAI key |
| **OpenRouter** | `openrouter/auto` | Your OpenRouter key |

Set `LLM_API_BASE=http://localhost:11434` for local Ollama, or leave blank for cloud providers.

---

## Outputs

Each run generates three files in the `output/` directory:

| File | Format | Contents |
|------|--------|----------|
| `*_report.md` | Markdown | Full analysis report with gaps, hypotheses, metrics |
| `*_results.json` | JSON | Structured `PipelineResult` for programmatic use |
| `*_graph.html` | HTML | Interactive co-occurrence graph (pyvis) |

---

## CLI Options

```
usage: biogap-miner [-h] (--query QUERY | --batch BATCH)
                    [--sources {pubmed,openalex,sciencedirect} ...]
                    [--years YEARS] [--max-papers MAX_PAPERS]
                    [--output-dir OUTPUT_DIR] [--model MODEL]
                    [--embedding-model EMBEDDING_MODEL]
                    [--skip-scientometrics] [--verbose]

Options:
  --query, -q           Research topic to investigate
  --batch, -b           Text file with one query per line
  --sources, -s         API sources (default: all configured)
  --years, -y           Years back to search (default: 5)
  --max-papers, -n      Max papers per source (default: 500)
  --output-dir, -o      Output directory (default: ./output/)
  --model, -m           LLM model override
  --embedding-model     Sentence-transformer override
  --skip-scientometrics Skip CD/Bt/RS calculations (faster)
  --verbose, -v         Debug logging
```

---

## Key Technologies

| Layer | Tools |
|-------|-------|
| **Data Validation** | Pydantic v2, pydantic-settings |
| **Academic APIs** | Biopython (Bio.Entrez), httpx, tenacity |
| **Graph Analytics** | NetworkX, SciPy, pyvis |
| **Topic Modeling** | BERTopic, sentence-transformers, UMAP, HDBSCAN |
| **LLM Orchestration** | LiteLLM (supports Ollama, Claude, Gemini, OpenAI, etc.) |
| **Reporting** | Jinja2, Rich (console UI) |

---

## License

MIT
