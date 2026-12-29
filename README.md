<div align="center">

# AI Research Assistant

### From research discovery to evidence-grounded insights.

An AI-powered research workflow that discovers academic papers, analyzes their full text with a locally hosted language model, compares findings across papers, and surfaces potential research gaps through an interactive dashboard.

**Discover · Analyze · Compare · Explore**

</div>

---

## Overview

Finding relevant papers is only the first step of a literature review. Researchers also need to understand how different studies approach a problem, compare their evaluation results, identify recurring limitations, and recognize questions that remain open.

**AI Research Assistant** brings these stages into one automated workflow. It collects papers from multiple scholarly sources, removes duplicates, filters the results, downloads available PDFs, and uses a local Ollama model to extract structured information from each paper. A research-insights agent then compares the analyses and generates an evidence-linked Markdown report that can be explored in a Streamlit dashboard.

The project is designed to support research exploration—not to replace reading or validating the original publications.

## Key capabilities

- **Multi-source discovery:** Search arXiv, Semantic Scholar, and OpenAlex in one workflow.
- **Paper deduplication and filtering:** Normalize identifiers such as DOI and arXiv IDs, remove duplicate records, and filter papers using metadata, abstracts, dates, and optional keywords.
- **PDF collection:** Download available full-text PDFs for downstream analysis.
- **Structured paper analysis:** Extract summaries, methodologies, datasets, results, author-stated limitations, and explicitly stated future work.
- **Cross-paper comparison:** Compare methodologies and results while distinguishing genuine similarities from differences between research tasks and evaluation settings.
- **Research-gap exploration:** Generate potential gaps with supporting paper references, an evidence statement, a suggested direction, and a `stated` or `inferred` basis.
- **Interactive dashboard:** Browse analyzed papers, methodology comparisons, results, limitations, research gaps, and the complete report.
- **Local LLM inference:** Run analysis and insight generation through Ollama without requiring a hosted LLM API key.
- **Optional Google Sheets integration:** Sync discovered paper metadata and analysis summaries when credentials are configured.
- **Scheduled workflows:** Run discovery or the complete multi-agent workflow repeatedly at a configurable interval.

## Project Report

The complete project report provides an in-depth technical overview of the AI Research Assistant, including its design decisions, system architecture, implementation, and verification.

The report covers:

- **Problem Definition:** Challenges in automating scientific literature reviews and cross-paper analysis.
- **System Architecture:** The LangGraph-based multi-agent workflow and shared research state.
- **Agent Implementation:** Detailed explanations of the Discovery, Paper Analysis, and Research Insights agents.
- **Engineering Decisions:** Map-reduce PDF processing, local LLM integration, structured output validation, and hallucination-mitigation mechanisms.
- **Integrations & Outputs:** Google Sheets synchronization, generated research reports, and the Streamlit dashboard.
- **Testing & Verification:** Automated test suite results and live workflow demonstration.

 **[View the Full Project Report (PDF)](docs/AI-Research-Assistant-Report.pdf)**

## Workflow

The full workflow is orchestrated with LangGraph:

```mermaid
flowchart TD
    A[Research query and configuration] --> B[Agent 1: Paper Discovery]
    B --> C[Collect from arXiv]
    B --> D[Collect from Semantic Scholar]
    B --> E[Collect from OpenAlex]
    C --> F[Normalize, deduplicate and filter]
    D --> F
    E --> F
    F --> G[Download available PDFs]
    G --> H[Agent 2: Paper Analysis]
    H --> I[Extract PDF text and split into chunks]
    I --> J[Ollama local LLM]
    J --> K[Structured per-paper analysis JSON]
    K --> L[Agent 3: Research Insights]
    L --> M[Compare methodologies and results]
    L --> N[Identify common limitations]
    L --> O[Propose evidence-linked research gaps]
    M --> P[Save JSON and Markdown report]
    N --> P
    O --> P
    P --> Q[Streamlit Dashboard]
```

### Agent 1 — Research Discovery

The discovery pipeline queries:

- **arXiv** using a configurable category (default: `cs.CV`).
- **Semantic Scholar** using a text query.
- **OpenAlex** using a text query.

The collected records are deduplicated (using DOI where available, then arXiv identifiers, with a paper-ID fallback) and filtered. The pipeline requires abstracts and supports optional keyword filtering. The lower-level filter utility also supports publication-date constraints, although date filtering is not currently exposed by the full-workflow CLI. The pipeline then attempts to download the configured number of PDFs.

### Agent 2 — Paper Analysis

The analysis agent extracts readable text from each downloaded PDF, divides long documents into manageable chunks, and uses an Ollama-hosted model to produce a structured analysis.

The extracted fields are:

| Field | What it captures |
|---|---|
| Summary | Concise overview of the paper |
| Methodology | Proposed approach and how it works |
| Datasets | Datasets and benchmarks named in the paper |
| Results | Reported metrics and values |
| Limitations | Weaknesses the authors acknowledge about their own work |
| Future work | Future plans explicitly stated by the authors |

The agent saves one JSON analysis record per paper in `data/analysis/`. If a PDF cannot be read, the implementation can fall back to the paper abstract and labels the record `abstract_only`; full-text analyses are labelled `full_text`.

### Agent 3 — Research Insights

The insights agent requires at least two analyzed papers. It compares their methodology and results, identifies shared datasets and common limitations, and proposes potential research gaps.

The comparison is deliberately conservative:

- Results are treated as directly comparable only when the dataset **and** metric match.
- A shared limitation must be supported by at least two papers.
- Findings are associated with paper labels such as `P1` and `P2`.
- Unsupported findings and findings containing numbers not supported by their cited analyses are removed.
- Research gaps distinguish author-stated gaps (`stated`) from model-inferred opportunities (`inferred`).

The agent writes both a JSON report for the dashboard and a Markdown report for reading or sharing.

## Dashboard

The Streamlit dashboard provides six views:

| Dashboard section | Purpose |
|---|---|
| **Papers** | Browse the analyzed papers and their summaries |
| **Methodologies** | Explore methodology similarities, differences, and per-paper details |
| **Results** | Review datasets, reported results, and result comparisons |
| **Limitations** | Inspect common limitations and limitations stated by each paper |
| **Research gaps** | Review each proposed gap, its evidence, basis, and suggested direction |
| **Report** | Read and download the complete Markdown report |

The dashboard also displays a compact overview of the selected report, including the number of papers, shared datasets, common limitations, and research gaps.

> The dashboard is a results interface. Run the orchestrator (or the individual agents) first to create analysis records and reports.

### Dashboard screenshots

Add genuine screenshots from a completed local run to `docs/images/` using the filenames below. The README is already prepared to display them once the images are added.

<div align="center">

**Dashboard overview**

<img src="docs/images/dashboard-overview.png" alt="AI Research Assistant dashboard overview" width="900">

**Methodology comparison**

<img src="docs/images/methodology-comparison.png" alt="Methodology comparison in the dashboard" width="900">

**Research gaps**

<img src="docs/images/research-gaps.png" alt="Evidence-linked research gaps in the dashboard" width="900">

**Generated report**

<img src="docs/images/generated-report.png" alt="Generated Research Insights Markdown report" width="900">

</div>

## Technology stack

| Area | Technologies |
|---|---|
| Language | Python |
| Workflow orchestration | LangGraph |
| LLM inference | Ollama (`qwen3.5:4b` by default) |
| Data validation and schemas | Pydantic |
| Research discovery | arXiv, Semantic Scholar, OpenAlex |
| PDF processing | pypdf |
| Dashboard | Streamlit |
| Data handling | pandas |
| Optional spreadsheet integration | Google Sheets via gspread and Google Auth |
| Testing | pytest |

## Getting started

### Prerequisites

- Python 3.10 or newer recommended.
- [Ollama](https://ollama.com/download) installed and running.
- Sufficient memory and disk space for the selected local model and downloaded papers.
- Internet access for scholarly-source queries and PDF downloads.

### 1. Clone the repository

```bash
git clone <YOUR-GITHUB-REPOSITORY-URL>
cd AI-Research-Assistant
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start Ollama and pull the model

```bash
ollama pull qwen3.5:4b
ollama list
```

The default configuration expects Ollama at `http://localhost:11434` and uses `qwen3.5:4b`. You can override these values using environment variables.

### 5. Configure environment variables (optional)

Copy `.env.example` to `.env` and edit only the settings you need.

**Windows PowerShell**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux**

```bash
cp .env.example .env
```

| Variable | Purpose | Default / requirement |
|---|---|---|
| `OLLAMA_MODEL` | Local model used for analysis and insights | `qwen3.5:4b` |
| `OLLAMA_BASE_URL` | Ollama server URL | `http://localhost:11434` |
| `SEMANTIC_SCHOLAR_API_KEY` | Optional API key for Semantic Scholar | Optional |
| `OPENALEX_EMAIL` | Contact email for OpenAlex polite-pool requests | Optional |
| `INSIGHTS_NOTES_BUDGET` | Character budget for notes passed to the insights agent | `14000` |
| `MONITOR_INTERVAL_SECONDS` | Default interval for scheduled runs | `3600` |
| `GOOGLE_SHEET_ID` | Target spreadsheet ID | Optional |
| `GOOGLE_CREDENTIALS_PATH` | Service-account credentials JSON path | Optional |
| `GOOGLE_SHEET_WORKSHEET` | Worksheet/tab name | Optional |

Google Sheets sync is optional. To enable it, configure the spreadsheet ID and service-account credentials, then share the spreadsheet with the service-account email. Never commit `.env`, service-account credentials, API keys, downloaded papers, or private research data.

## Run the full workflow

Run all three agents in sequence:

```bash
python -m src.orchestrator --category cs.CV --query "computer vision" --papers 3
```

Useful options:

| Argument | Description |
|---|---|
| `--category` | arXiv category; default is `cs.CV` |
| `--query` | Semantic Scholar query; defaults to `computer vision` |
| `--s2-limit` | Maximum Semantic Scholar results to fetch; default is `10` |
| `--openalex-query` | OpenAlex query; defaults to `--query` |
| `--openalex-limit` | Maximum OpenAlex results to fetch; default is `10` |
| `--max-results` | Maximum arXiv results to fetch; default is `10` |
| `--papers` | Number of papers to download/analyze; default is `3` |
| `--keywords` | Optional keywords used during filtering |
| `--no-sheets` | Disable Google Sheets synchronization |
| `--schedule` | Run the complete workflow repeatedly |
| `--interval` | Seconds between scheduled runs |
| `--max-runs` | Optional limit for scheduled runs |

For a one-time run without Google Sheets:

```bash
python -m src.orchestrator --category cs.CV --query "computer vision" --papers 3 --no-sheets
```

### Run individual stages

You can also run each stage independently.

**Discovery and monitoring**

```bash
python -m src.main --category cs.CV --query "computer vision" --download-limit 3 --no-sheets
```

**Analyze downloaded PDFs**

```bash
python -m src.analysis --limit 3
```

Analyze one specific PDF:

```bash
python -m src.analysis --pdf "data/papers/your-paper.pdf"
```

**Generate insights from saved analyses**

```bash
python -m src.insights --limit 3
```

The insights stage requires at least two analysis records.

## Launch the dashboard

After a successful workflow run, start Streamlit:

```bash
streamlit run dashboard.py
```

Open the local URL printed in the terminal (usually `http://localhost:8501`).

The dashboard reads saved JSON reports from `data/reports/`. Select a saved report in the sidebar to explore it. You can also select at least two analyzed papers and use **Generate report** to create a new comparison.

To stop the dashboard, press `Ctrl+C` in the terminal running Streamlit.

## Output structure

Runtime data is generated locally and intentionally excluded from version control.

```text
data/
├── papers/       # Downloaded research PDFs
├── analysis/     # Structured per-paper analysis JSON files
├── reports/      # Insights JSON and Markdown reports
└── seen_papers.json
```

The dashboard consumes the JSON reports in `data/reports/`. The Markdown report is useful for reading, exporting, and sharing.

## Testing

Run the test suite from the repository root:

```bash
pytest -v
```

The tests cover core paper models, discovery clients and filtering, PDF downloads, analysis, insights generation, orchestration, monitoring, and the optional Google Sheets integration.

## Responsible use and limitations

- **Research support, not scientific verification:** Model-generated summaries, comparisons, and gaps must be checked against the original papers before being cited or used to make research claims.
- **Source and access limitations:** Search results and PDF availability depend on the external scholarly services and publishers. Not every discovered paper will have an accessible downloadable PDF.
- **Extraction quality:** PDF text extraction may be incomplete for scanned, image-heavy, or complex-layout documents. OCR fallback requires additional optional dependencies and system tools.
- **LLM limitations:** Local model outputs can omit details, misinterpret context, or generate unsupported statements. The project applies structured schemas and conservative support checks, but these do not guarantee correctness.
- **Comparability:** Different datasets, tasks, and metrics should not be treated as directly comparable.
- **Research-gap status:** A proposed gap is a lead for further investigation, not proof that no prior work exists.

## Repository structure

```text
.
├── dashboard.py
├── requirements.txt
├── .env.example
├── src/
│   ├── discovery/       # Scholarly search, filtering, deduplication and PDF download
│   ├── analysis/        # PDF extraction, chunking and paper-level analysis
│   ├── insights/        # Cross-paper comparison and report generation
│   ├── orchestrator/    # LangGraph full-workflow orchestration
│   ├── integrations/    # Optional Google Sheets integration
│   ├── monitoring/      # Scheduled discovery and monitoring
│   └── models/          # Shared paper data model
├── tests/               # Automated tests
└── docs/
    └── images/          # README screenshots
```

## Future improvements

Potential directions for further development include stronger PDF-layout and OCR handling, richer provenance at claim level, configurable domain-specific evaluation, more robust comparison across larger paper collections, and deployment options beyond a local Streamlit instance.

---

<div align="center">

**AI Research Assistant**  
*Turning scattered research papers into structured, evidence-aware insights.*

</div>
