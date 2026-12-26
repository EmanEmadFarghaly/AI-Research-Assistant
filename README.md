# AI Research Assistant

Discovers recent research papers from **arXiv**, **Semantic Scholar**, and **OpenAlex**, deduplicates and filters them, downloads valid PDFs, syncs metadata and analysis summaries to **Google Sheets**, and supports **scheduled monitoring** for both discovery and the full multi-agent workflow.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and configure optional integrations:

- `SEMANTIC_SCHOLAR_API_KEY` — Optional Semantic Scholar API key for higher rate limits.
- `OPENALEX_EMAIL` — Optional contact email sent as `mailto` to OpenAlex for the polite pool.
- `GOOGLE_SHEET_ID` — Target Google Sheet ID from the spreadsheet URL.
- `GOOGLE_CREDENTIALS_PATH` — Path to your Google service account JSON credentials file (e.g., `credentials.json`). Share the target spreadsheet with the service account email.
- `GOOGLE_SHEET_WORKSHEET` — Optional worksheet tab name (defaults to the first tab).
- `MONITOR_INTERVAL_SECONDS` — Default interval between scheduled runs (default: `3600`).
- `OLLAMA_MODEL` / `OLLAMA_BASE_URL` — Local Ollama model (default: `qwen3.5:4b`) and server URL.
- `INSIGHTS_NOTES_BUDGET` — Optional character budget for Agent 3 comparison prompts (default: `14000`).

## Usage

Run a single discovery and sync cycle:

```bash
python -m src.main
```

Customize sources and filters (pass `--query ""` or `--openalex-query ""` to skip Semantic Scholar or OpenAlex):

```bash
python -m src.main --category cs.CV --max-results 10 --query "object detection" --s2-limit 10 --openalex-limit 10 --download-limit 3
```

Run scheduled monitoring continuously (e.g., every hour):

```bash
python -m src.main --schedule --interval 3600
```

Limit the number of scheduled runs or skip Google Sheets sync:

```bash
python -m src.main --schedule --interval 60 --max-runs 3 --no-sheets
```

You can also trigger `python -m src.main` from Windows Task Scheduler or cron for OS-level scheduling.

## Testing

```bash
pytest -v
```

## Paper Analysis Agent (Agent 2)

Reads PDFs (with optional OCR fallback for scanned PDFs if `pytesseract`, `pdf2image`, and Tesseract are installed), splits them into chunks, and uses a local open-source model
through [Ollama](https://ollama.com) to extract a summary, methodology,
datasets, results, limitations and future work. No LLM API key is needed.

```bash
ollama pull qwen3.5:4b
python -m src.analysis --limit 1
```

Output: one JSON file per paper in `data/analysis/` (input for Agent 3).

Orchestrator integration:

```python
from src.analysis.node import make_analysis_node
graph.add_node("analysis", make_analysis_node(limit=3))
```

## Research Insights Agent (Agent 3)

Compares the papers analyzed by Agent 2: methodologies, results, common
limitations and potential research gaps. It needs at least 2 analyzed papers
and uses the same Ollama model.

```bash
python -m src.insights --limit 5
```

Output: a Markdown report and a JSON file in `data/reports/`. Every finding
cites its papers (P1, P2, ...). Findings that cite no real paper, or contain
numbers missing from the cited papers, are removed and counted in the report.

### Dashboard

```bash
streamlit run dashboard.py
```

## Full workflow (Orchestrator)

Runs Discovery (arXiv, Semantic Scholar newest-first, and OpenAlex newest-first), Analysis, and Insights in order with LangGraph:

```bash
python -m src.orchestrator --category cs.CV --query "computer vision" --papers 3
```

Run the full 3-agent workflow continuously on a schedule:

```bash
python -m src.orchestrator --schedule --interval 3600 --papers 3
```

When `GOOGLE_SHEET_ID` and `GOOGLE_CREDENTIALS_PATH` are set, discovered papers
are saved after Discovery and their status and extracted analysis fields
(`analysis_level`, `summary`, `methodology`, `datasets`, `results`,
`limitations`, `future_work`) are updated after Analysis. Use `--no-sheets` to
skip syncing.
