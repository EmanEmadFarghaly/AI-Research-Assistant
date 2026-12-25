# AI Research Assistant

Discovers recent research papers from **arXiv** and **Semantic Scholar**, deduplicates and filters them, downloads valid PDFs, syncs metadata to **Google Sheets**, and supports **scheduled monitoring**.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and configure optional integrations:

- `SEMANTIC_SCHOLAR_API_KEY` — Optional Semantic Scholar API key for higher rate limits.
- `GOOGLE_SHEET_ID` — Target Google Sheet ID from the spreadsheet URL.
- `GOOGLE_CREDENTIALS_PATH` — Path to your Google service account JSON credentials file (e.g., `credentials.json`). Share the target spreadsheet with the service account email.
- `GOOGLE_SHEET_WORKSHEET` — Optional worksheet tab name (defaults to the first tab).
- `MONITOR_INTERVAL_SECONDS` — Default interval between scheduled runs (default: `3600`).

## Usage

Run a single discovery and sync cycle:

```bash
python -m src.main
```

Customize sources and filters:

```bash
python -m src.main --category cs.CV --max-results 10 --query "object detection" --s2-limit 10 --download-limit 3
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

Reads PDFs, splits them into chunks, and uses a local open-source model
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
