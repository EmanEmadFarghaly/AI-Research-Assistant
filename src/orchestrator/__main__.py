"""Run all three agents: python -m src.orchestrator [--papers N]"""

import argparse
import os

from dotenv import load_dotenv

from src.analysis.node import make_analysis_node
from src.integrations.google_sheets_client import GoogleSheetsClient
from src.orchestrator.graph import (
    build_graph,
    make_discovery_node,
    run_scheduled_workflow,
)

load_dotenv()


def main() -> None:
    default_interval = int(os.getenv("MONITOR_INTERVAL_SECONDS", "3600"))

    parser = argparse.ArgumentParser(description="Run the full research workflow.")
    parser.add_argument("--category", default="cs.CV", help="arXiv category.")
    parser.add_argument(
        "--query",
        default="computer vision",
        help="Semantic Scholar query (pass empty string to skip).",
    )
    parser.add_argument(
        "--s2-limit",
        type=int,
        default=10,
        help="Maximum Semantic Scholar results to fetch (default: 10).",
    )
    parser.add_argument(
        "--openalex-query",
        default=None,
        help="OpenAlex query (defaults to --query; pass empty string to skip).",
    )
    parser.add_argument(
        "--openalex-limit",
        type=int,
        default=10,
        help="Maximum OpenAlex results to fetch (default: 10).",
    )
    parser.add_argument("--keywords", nargs="*", help="Keep only matching papers.")
    parser.add_argument("--max-results", type=int, default=10)
    parser.add_argument("--papers", type=int, default=3, help="Papers to analyze.")
    parser.add_argument("--no-sheets", action="store_true")
    parser.add_argument(
        "--schedule",
        action="store_true",
        help="Run the full workflow repeatedly on a fixed interval.",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=default_interval,
        help=(
            "Interval in seconds between scheduled runs "
            f"(default: {default_interval})."
        ),
    )
    parser.add_argument(
        "--max-runs",
        type=int,
        default=None,
        help="Optional maximum number of scheduled runs.",
    )
    args = parser.parse_args()

    sheets = GoogleSheetsClient(
        worksheet_name=os.getenv("GOOGLE_SHEET_WORKSHEET") or None
    )
    if args.no_sheets or not sheets.is_configured():
        print("Google Sheets sync is off.")
        sheets = None

    semantic_scholar_query = args.query.strip() or None
    openalex_query = (
        semantic_scholar_query
        if args.openalex_query is None
        else (args.openalex_query.strip() or None)
    )

    graph = build_graph(
        discovery=make_discovery_node(
            sheets_client=sheets,
            category=args.category,
            max_results=args.max_results,
            download_limit=args.papers,
            semantic_scholar_query=semantic_scholar_query,
            semantic_scholar_limit=args.s2_limit,
            openalex_query=openalex_query,
            openalex_limit=args.openalex_limit,
            keywords=args.keywords,
        ),
        analysis=make_analysis_node(limit=args.papers, sheets_client=sheets),
    )

    if args.schedule:
        run_scheduled_workflow(
            graph,
            interval_seconds=args.interval,
            max_runs=args.max_runs,
        )
        return

    state = graph.invoke({})

    print(f"\nPapers found: {len(state.get('papers', []))}")
    print(f"Papers analyzed: {len(state.get('analyses', []))}")
    for error in state.get("errors", []):
        print(f"Error: {error}")
    if not state.get("report_path"):
        raise SystemExit("No report was generated.")
    print(f"Report: {state['report_path']}")


if __name__ == "__main__":
    main()
