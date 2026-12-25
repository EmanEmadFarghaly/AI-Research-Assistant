"""Run all three agents: python -m src.orchestrator [--papers N]"""

import argparse
import os

from src.analysis.node import make_analysis_node
from src.integrations.google_sheets_client import GoogleSheetsClient
from src.orchestrator.graph import build_graph, make_discovery_node


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full research workflow.")
    parser.add_argument("--category", default="cs.CV", help="arXiv category.")
    parser.add_argument("--query", default="", help="Semantic Scholar query.")
    parser.add_argument("--keywords", nargs="*", help="Keep only matching papers.")
    parser.add_argument("--max-results", type=int, default=10)
    parser.add_argument("--papers", type=int, default=3, help="Papers to analyze.")
    parser.add_argument("--no-sheets", action="store_true")
    args = parser.parse_args()

    sheets = GoogleSheetsClient(
        worksheet_name=os.getenv("GOOGLE_SHEET_WORKSHEET") or None
    )
    if args.no_sheets or not sheets.is_configured():
        print("Google Sheets sync is off.")
        sheets = None

    graph = build_graph(
        discovery=make_discovery_node(
            sheets_client=sheets,
            category=args.category,
            max_results=args.max_results,
            download_limit=args.papers,
            semantic_scholar_query=args.query.strip() or None,
            keywords=args.keywords,
        ),
        analysis=make_analysis_node(limit=args.papers),
    )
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
