import argparse
import os

from dotenv import load_dotenv

from src.integrations.google_sheets_client import GoogleSheetsClient
from src.monitoring.paper_monitor import PaperMonitor


load_dotenv()


def parse_args() -> argparse.Namespace:
    default_interval = int(os.getenv("MONITOR_INTERVAL_SECONDS", "3600"))

    parser = argparse.ArgumentParser(
        description="AI Research Assistant paper discovery and monitoring."
    )
    parser.add_argument(
        "--category",
        default="cs.CV",
        help="arXiv category to search (default: cs.CV).",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=10,
        help="Maximum arXiv results to fetch (default: 10).",
    )
    parser.add_argument(
        "--query",
        default="computer vision",
        help="Semantic Scholar search query (pass empty string to skip).",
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
        help="OpenAlex search query (defaults to --query; pass empty string to skip).",
    )
    parser.add_argument(
        "--openalex-limit",
        type=int,
        default=10,
        help="Maximum OpenAlex results to fetch (default: 10).",
    )
    parser.add_argument(
        "--download-limit",
        type=int,
        default=3,
        help="Maximum number of PDFs to download per run (default: 3).",
    )
    parser.add_argument(
        "--keywords",
        nargs="*",
        default=None,
        help="Optional keywords to filter papers.",
    )
    parser.add_argument(
        "--worksheet",
        default=os.getenv("GOOGLE_SHEET_WORKSHEET") or None,
        help="Optional Google Sheets worksheet tab name.",
    )
    parser.add_argument(
        "--no-sheets",
        action="store_true",
        help="Disable syncing results to Google Sheets.",
    )
    parser.add_argument(
        "--schedule",
        action="store_true",
        help="Run continuously on a fixed interval.",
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

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    sheets_client = GoogleSheetsClient(worksheet_name=args.worksheet)
    monitor = PaperMonitor(sheets_client=sheets_client)

    semantic_scholar_query = args.query.strip() or None
    openalex_query = (
        semantic_scholar_query
        if args.openalex_query is None
        else (args.openalex_query.strip() or None)
    )
    sync_sheets = not args.no_sheets

    if args.schedule:
        monitor.run_scheduled(
            interval_seconds=args.interval,
            max_runs=args.max_runs,
            category=args.category,
            max_results=args.max_results,
            download_limit=args.download_limit,
            semantic_scholar_query=semantic_scholar_query,
            semantic_scholar_limit=args.s2_limit,
            openalex_query=openalex_query,
            openalex_limit=args.openalex_limit,
            keywords=args.keywords,
            sync_sheets=sync_sheets,
        )
    else:
        summary = monitor.run_once(
            category=args.category,
            max_results=args.max_results,
            download_limit=args.download_limit,
            semantic_scholar_query=semantic_scholar_query,
            semantic_scholar_limit=args.s2_limit,
            openalex_query=openalex_query,
            openalex_limit=args.openalex_limit,
            keywords=args.keywords,
            sync_sheets=sync_sheets,
        )

        print("\n" + "=" * 70)
        print("DISCOVERY & MONITORING SUMMARY")
        print("=" * 70)
        print(f"Total papers collected: {summary['total_papers']}")
        print(f"New papers found: {summary['new_papers']}")
        print(f"Successfully downloaded: {summary['downloaded']}")
        print(f"Failed downloads: {summary['failed']}")
        print(f"Google Sheets added: {summary['sheets_added']}")
        print(f"Google Sheets skipped: {summary['sheets_skipped']}")


if __name__ == "__main__":
    main()
