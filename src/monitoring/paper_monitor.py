import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from src.discovery.discovery_pipeline import DiscoveryPipeline
from src.integrations.google_sheets_client import GoogleSheetsClient
from src.models.paper import Paper


class PaperMonitor:
    """Runs paper discovery on a schedule and tracks newly seen papers."""

    def __init__(
        self,
        pipeline: DiscoveryPipeline | None = None,
        sheets_client: GoogleSheetsClient | None = None,
        state_path: str = "data/seen_papers.json",
    ):
        self.pipeline = pipeline or DiscoveryPipeline()
        self.sheets_client = sheets_client or GoogleSheetsClient()
        self.state_path = Path(state_path)

    def load_seen_paper_ids(self) -> set[str]:
        """Load previously seen paper IDs from the local state file."""

        if not self.state_path.exists():
            return set()

        data = json.loads(self.state_path.read_text(encoding="utf-8"))

        if not isinstance(data, list):
            raise ValueError("Monitor state file must contain a JSON list.")

        return {
            str(paper_id).strip()
            for paper_id in data
            if str(paper_id).strip()
        }

    def save_seen_paper_ids(self, seen_ids: set[str]) -> None:
        """Persist seen paper IDs to the local state file."""

        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(
            json.dumps(sorted(seen_ids), indent=2),
            encoding="utf-8",
        )

    def run_once(
        self,
        category: str = "cs.CV",
        max_results: int = 10,
        download_limit: int = 3,
        semantic_scholar_query: str | None = "computer vision",
        semantic_scholar_limit: int = 10,
        openalex_query: str | None = None,
        openalex_limit: int = 10,
        keywords: list[str] | None = None,
        sync_sheets: bool = True,
    ) -> dict[str, int | str | None]:
        """Execute a single monitoring cycle."""

        timestamp = datetime.now(timezone.utc).isoformat()

        print("\n" + "=" * 70)
        print(f"MONITORING RUN - {timestamp}")
        print("=" * 70)

        seen_ids = self.load_seen_paper_ids()

        papers: list[Paper] = self.pipeline.run(
            category=category,
            max_results=max_results,
            download_limit=download_limit,
            semantic_scholar_query=semantic_scholar_query,
            semantic_scholar_limit=semantic_scholar_limit,
            openalex_query=openalex_query,
            openalex_limit=openalex_limit,
            keywords=keywords,
        )

        new_papers = [
            paper for paper in papers
            if paper.paper_id.strip() not in seen_ids
        ]

        seen_ids.update(paper.paper_id.strip() for paper in new_papers)
        self.save_seen_paper_ids(seen_ids)

        downloaded_count = sum(
            1 for paper in papers if paper.status == "downloaded"
        )
        failed_count = sum(
            1 for paper in papers if paper.status == "failed"
        )

        sheets_added = 0
        sheets_skipped = 0

        if sync_sheets and self.sheets_client.is_configured():
            print("\nSyncing papers to Google Sheets...")
            try:
                sync_result = self.sheets_client.sync_papers(papers)
                sheets_added = sync_result["added"]
                sheets_skipped = sync_result["skipped"]
                print(
                    f"Google Sheets synced: {sheets_added} added, "
                    f"{sheets_skipped} skipped"
                )
            except Exception as error:
                print(f"Google Sheets sync failed: {error}")
        elif sync_sheets:
            print(
                "\nSkipping Google Sheets sync "
                "(GOOGLE_SHEET_ID or GOOGLE_CREDENTIALS_PATH not set)."
            )

        summary: dict[str, int | str | None] = {
            "timestamp": timestamp,
            "total_papers": len(papers),
            "new_papers": len(new_papers),
            "downloaded": downloaded_count,
            "failed": failed_count,
            "sheets_added": sheets_added,
            "sheets_skipped": sheets_skipped,
        }

        print(
            f"\nRun summary: {summary['total_papers']} total, "
            f"{summary['new_papers']} new, "
            f"{summary['downloaded']} downloaded, "
            f"{summary['failed']} failed"
        )

        return summary

    def run_scheduled(
        self,
        interval_seconds: int = 3600,
        max_runs: int | None = None,
        category: str = "cs.CV",
        max_results: int = 10,
        download_limit: int = 3,
        semantic_scholar_query: str | None = "computer vision",
        semantic_scholar_limit: int = 10,
        openalex_query: str | None = None,
        openalex_limit: int = 10,
        keywords: list[str] | None = None,
        sync_sheets: bool = True,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> list[dict[str, int | str | None]]:
        """Run monitoring repeatedly at the given interval in seconds."""

        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive.")

        if max_runs is not None and max_runs < 1:
            raise ValueError("max_runs must be at least 1.")

        summaries: list[dict[str, int | str | None]] = []
        run_number = 0

        while max_runs is None or run_number < max_runs:
            run_number += 1

            try:
                summary = self.run_once(
                    category=category,
                    max_results=max_results,
                    download_limit=download_limit,
                    semantic_scholar_query=semantic_scholar_query,
                    semantic_scholar_limit=semantic_scholar_limit,
                    openalex_query=openalex_query,
                    openalex_limit=openalex_limit,
                    keywords=keywords,
                    sync_sheets=sync_sheets,
                )
                summaries.append(summary)

            except KeyboardInterrupt:
                print("\nScheduled monitoring stopped by user.")
                break

            except Exception as error:
                print(f"\nMonitoring run {run_number} failed: {error}")
                summaries.append({
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "error": str(error),
                })

            if max_runs is not None and run_number >= max_runs:
                break

            print(f"\nSleeping for {interval_seconds} seconds...")
            try:
                sleep_fn(interval_seconds)
            except KeyboardInterrupt:
                print("\nScheduled monitoring stopped by user.")
                break

        return summaries
