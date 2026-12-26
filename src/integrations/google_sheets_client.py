import os
from pathlib import Path

import gspread
from dotenv import load_dotenv
from google.oauth2.service_account import Credentials

from src.analysis.schemas import AnalysisRecord
from src.models.paper import Paper


load_dotenv()

# Google Sheets cells are limited to 50,000 characters.
MAX_CELL_LENGTH = 49000


def _clip(text: str, limit: int = MAX_CELL_LENGTH) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _col_letter(index: int) -> str:
    """Convert a 1-based column number to a spreadsheet column letter."""

    letters = ""
    while index > 0:
        index, rem = divmod(index - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


class GoogleSheetsClient:
    """Client responsible for syncing research papers to Google Sheets."""

    SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]

    HEADERS = [
        "paper_id",
        "title",
        "authors",
        "abstract",
        "publication_date",
        "source",
        "doi",
        "paper_url",
        "pdf_url",
        "pdf_path",
        "keywords",
        "status",
    ]

    ANALYSIS_HEADERS = [
        "analysis_level",
        "summary",
        "methodology",
        "datasets",
        "results",
        "limitations",
        "future_work",
    ]

    EXTENDED_HEADERS = HEADERS + ANALYSIS_HEADERS

    def __init__(
        self,
        sheet_id: str | None = None,
        credentials_path: str | None = None,
        worksheet_name: str | None = None,
        client: gspread.Client | None = None,
    ):
        self.sheet_id = (
            sheet_id
            if sheet_id is not None
            else os.getenv("GOOGLE_SHEET_ID")
        )
        self.credentials_path = (
            credentials_path
            if credentials_path is not None
            else os.getenv("GOOGLE_CREDENTIALS_PATH")
        )
        self.worksheet_name = worksheet_name
        self.client = client
        self._worksheet: gspread.Worksheet | None = None

    def is_configured(self) -> bool:
        """Return True when required Google Sheets settings are present."""

        return bool(self.sheet_id and self.credentials_path)

    def connect(self) -> gspread.Worksheet:
        """Authenticate and return the target Google Sheets worksheet."""

        if self._worksheet is not None:
            return self._worksheet

        if not self.sheet_id:
            raise ValueError("GOOGLE_SHEET_ID is not configured.")

        if self.client is None:
            if not self.credentials_path:
                raise ValueError(
                    "GOOGLE_CREDENTIALS_PATH is not configured."
                )

            credentials_file = Path(self.credentials_path)

            if not credentials_file.exists():
                raise FileNotFoundError(
                    f"Google credentials file not found: "
                    f"{credentials_file}"
                )

            credentials = Credentials.from_service_account_file(
                str(credentials_file),
                scopes=self.SCOPES,
            )
            self.client = gspread.authorize(credentials)

        spreadsheet = self.client.open_by_key(self.sheet_id)

        if self.worksheet_name:
            try:
                worksheet = spreadsheet.worksheet(self.worksheet_name)
            except gspread.WorksheetNotFound:
                worksheet = spreadsheet.add_worksheet(
                    title=self.worksheet_name,
                    rows=100,
                    cols=len(self.HEADERS),
                )
        else:
            worksheet = spreadsheet.sheet1

        self._ensure_headers(worksheet)
        self._worksheet = worksheet
        return worksheet

    @classmethod
    def _ensure_headers(cls, worksheet: gspread.Worksheet) -> None:
        """Write column headers to row 1 if the worksheet is empty."""

        first_row = worksheet.row_values(1)

        if not first_row:
            worksheet.update(
                range_name="A1",
                values=[cls.HEADERS],
                value_input_option="RAW",
            )
        elif first_row not in (cls.HEADERS, cls.EXTENDED_HEADERS):
            raise ValueError(
                "Worksheet headers do not match expected schema: "
                f"{cls.HEADERS}"
            )

    @classmethod
    def _ensure_extended_headers(cls, worksheet: gspread.Worksheet) -> None:
        """Upgrade row 1 to include analysis columns when needed."""

        first_row = worksheet.row_values(1)
        if first_row == cls.EXTENDED_HEADERS:
            return
        if first_row not in ([], cls.HEADERS):
            raise ValueError(
                "Worksheet headers do not match expected schema: "
                f"{cls.EXTENDED_HEADERS}"
            )
        col_count = getattr(worksheet, "col_count", None)
        if isinstance(col_count, int) and col_count < len(cls.EXTENDED_HEADERS):
            worksheet.resize(cols=len(cls.EXTENDED_HEADERS))
        worksheet.update(
            range_name="A1",
            values=[cls.EXTENDED_HEADERS],
            value_input_option="RAW",
        )

    @staticmethod
    def paper_to_row(paper: Paper) -> list[str]:
        """Convert a Paper model into a flat list of sheet cell values."""

        return [
            paper.paper_id,
            paper.title,
            "; ".join(paper.authors),
            paper.abstract or "",
            (
                paper.publication_date.isoformat()
                if paper.publication_date
                else ""
            ),
            paper.source,
            paper.doi or "",
            str(paper.paper_url),
            str(paper.pdf_url) if paper.pdf_url else "",
            paper.pdf_path or "",
            "; ".join(paper.keywords),
            paper.status,
        ]

    @staticmethod
    def get_existing_paper_ids(
        worksheet: gspread.Worksheet
    ) -> set[str]:
        """Return paper IDs already stored in the worksheet."""

        values = worksheet.col_values(1)

        return {
            value.strip()
            for value in values[1:]
            if value and value.strip()
        }

    def sync_papers(self, papers: list[Paper]) -> dict[str, int]:
        """
        Append new papers to Google Sheets, skipping duplicates by paper_id.

        Returns:
            A summary dictionary with "added" and "skipped" counts.
        """

        worksheet = self.connect()
        existing_ids = self.get_existing_paper_ids(worksheet)

        rows_to_add = []
        skipped = 0

        for paper in papers:
            paper_id = paper.paper_id.strip()

            if paper_id in existing_ids:
                skipped += 1
                continue

            existing_ids.add(paper_id)
            rows_to_add.append(self.paper_to_row(paper))

        if rows_to_add:
            worksheet.append_rows(
                rows_to_add,
                value_input_option="RAW",
            )

        return {
            "added": len(rows_to_add),
            "skipped": skipped,
        }

    @staticmethod
    def analysis_to_cells(record: AnalysisRecord) -> list[str]:
        """Convert an AnalysisRecord into cell values matching ANALYSIS_HEADERS."""

        analysis = record.analysis
        return [
            record.analysis_level,
            _clip(analysis.summary),
            _clip(analysis.methodology),
            _clip("; ".join(analysis.datasets)),
            _clip("; ".join(analysis.results)),
            _clip("; ".join(analysis.limitations)),
            _clip("; ".join(analysis.future_work)),
        ]

    def update_analyses(
        self,
        records: list[AnalysisRecord],
        papers: list[Paper] | None = None,
    ) -> dict[str, int]:
        """Write Agent 2 status and analysis fields onto existing sheet rows.

        Automatically appends ANALYSIS_HEADERS to row 1 if the sheet still uses
        the original 12-column schema.
        """

        worksheet = self.connect()
        self._ensure_extended_headers(worksheet)

        col_values = worksheet.col_values(1)
        row_by_id = {
            value.strip(): row_index
            for row_index, value in enumerate(col_values[1:], start=2)
            if value and value.strip()
        }
        status_by_id = {
            paper.paper_id.strip(): paper.status for paper in (papers or [])
        }

        status_col = _col_letter(self.HEADERS.index("status") + 1)
        analysis_start_col = _col_letter(len(self.HEADERS) + 1)
        analysis_end_col = _col_letter(len(self.EXTENDED_HEADERS))

        updates: list[dict] = []
        updated_ids: set[str] = set()
        skipped = 0

        for record in records:
            paper_id = record.paper_id.strip()
            row_index = row_by_id.get(paper_id)
            if row_index is None:
                skipped += 1
                continue

            status = status_by_id.get(paper_id, "processed")
            updates.append({
                "range": f"{status_col}{row_index}",
                "values": [[status]],
            })
            updates.append({
                "range": f"{analysis_start_col}{row_index}:{analysis_end_col}{row_index}",
                "values": [self.analysis_to_cells(record)],
            })
            updated_ids.add(paper_id)

        # Also update status for papers that failed analysis without a record.
        for paper_id, status in status_by_id.items():
            if paper_id in updated_ids or status != "failed":
                continue
            row_index = row_by_id.get(paper_id)
            if row_index is not None:
                updates.append({
                    "range": f"{status_col}{row_index}",
                    "values": [[status]],
                })

        if updates:
            worksheet.batch_update(updates, value_input_option="RAW")

        return {
            "updated": len(updated_ids),
            "skipped": skipped,
        }
