import os
from pathlib import Path

import gspread
from dotenv import load_dotenv
from google.oauth2.service_account import Credentials

from src.models.paper import Paper


load_dotenv()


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
        elif first_row != cls.HEADERS:
            raise ValueError(
                "Worksheet headers do not match expected schema: "
                f"{cls.HEADERS}"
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
