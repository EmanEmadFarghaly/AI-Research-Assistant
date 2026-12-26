from datetime import date
from unittest.mock import Mock

import gspread
import pytest

from src.analysis.schemas import AnalysisRecord, PaperAnalysis
from src.integrations.google_sheets_client import GoogleSheetsClient
from src.models.paper import Paper


def create_paper(paper_id="arxiv:2612.12345", status="new", pdf_path=None):
    return Paper(
        paper_id=paper_id,
        title="Deep Learning for Vision",
        authors=["Author A", "Author B"],
        abstract="A computer vision paper.",
        publication_date=date(2026, 12, 20),
        source="arxiv",
        doi="10.1234/example",
        paper_url="https://arxiv.org/abs/2612.12345",
        pdf_url="https://arxiv.org/pdf/2612.12345",
        pdf_path=pdf_path,
        keywords=["cs.CV", "cs.LG"],
        status=status,
    )


def build_mock_gspread(first_row=None, col_values=None):
    worksheet = Mock()
    worksheet.row_values.return_value = first_row if first_row is not None else []
    worksheet.col_values.return_value = (
        col_values if col_values is not None else ["paper_id"]
    )

    spreadsheet = Mock()
    spreadsheet.sheet1 = worksheet
    spreadsheet.worksheet.return_value = worksheet

    client = Mock()
    client.open_by_key.return_value = spreadsheet

    return client, spreadsheet, worksheet


def test_paper_to_row():
    paper = create_paper(status="downloaded", pdf_path="data/papers/p1.pdf")

    row = GoogleSheetsClient.paper_to_row(paper)

    assert len(row) == len(GoogleSheetsClient.HEADERS)
    assert row[0] == "arxiv:2612.12345"
    assert row[1] == "Deep Learning for Vision"
    assert row[2] == "Author A; Author B"
    assert row[4] == "2026-12-20"
    assert row[5] == "arxiv"
    assert row[9] == "data/papers/p1.pdf"
    assert row[10] == "cs.CV; cs.LG"
    assert row[11] == "downloaded"


def test_is_configured():
    unconfigured = GoogleSheetsClient(sheet_id="", credentials_path="")
    configured = GoogleSheetsClient(
        sheet_id="sheet-123",
        credentials_path="credentials.json"
    )

    assert unconfigured.is_configured() is False
    assert configured.is_configured() is True


def test_connect_writes_headers_for_empty_sheet():
    mock_client, _, worksheet = build_mock_gspread(first_row=[])
    sheets = GoogleSheetsClient(
        sheet_id="sheet-123",
        client=mock_client
    )

    connected = sheets.connect()

    assert connected is worksheet
    worksheet.update.assert_called_once_with(
        range_name="A1",
        values=[GoogleSheetsClient.HEADERS],
        value_input_option="RAW",
    )


def test_connect_creates_missing_named_worksheet():
    mock_client, spreadsheet, worksheet = build_mock_gspread(first_row=[])
    spreadsheet.worksheet.side_effect = gspread.WorksheetNotFound("missing")
    spreadsheet.add_worksheet.return_value = worksheet

    sheets = GoogleSheetsClient(
        sheet_id="sheet-123",
        worksheet_name="Papers",
        client=mock_client
    )

    connected = sheets.connect()

    assert connected is worksheet
    spreadsheet.add_worksheet.assert_called_once_with(
        title="Papers",
        rows=100,
        cols=len(GoogleSheetsClient.HEADERS),
    )


def test_connect_rejects_mismatched_headers():
    mock_client, _, _ = build_mock_gspread(first_row=["wrong", "headers"])
    sheets = GoogleSheetsClient(
        sheet_id="sheet-123",
        client=mock_client
    )

    with pytest.raises(ValueError, match="headers"):
        sheets.connect()


def test_connect_requires_sheet_id():
    sheets = GoogleSheetsClient(sheet_id="", credentials_path="creds.json")

    with pytest.raises(ValueError, match="GOOGLE_SHEET_ID"):
        sheets.connect()


def test_connect_requires_existing_credentials_file(tmp_path):
    missing_path = tmp_path / "missing.json"
    sheets = GoogleSheetsClient(
        sheet_id="sheet-123",
        credentials_path=str(missing_path)
    )

    with pytest.raises(FileNotFoundError):
        sheets.connect()


def test_sync_papers_appends_only_new_papers():
    mock_client, _, worksheet = build_mock_gspread(
        first_row=GoogleSheetsClient.HEADERS,
        col_values=["paper_id", "arxiv:existing"],
    )
    sheets = GoogleSheetsClient(
        sheet_id="sheet-123",
        client=mock_client
    )

    papers = [
        create_paper(paper_id="arxiv:existing"),
        create_paper(paper_id="arxiv:new-1"),
        create_paper(paper_id="arxiv:new-1"),
        create_paper(paper_id="semantic_scholar:new-2"),
    ]

    result = sheets.sync_papers(papers)

    assert result == {"added": 2, "skipped": 2}
    worksheet.append_rows.assert_called_once()
    appended_rows = worksheet.append_rows.call_args.args[0]
    assert [row[0] for row in appended_rows] == [
        "arxiv:new-1",
        "semantic_scholar:new-2",
    ]
    assert worksheet.append_rows.call_args.kwargs["value_input_option"] == "RAW"


def test_sync_papers_skips_append_when_no_new_papers():
    mock_client, _, worksheet = build_mock_gspread(
        first_row=GoogleSheetsClient.HEADERS,
        col_values=["paper_id", "arxiv:existing"],
    )
    sheets = GoogleSheetsClient(
        sheet_id="sheet-123",
        client=mock_client
    )

    result = sheets.sync_papers([create_paper(paper_id="arxiv:existing")])

    assert result == {"added": 0, "skipped": 1}
    worksheet.append_rows.assert_not_called()


def test_connect_accepts_extended_headers():
    mock_client, _, worksheet = build_mock_gspread(
        first_row=GoogleSheetsClient.EXTENDED_HEADERS
    )
    sheets = GoogleSheetsClient(sheet_id="sheet-123", client=mock_client)
    assert sheets.connect() is worksheet


def test_update_analyses_upgrades_headers_and_updates_rows():
    mock_client, _, worksheet = build_mock_gspread(
        first_row=GoogleSheetsClient.HEADERS,
        col_values=["paper_id", "arxiv:1", "arxiv:2"],
    )
    worksheet.col_count = len(GoogleSheetsClient.HEADERS)
    sheets = GoogleSheetsClient(sheet_id="sheet-123", client=mock_client)

    record = AnalysisRecord(
        paper_id="arxiv:1",
        title="Paper 1",
        analysis_level="full_text",
        model="qwen3.5:4b",
        analysis=PaperAnalysis(
            summary="Concise summary.",
            methodology="Transformer.",
            datasets=["COCO"],
            results=["mAP 51.2"],
            limitations=["Slow"],
            future_work=["Speed up"],
        ),
    )
    missing_record = record.model_copy(update={"paper_id": "arxiv:missing"})
    failed_paper = create_paper(paper_id="arxiv:2", status="failed")

    result = sheets.update_analyses(
        [record, missing_record],
        papers=[create_paper(paper_id="arxiv:1", status="processed"), failed_paper],
    )

    assert result == {"updated": 1, "skipped": 1}
    worksheet.resize.assert_called_once_with(
        cols=len(GoogleSheetsClient.EXTENDED_HEADERS)
    )
    worksheet.update.assert_called_once_with(
        range_name="A1",
        values=[GoogleSheetsClient.EXTENDED_HEADERS],
        value_input_option="RAW",
    )
    updates = worksheet.batch_update.call_args.args[0]
    assert updates[0] == {"range": "L2", "values": [["processed"]]}
    assert updates[1]["range"] == "M2:S2"
    assert updates[1]["values"][0][:3] == [
        "full_text",
        "Concise summary.",
        "Transformer.",
    ]
    assert updates[2] == {"range": "L3", "values": [["failed"]]}
