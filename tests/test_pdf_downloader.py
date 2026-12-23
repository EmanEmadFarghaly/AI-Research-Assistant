from datetime import date
from unittest.mock import Mock

import pytest

from src.models.paper import Paper
from src.discovery.pdf_downloader import PDFDownloader


def create_test_paper():
    return Paper(
        paper_id="arxiv:2612.12345",
        title="Computer Vision Research",
        authors=["Author A"],
        abstract="A research paper.",
        publication_date=date(2026, 12, 20),
        source="arxiv",
        paper_url="https://arxiv.org/abs/2612.12345",
        pdf_url="https://arxiv.org/pdf/2612.12345",
    )


def test_successful_pdf_download(tmp_path):
    paper = create_test_paper()
    downloader = PDFDownloader(output_dir=str(tmp_path))

    mock_response = Mock()
    mock_response.iter_content.return_value = [
        b"%PDF-1.4\n",
        b"Test PDF content"
    ]
    mock_response.raise_for_status.return_value = None

    downloader.session.get = Mock(return_value=mock_response)

    result = downloader.download_pdf(paper)

    assert result.endswith("arxiv_2612.12345.pdf")
    assert paper.status == "downloaded"
    assert paper.pdf_path == result

    with open(result, "rb") as file:
        assert file.read(5) == b"%PDF-"

    mock_response.close.assert_called_once()


def test_invalid_pdf_content(tmp_path):
    paper = create_test_paper()
    downloader = PDFDownloader(output_dir=str(tmp_path))

    mock_response = Mock()
    mock_response.iter_content.return_value = [
        b"<html>Not a PDF</html>"
    ]
    mock_response.raise_for_status.return_value = None

    downloader.session.get = Mock(return_value=mock_response)

    with pytest.raises(ValueError):
        downloader.download_pdf(paper)

    assert paper.status == "failed"
    assert not list(tmp_path.glob("*.part"))
    assert not list(tmp_path.glob("*.pdf"))


def test_missing_pdf_url(tmp_path):
    paper = create_test_paper()
    paper.pdf_url = None

    downloader = PDFDownloader(output_dir=str(tmp_path))

    with pytest.raises(ValueError):
        downloader.download_pdf(paper)

    assert paper.status == "failed"


def test_existing_pdf_is_reused(tmp_path):
    paper = create_test_paper()
    downloader = PDFDownloader(output_dir=str(tmp_path))

    existing_file = tmp_path / "arxiv_2612.12345.pdf"
    existing_file.write_bytes(b"%PDF-1.4\nExisting PDF")

    downloader.session.get = Mock()

    result = downloader.download_pdf(paper)

    assert result == str(existing_file)
    assert paper.status == "downloaded"
    downloader.session.get.assert_not_called()
