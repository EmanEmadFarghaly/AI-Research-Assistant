from unittest.mock import Mock

import pytest

from src.discovery.semantic_scholar_client import (
    SemanticScholarClient
)


def sample_response():
    return {
        "data": [
            {
                "paperId": "abc123",
                "title": "Deep Learning for Computer Vision",
                "authors": [
                    {"name": "Author A"},
                    {"name": "Author B"}
                ],
                "abstract": "A research paper about computer vision.",
                "year": 2025,
                "publicationDate": "2025-06-15",
                "externalIds": {
                    "DOI": "10.1234/example",
                    "ArXiv": "2501.12345"
                },
                "openAccessPdf": {
                    "url": "https://example.com/paper.pdf"
                },
                "url": "https://www.semanticscholar.org/paper/abc123",
                "fieldsOfStudy": ["Computer Science"]
            }
        ]
    }


def test_search_papers_parses_response():
    client = SemanticScholarClient()

    mock_response = Mock()
    mock_response.json.return_value = sample_response()
    mock_response.raise_for_status = Mock()

    client.session.get = Mock(return_value=mock_response)

    papers = client.search_papers(
        query="computer vision",
        limit=1
    )

    assert len(papers) == 1

    paper = papers[0]

    assert paper.title == "Deep Learning for Computer Vision"
    assert paper.source == "semantic_scholar"
    assert paper.doi == "10.1234/example"
    assert paper.paper_id == "semantic_scholar:abc123"
    assert str(paper.paper_url) == "https://arxiv.org/abs/2501.12345"
    assert str(paper.pdf_url) == "https://example.com/paper.pdf"


def test_search_papers_without_arxiv_id():
    client = SemanticScholarClient()

    response_data = sample_response()
    response_data["data"][0]["externalIds"] = {}

    mock_response = Mock()
    mock_response.json.return_value = response_data
    mock_response.raise_for_status = Mock()

    client.session.get = Mock(return_value=mock_response)

    papers = client.search_papers(limit=1)

    assert "semanticscholar.org" in str(papers[0].paper_url)


def test_search_papers_rejects_invalid_limit():
    client = SemanticScholarClient()

    with pytest.raises(ValueError):
        client.search_papers(limit=0)

    with pytest.raises(ValueError):
        client.search_papers(limit=101)


def test_search_papers_rejects_empty_query():
    client = SemanticScholarClient()

    with pytest.raises(ValueError):
        client.search_papers(query="   ")


def test_client_sets_api_key_header():
    client = SemanticScholarClient(api_key="test-key-123")

    assert client.session.headers["x-api-key"] == "test-key-123"


def test_parse_paper_handles_empty_pdf_url_and_whitespace_title():
    client = SemanticScholarClient()

    item = sample_response()["data"][0]
    item["title"] = "  Deep   Learning\nPaper  "
    item["abstract"] = "   "
    item["openAccessPdf"] = {"url": ""}

    paper = client._parse_paper(item)

    assert paper is not None
    assert paper.title == "Deep Learning Paper"
    assert paper.abstract is None
    assert paper.pdf_url is None


def test_search_papers_retries_on_rate_limit(monkeypatch):
    monkeypatch.setattr(
        "src.discovery.semantic_scholar_client.time.sleep",
        lambda _: None
    )

    client = SemanticScholarClient(max_retries=2, retry_delay=0)

    rate_limited_response = Mock()
    rate_limited_response.status_code = 429
    rate_limited_response.headers = {"Retry-After": "0"}

    ok_response = Mock()
    ok_response.status_code = 200
    ok_response.headers = {}
    ok_response.json.return_value = sample_response()
    ok_response.raise_for_status = Mock()

    client.session.get = Mock(
        side_effect=[rate_limited_response, ok_response]
    )

    papers = client.search_papers(query="computer vision", limit=1)

    assert len(papers) == 1
    assert client.session.get.call_count == 2


def test_search_papers_uses_bulk_endpoint_sorted_by_newest():
    client = SemanticScholarClient()

    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.headers = {}
    mock_response.json.return_value = {
        "data": sample_response()["data"] * 3
    }
    mock_response.raise_for_status = Mock()
    client.session.get = Mock(return_value=mock_response)

    papers = client.search_papers(
        query="computer vision",
        limit=2,
        publication_date_or_year="2025-01-01:",
    )

    assert len(papers) == 2
    called_url = client.session.get.call_args.args[0]
    called_params = client.session.get.call_args.kwargs["params"]
    assert called_url.endswith("/paper/search/bulk")
    assert called_params["sort"] == "publicationDate:desc"
    assert called_params["publicationDateOrYear"] == "2025-01-01:"