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