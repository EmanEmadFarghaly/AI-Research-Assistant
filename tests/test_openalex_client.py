from datetime import date
from unittest.mock import Mock

import pytest

from src.discovery.openalex_client import OpenAlexClient, reconstruct_abstract


def sample_response():
    return {
        "results": [
            {
                "id": "https://openalex.org/W123456789",
                "display_name": "Vision  Transformers\nRevisited",
                "authorships": [
                    {"author": {"display_name": "Author A"}},
                    {"author": {"display_name": "Author B"}},
                ],
                "abstract_inverted_index": {
                    "A": [0],
                    "new": [1],
                    "vision": [2],
                    "model.": [3],
                },
                "publication_date": "2026-11-15",
                "doi": "https://doi.org/10.1234/openalex-example",
                "best_oa_location": {"pdf_url": "https://example.com/oa.pdf"},
                "open_access": {"oa_url": "https://example.com/fallback.pdf"},
                "topics": [
                    {"display_name": "Computer Vision"},
                    {"display_name": "Deep Learning"},
                ],
            }
        ]
    }


def test_reconstruct_abstract():
    assert reconstruct_abstract({"world": [1], "Hello": [0]}) == "Hello world"
    assert reconstruct_abstract(None) is None
    assert reconstruct_abstract({}) is None


def test_search_papers_sorts_newest_and_parses_work():
    client = OpenAlexClient(mailto="user@example.com")

    mock_response = Mock()
    mock_response.json.return_value = sample_response()
    mock_response.raise_for_status = Mock()
    client.session.get = Mock(return_value=mock_response)

    papers = client.search_papers(
        query="computer vision",
        limit=5,
        from_publication_date="2026-01-01",
    )

    assert len(papers) == 1
    paper = papers[0]
    assert paper.paper_id == "openalex:W123456789"
    assert paper.title == "Vision Transformers Revisited"
    assert paper.authors == ["Author A", "Author B"]
    assert paper.abstract == "A new vision model."
    assert paper.publication_date == date(2026, 11, 15)
    assert paper.source == "openalex"
    assert paper.doi == "10.1234/openalex-example"
    assert str(paper.paper_url) == "https://doi.org/10.1234/openalex-example"
    assert str(paper.pdf_url) == "https://example.com/oa.pdf"
    assert paper.keywords == ["Computer Vision", "Deep Learning"]

    params = client.session.get.call_args.kwargs["params"]
    assert params["sort"] == "publication_date:desc"
    assert params["filter"] == "has_abstract:true,from_publication_date:2026-01-01"
    assert params["per_page"] == 5
    assert params["mailto"] == "user@example.com"


def test_search_papers_rejects_invalid_inputs():
    client = OpenAlexClient()

    with pytest.raises(ValueError):
        client.search_papers(query="   ")

    with pytest.raises(ValueError):
        client.search_papers(limit=0)

    with pytest.raises(ValueError):
        client.search_papers(limit=101)
