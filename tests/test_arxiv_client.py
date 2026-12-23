from unittest.mock import Mock

import pytest
import feedparser

from src.discovery.arxiv_client import ArxivClient


SAMPLE_XML = """
<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
    <entry>
        <id>http://arxiv.org/abs/2612.12345v1</id>
        <title>Deep Learning for Visual Recognition</title>
        <summary>A paper about computer vision.</summary>
        <published>2026-12-20T10:00:00Z</published>
        <author><name>Author One</name></author>
        <author><name>Author Two</name></author>
        <link
            href="https://arxiv.org/pdf/2612.12345v1"
            title="pdf"
            type="application/pdf"
        />
        <category term="cs.CV" />
        <category term="cs.LG" />
    </entry>
</feed>
"""


def test_parse_entry():
    client = ArxivClient()

    feed = feedparser.parse(SAMPLE_XML)
    entry = feed.entries[0]

    paper = client._parse_entry(entry)

    assert paper.paper_id == "arxiv:2612.12345"
    assert paper.title == "Deep Learning for Visual Recognition"
    assert paper.authors == ["Author One", "Author Two"]
    assert paper.source == "arxiv"
    assert str(paper.pdf_url) == "https://arxiv.org/pdf/2612.12345v1"
    assert paper.status == "new"


def test_search_papers():
    client = ArxivClient()

    mock_response = Mock()
    mock_response.content = SAMPLE_XML.encode("utf-8")
    mock_response.raise_for_status.return_value = None

    client.session.get = Mock(return_value=mock_response)

    papers = client.search_papers(
        category="cs.CV",
        max_results=10
    )

    assert len(papers) == 1
    assert papers[0].title == "Deep Learning for Visual Recognition"

    client.session.get.assert_called_once()

    request_params = client.session.get.call_args.kwargs["params"]

    assert request_params["search_query"] == "cat:cs.CV"
    assert request_params["max_results"] == 10
    assert request_params["sortOrder"] == "descending"


def test_invalid_max_results():
    client = ArxivClient()

    with pytest.raises(ValueError):
        client.search_papers(max_results=0)

    with pytest.raises(ValueError):
        client.search_papers(max_results=101)
