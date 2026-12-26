
from unittest.mock import Mock

import pytest
import requests

from src.discovery.discovery_pipeline import DiscoveryPipeline
from src.models.paper import Paper


def create_paper(paper_id, source="arxiv", doi=None):
    return Paper(
        paper_id=paper_id,
        title=f"Computer Vision Paper {paper_id}",
        authors=["Author A"],
        abstract="A computer vision research paper.",
        source=source,
        doi=doi,
        paper_url=f"https://arxiv.org/abs/{paper_id}",
        pdf_url=f"https://arxiv.org/pdf/{paper_id}",
    )


def test_pipeline_workflow():
    pipeline = DiscoveryPipeline()

    papers = [
        create_paper("paper-1"),
        create_paper("paper-2"),
    ]

    pipeline.arxiv_client.search_papers = Mock(
        return_value=papers
    )

    pipeline.paper_filter.deduplicate = Mock(
        return_value=papers
    )

    pipeline.paper_filter.filter_papers = Mock(
        return_value=papers
    )

    pipeline.pdf_downloader.download_pdf = Mock(
        side_effect=[
            "data/papers/paper-1.pdf",
            "data/papers/paper-2.pdf"
        ]
    )

    result = pipeline.run(
        max_results=2,
        download_limit=2
    )

    assert len(result) == 2
    assert pipeline.pdf_downloader.download_pdf.call_count == 2

    pipeline.arxiv_client.search_papers.assert_called_once()
    pipeline.paper_filter.deduplicate.assert_called_once()
    pipeline.paper_filter.filter_papers.assert_called_once()


def test_pipeline_download_limit():
    pipeline = DiscoveryPipeline()

    papers = [
        create_paper("paper-1"),
        create_paper("paper-2"),
        create_paper("paper-3"),
    ]

    pipeline.arxiv_client.search_papers = Mock(
        return_value=papers
    )
    pipeline.paper_filter.deduplicate = Mock(
        return_value=papers
    )
    pipeline.paper_filter.filter_papers = Mock(
        return_value=papers
    )
    pipeline.pdf_downloader.download_pdf = Mock(
        return_value="downloaded.pdf"
    )

    pipeline.run(
        max_results=3,
        download_limit=1
    )

    assert pipeline.pdf_downloader.download_pdf.call_count == 1


def test_pipeline_rejects_negative_download_limit():
    pipeline = DiscoveryPipeline()

    with pytest.raises(ValueError):
        pipeline.run(download_limit=-1)


def test_pipeline_merges_semantic_scholar_papers():
    pipeline = DiscoveryPipeline()

    arxiv_paper = create_paper(
        "arxiv:2612.11111",
        source="arxiv",
        doi="10.1234/shared"
    )
    duplicate_s2_paper = create_paper(
        "semantic_scholar:dup",
        source="semantic_scholar",
        doi="https://doi.org/10.1234/shared"
    )
    unique_s2_paper = create_paper(
        "semantic_scholar:unique",
        source="semantic_scholar",
        doi="10.1234/unique"
    )

    pipeline.arxiv_client.search_papers = Mock(
        return_value=[arxiv_paper]
    )
    pipeline.semantic_scholar_client.search_papers = Mock(
        return_value=[duplicate_s2_paper, unique_s2_paper]
    )
    pipeline.pdf_downloader.download_pdf = Mock(
        return_value="downloaded.pdf"
    )

    result = pipeline.run(
        max_results=1,
        download_limit=0,
        semantic_scholar_query="computer vision",
        semantic_scholar_limit=2,
        keywords=["computer vision"],
    )

    assert len(result) == 2
    assert {paper.paper_id for paper in result} == {
        "arxiv:2612.11111",
        "semantic_scholar:unique",
    }
    pipeline.semantic_scholar_client.search_papers.assert_called_once_with(
        query="computer vision",
        limit=2
    )


def test_pipeline_continues_when_semantic_scholar_fails():
    pipeline = DiscoveryPipeline()

    arxiv_paper = create_paper("arxiv:2612.11111")

    pipeline.arxiv_client.search_papers = Mock(
        return_value=[arxiv_paper]
    )
    pipeline.semantic_scholar_client.search_papers = Mock(
        side_effect=requests.RequestException("rate limited")
    )

    result = pipeline.run(
        max_results=1,
        download_limit=0,
        semantic_scholar_query="computer vision",
    )

    assert len(result) == 1
    assert result[0].paper_id == "arxiv:2612.11111"


def test_pipeline_merges_openalex_and_survives_failure():
    pipeline = DiscoveryPipeline()

    arxiv_paper = create_paper("arxiv:2612.11111", doi="10.1234/shared")
    openalex_dup = create_paper(
        "openalex:W1", source="openalex", doi="10.1234/shared"
    )
    openalex_unique = create_paper(
        "openalex:W2", source="openalex", doi="10.1234/oa-unique"
    )

    pipeline.arxiv_client.search_papers = Mock(return_value=[arxiv_paper])
    pipeline.openalex_client.search_papers = Mock(
        return_value=[openalex_dup, openalex_unique]
    )

    result = pipeline.run(
        max_results=1,
        download_limit=0,
        openalex_query="computer vision",
        openalex_limit=2,
    )

    assert {paper.paper_id for paper in result} == {
        "arxiv:2612.11111",
        "openalex:W2",
    }
    pipeline.openalex_client.search_papers.assert_called_once_with(
        query="computer vision",
        limit=2,
    )

    pipeline.openalex_client.search_papers = Mock(
        side_effect=requests.RequestException("timeout")
    )
    fallback = pipeline.run(
        max_results=1,
        download_limit=0,
        openalex_query="computer vision",
    )
    assert [paper.paper_id for paper in fallback] == ["arxiv:2612.11111"]
