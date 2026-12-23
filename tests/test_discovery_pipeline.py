
from unittest.mock import Mock

import pytest

from src.discovery.discovery_pipeline import DiscoveryPipeline
from src.models.paper import Paper


def create_paper(paper_id):
    return Paper(
        paper_id=paper_id,
        title=f"Computer Vision Paper {paper_id}",
        authors=["Author A"],
        abstract="A computer vision research paper.",
        source="arxiv",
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
