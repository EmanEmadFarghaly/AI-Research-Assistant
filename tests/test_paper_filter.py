import pytest
from datetime import date

from src.models.paper import Paper
from src.discovery.paper_filter import PaperFilter


def create_paper(
    paper_id,
    title,
    source="arxiv",
    doi=None,
    paper_url=None,
    abstract="Computer vision research.",
    publication_date=date(2026, 12, 20),
    keywords=None
):
    return Paper(
        paper_id=paper_id,
        title=title,
        authors=["Author A"],
        abstract=abstract,
        publication_date=publication_date,
        source=source,
        doi=doi,
        paper_url=paper_url or f"https://example.com/{paper_id}",
        pdf_url="https://example.com/paper.pdf",
        keywords=keywords or [],
    )


def test_deduplicate_using_doi():
    paper1 = create_paper(
        paper_id="arxiv:123",
        title="Computer Vision Paper",
        source="arxiv",
        doi="10.1234/example"
    )

    paper2 = create_paper(
        paper_id="semantic:456",
        title="Computer Vision Paper",
        source="semantic_scholar",
        doi="https://doi.org/10.1234/example"
    )

    result = PaperFilter.deduplicate([paper1, paper2])

    assert len(result) == 1
    assert result[0].paper_id == "arxiv:123"


def test_deduplicate_using_arxiv_url():
    paper1 = create_paper(
        paper_id="arxiv:123v1",
        title="Vision Paper",
        paper_url="https://arxiv.org/abs/2612.12345v1"
    )

    paper2 = create_paper(
        paper_id="semantic:456",
        title="Vision Paper",
        source="semantic_scholar",
        paper_url="https://arxiv.org/abs/2612.12345v2"
    )

    result = PaperFilter.deduplicate([paper1, paper2])

    assert len(result) == 1


def test_filter_by_keyword():
    paper1 = create_paper(
        paper_id="paper-1",
        title="Object Detection using Deep Learning"
    )

    paper2 = create_paper(
        paper_id="paper-2",
        title="Natural Language Processing"
    )

    result = PaperFilter.filter_papers(
        [paper1, paper2],
        keywords=["object detection"]
    )

    assert len(result) == 1
    assert result[0].paper_id == "paper-1"


def test_filter_by_date():
    paper1 = create_paper(
        paper_id="paper-1",
        title="Recent Paper",
        publication_date=date(2026, 12, 20)
    )

    paper2 = create_paper(
        paper_id="paper-2",
        title="Older Paper",
        publication_date=date(2025, 5, 10)
    )

    result = PaperFilter.filter_papers(
        [paper1, paper2],
        start_date=date(2026, 1, 1),
        end_date=date(2026, 12, 31)
    )

    assert len(result) == 1
    assert result[0].paper_id == "paper-1"


def test_require_abstract():
    paper1 = create_paper(
        paper_id="paper-1",
        title="Paper with abstract",
        abstract="A computer vision paper."
    )

    paper2 = create_paper(
        paper_id="paper-2",
        title="Paper without abstract",
        abstract=""
    )

    result = PaperFilter.filter_papers(
        [paper1, paper2],
        require_abstract=True
    )

    assert len(result) == 1
    assert result[0].paper_id == "paper-1"


def test_invalid_date_range():
    with pytest.raises(ValueError):
        PaperFilter.filter_papers(
            [],
            start_date=date(2026, 12, 31),
            end_date=date(2026, 1, 1)
        )
