from datetime import date

from src.models.paper import Paper


def test_paper_creation():

    paper = Paper(
        paper_id="test-001",
        title="Deep Learning for Computer Vision",
        authors=["Author A", "Author B"],
        abstract="A research paper about computer vision.",
        publication_date=date(2026, 12, 10),
        source="arxiv",
        paper_url="https://arxiv.org/abs/2601.12345",
        pdf_url="https://arxiv.org/pdf/2601.12345",
        keywords=["Computer Vision", "Deep Learning"]
    )

    assert paper.title == "Deep Learning for Computer Vision"
    assert paper.source == "arxiv"
    assert paper.status == "new"
    assert len(paper.authors) == 2
