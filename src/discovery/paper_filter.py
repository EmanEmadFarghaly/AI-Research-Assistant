import re
from datetime import date
from urllib.parse import urlparse

from src.models.paper import Paper


class PaperFilter:
    """Deduplicate and filter research papers."""

    @staticmethod
    def _normalize_doi(doi: str) -> str:
        """Normalize DOI to make comparison consistent."""

        normalized = doi.strip().lower()

        normalized = re.sub(
            r"^https?://(dx\.)?doi\.org/",
            "",
            normalized
        )

        normalized = normalized.removeprefix("doi:")

        return normalized.strip()

    @classmethod
    def _get_deduplication_key(cls, paper: Paper) -> str:
        """Generate a key that identifies the same paper across sources."""

        # DOI is the strongest identifier when available.
        if paper.doi:
            return f"doi:{cls._normalize_doi(paper.doi)}"

        # Try to extract arXiv ID from the paper URL.
        paper_url = str(paper.paper_url)
        path = urlparse(paper_url).path

        match = re.search(r"/abs/([^/]+)", path)

        if match:
            arxiv_id = re.sub(r"v\d+$", "", match.group(1))
            return f"arxiv:{arxiv_id.lower()}"

        # Fallback to the paper's own ID.
        return f"id:{paper.paper_id.strip().lower()}"

    @classmethod
    def deduplicate(cls, papers: list[Paper]) -> list[Paper]:
        """
        Remove duplicate papers while preserving their original order.
        The first occurrence is kept.
        """

        unique_papers = []
        seen_keys = set()

        for paper in papers:
            key = cls._get_deduplication_key(paper)

            if key not in seen_keys:
                seen_keys.add(key)
                unique_papers.append(paper)

        return unique_papers

    @staticmethod
    def filter_papers(
        papers: list[Paper],
        keywords: list[str] | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
        require_abstract: bool = False,
        match_all_keywords: bool = False
    ) -> list[Paper]:
        """
        Filter papers by keywords, publication date, and abstract availability.
        """

        if start_date and end_date and start_date > end_date:
            raise ValueError("start_date cannot be after end_date.")

        filtered_papers = []

        normalized_keywords = [
            keyword.strip().lower()
            for keyword in (keywords or [])
            if keyword.strip()
        ]

        for paper in papers:

            # Filter by publication date.
            if start_date:
                if (
                    paper.publication_date is None
                    or paper.publication_date < start_date
                ):
                    continue

            if end_date:
                if (
                    paper.publication_date is None
                    or paper.publication_date > end_date
                ):
                    continue

            # Require a non-empty abstract if requested.
            if require_abstract and not paper.abstract:
                continue

            # Search keywords in title, abstract, and paper keywords.
            if normalized_keywords:

                searchable_text = " ".join([
                    paper.title,
                    paper.abstract or "",
                    " ".join(paper.keywords)
                ]).lower()

                matches = [
                    keyword in searchable_text
                    for keyword in normalized_keywords
                ]

                if match_all_keywords and not all(matches):
                    continue

                if not match_all_keywords and not any(matches):
                    continue

            filtered_papers.append(paper)

        return filtered_papers
