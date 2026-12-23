import re
from datetime import datetime
from urllib.parse import urlparse

import feedparser
import requests

from src.models.paper import Paper


class ArxivClient:
    """Client responsible for retrieving research papers from arXiv."""

    BASE_URL = "https://export.arxiv.org/api/query"

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "AI-Research-Assistant/1.0"
        })

    def search_papers(
        self,
        category: str = "cs.CV",
        max_results: int = 10
    ) -> list[Paper]:
        """
        Search arXiv papers by category and return Paper objects.
        """

        if max_results < 1 or max_results > 100:
            raise ValueError("max_results must be between 1 and 100.")

        params = {
            "search_query": f"cat:{category}",
            "start": 0,
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }

        response = self.session.get(
            self.BASE_URL,
            params=params,
            timeout=30
        )

        response.raise_for_status()

        feed = feedparser.parse(response.content)

        papers = []

        for entry in feed.entries:
            paper = self._parse_entry(entry)
            papers.append(paper)

        return papers

    def _parse_entry(self, entry) -> Paper:
        """Convert one arXiv XML entry into our unified Paper model."""

        paper_url = entry.id.replace("http://", "https://")

        path = urlparse(paper_url).path
        arxiv_id = path.split("/abs/")[-1]

        # Remove version suffix, e.g. v1 or v2
        paper_id = re.sub(r"v\d+$", "", arxiv_id)

        authors = [
            author.name
            for author in entry.get("authors", [])
        ]

        published = entry.get("published_parsed")

        publication_date = None

        if published:
            publication_date = datetime(
                *published[:6]
            ).date()

        pdf_url = None

        for link in entry.get("links", []):
            if link.get("title") == "pdf":
                pdf_url = link.href
                break

        if not pdf_url:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"

        keywords = [
            tag.term
            for tag in entry.get("tags", [])
        ]

        return Paper(
            paper_id=f"arxiv:{paper_id}",
            title=" ".join(entry.title.split()),
            authors=authors,
            abstract=entry.get("summary", "").strip(),
            publication_date=publication_date,
            source="arxiv",
            doi=entry.get("arxiv_doi"),
            paper_url=paper_url,
            pdf_url=pdf_url,
            keywords=keywords,
            status="new"
        )
