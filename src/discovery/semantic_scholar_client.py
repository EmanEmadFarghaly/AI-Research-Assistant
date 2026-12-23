import os
import requests

from datetime import date
from dotenv import load_dotenv

from src.models.paper import Paper


load_dotenv()


class SemanticScholarClient:
    """Client for searching papers using Semantic Scholar API."""

    BASE_URL = "https://api.semanticscholar.org/graph/v1/paper/search"

    def __init__(self):
        self.session = requests.Session()

        api_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY")

        self.session.headers.update({
            "User-Agent": "AI-Research-Assistant/1.0"
        })

        if api_key:
            self.session.headers.update({
                "x-api-key": api_key
            })

    def search_papers(
        self,
        query: str = "computer vision",
        limit: int = 10
    ) -> list[Paper]:

        if limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100.")

        params = {
            "query": query,
            "limit": limit,
            "fields": (
                "paperId,title,authors,abstract,year,"
                "publicationDate,externalIds,openAccessPdf,"
                "url,fieldsOfStudy"
            )
        }

        response = self.session.get(
            self.BASE_URL,
            params=params,
            timeout=30
        )

        response.raise_for_status()

        data = response.json()

        papers = []

        for item in data.get("data", []):
            paper = self._parse_paper(item)

            if paper:
                papers.append(paper)

        return papers

    def _parse_paper(self, item: dict) -> Paper | None:

        paper_id = item.get("paperId")

        if not paper_id:
            return None

        external_ids = item.get("externalIds") or {}
        open_access_pdf = item.get("openAccessPdf") or {}

        doi = external_ids.get("DOI")

        arxiv_id = external_ids.get("ArXiv")

        authors = [
            author.get("name")
            for author in item.get("authors", [])
            if author.get("name")
        ]

        publication_date = item.get("publicationDate")

        if publication_date:
            try:
                publication_date = date.fromisoformat(
                    publication_date
                )
            except ValueError:
                publication_date = None
        else:
            publication_date = None

        if not publication_date and item.get("year"):
            publication_date = date(
                item["year"], 1, 1
            )

        paper_url = (
            f"https://arxiv.org/abs/{arxiv_id}"
            if arxiv_id
            else item.get("url") or (
                f"https://www.semanticscholar.org/paper/{paper_id}"
            )
        )

        pdf_url = open_access_pdf.get("url")

        return Paper(
            paper_id=f"semantic_scholar:{paper_id}",
            title=item.get("title") or "Untitled",
            authors=authors,
            abstract=item.get("abstract"),
            publication_date=publication_date,
            source="semantic_scholar",
            doi=doi,
            paper_url=paper_url,
            pdf_url=pdf_url,
            keywords=item.get("fieldsOfStudy") or [],
        )