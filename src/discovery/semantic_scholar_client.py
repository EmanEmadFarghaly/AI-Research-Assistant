import os
import time
from datetime import date

import requests
from dotenv import load_dotenv

from src.models.paper import Paper


load_dotenv()


class SemanticScholarClient:
    """Client for searching papers using Semantic Scholar API."""

    BASE_URL = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"

    def __init__(
        self,
        api_key: str | None = None,
        max_retries: int = 2,
        retry_delay: float = 2.0,
    ):
        self.session = requests.Session()
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        resolved_api_key = (
            api_key
            if api_key is not None
            else os.getenv("SEMANTIC_SCHOLAR_API_KEY")
        )

        self.session.headers.update({
            "User-Agent": "AI-Research-Assistant/1.0"
        })

        if resolved_api_key:
            self.session.headers.update({
                "x-api-key": resolved_api_key
            })

    def search_papers(
        self,
        query: str = "computer vision",
        limit: int = 10,
        sort: str | None = "publicationDate:desc",
        publication_date_or_year: str | None = None,
    ) -> list[Paper]:
        """Search Semantic Scholar papers by query, newest first by default."""

        if not query or not query.strip():
            raise ValueError("query cannot be empty.")

        if limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100.")

        params: dict[str, str] = {
            "query": query.strip(),
            "fields": (
                "paperId,title,authors,abstract,year,"
                "publicationDate,externalIds,openAccessPdf,"
                "url,fieldsOfStudy"
            )
        }
        if sort:
            params["sort"] = sort
        if publication_date_or_year:
            params["publicationDateOrYear"] = publication_date_or_year

        response = None

        for attempt in range(self.max_retries + 1):
            response = self.session.get(
                self.BASE_URL,
                params=params,
                timeout=30
            )

            if response.status_code == 429 and attempt < self.max_retries:
                retry_after = response.headers.get("Retry-After")
                try:
                    wait_seconds = float(retry_after)
                except (TypeError, ValueError):
                    wait_seconds = self.retry_delay * (attempt + 1)

                time.sleep(max(wait_seconds, 0))
                continue

            break

        response.raise_for_status()

        data = response.json()

        papers = []

        for item in data.get("data", []):
            paper = self._parse_paper(item)

            if paper:
                papers.append(paper)
                if len(papers) >= limit:
                    break

        return papers

    def _parse_paper(self, item: dict) -> Paper | None:
        """Convert one Semantic Scholar API item into our unified Paper model."""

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
            except (TypeError, ValueError):
                publication_date = None
        else:
            publication_date = None

        if not publication_date and item.get("year"):
            try:
                publication_date = date(
                    int(item["year"]), 1, 1
                )
            except (TypeError, ValueError):
                publication_date = None

        paper_url = (
            f"https://arxiv.org/abs/{arxiv_id}"
            if arxiv_id
            else item.get("url") or (
                f"https://www.semanticscholar.org/paper/{paper_id}"
            )
        )

        pdf_url = open_access_pdf.get("url") or None

        raw_title = item.get("title") or ""
        title = " ".join(raw_title.split()) or "Untitled"

        raw_abstract = item.get("abstract")
        abstract = (
            raw_abstract.strip()
            if isinstance(raw_abstract, str)
            else None
        ) or None

        return Paper(
            paper_id=f"semantic_scholar:{paper_id}",
            title=title,
            authors=authors,
            abstract=abstract,
            publication_date=publication_date,
            source="semantic_scholar",
            doi=doi,
            paper_url=paper_url,
            pdf_url=pdf_url,
            keywords=item.get("fieldsOfStudy") or [],
        )