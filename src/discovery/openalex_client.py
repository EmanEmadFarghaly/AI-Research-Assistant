"""Client for retrieving recent research papers from OpenAlex."""

import os
from datetime import date

import requests
from dotenv import load_dotenv

from src.models.paper import Paper

load_dotenv()


def reconstruct_abstract(inverted_index: dict | None) -> str | None:
    """Rebuild plain-text abstract from OpenAlex's abstract_inverted_index."""

    if not inverted_index or not isinstance(inverted_index, dict):
        return None

    word_positions: list[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int):
                word_positions.append((pos, word))

    if not word_positions:
        return None

    word_positions.sort(key=lambda item: item[0])
    text = " ".join(word for _, word in word_positions).strip()
    return text or None


class OpenAlexClient:
    """Client for searching recent papers via the OpenAlex REST API."""

    BASE_URL = "https://api.openalex.org/works"

    def __init__(self, mailto: str | None = None):
        self.session = requests.Session()
        self.mailto = (
            mailto if mailto is not None else os.getenv("OPENALEX_EMAIL")
        )
        self.session.headers.update({
            "User-Agent": "AI-Research-Assistant/1.0"
        })

    def search_papers(
        self,
        query: str = "computer vision",
        limit: int = 10,
        from_publication_date: str | None = None,
    ) -> list[Paper]:
        """Search OpenAlex works sorted by publication date (newest first)."""

        if not query or not query.strip():
            raise ValueError("query cannot be empty.")

        if limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100.")

        filters = ["has_abstract:true"]
        if from_publication_date:
            filters.append(f"from_publication_date:{from_publication_date}")

        params: dict[str, str | int] = {
            "search": query.strip(),
            "filter": ",".join(filters),
            "sort": "publication_date:desc",
            "per_page": limit,
        }
        if self.mailto:
            params["mailto"] = self.mailto

        response = self.session.get(
            self.BASE_URL,
            params=params,
            timeout=30,
        )
        response.raise_for_status()

        papers: list[Paper] = []
        for item in response.json().get("results", []):
            paper = self._parse_work(item)
            if paper:
                papers.append(paper)
        return papers

    def _parse_work(self, item: dict) -> Paper | None:
        """Convert one OpenAlex work dictionary into a Paper model."""

        raw_id = item.get("id")
        if not raw_id:
            return None
        work_id = str(raw_id).rstrip("/").split("/")[-1]
        if not work_id:
            return None

        authors = [
            authorship.get("author", {}).get("display_name")
            for authorship in item.get("authorships", [])
            if authorship.get("author", {}).get("display_name")
        ]

        raw_doi = item.get("doi")
        doi = None
        if isinstance(raw_doi, str) and raw_doi.strip():
            doi = raw_doi.strip()
            for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/"):
                if doi.lower().startswith(prefix):
                    doi = doi[len(prefix):]
                    break

        pub_date = None
        raw_date = item.get("publication_date")
        if raw_date:
            try:
                pub_date = date.fromisoformat(raw_date)
            except (TypeError, ValueError):
                pub_date = None
        elif item.get("publication_year"):
            try:
                pub_date = date(int(item["publication_year"]), 1, 1)
            except (TypeError, ValueError):
                pub_date = None

        paper_url = (
            raw_doi
            if isinstance(raw_doi, str) and raw_doi.startswith("http")
            else str(raw_id)
        )

        best_oa = item.get("best_oa_location") or {}
        open_access = item.get("open_access") or {}
        pdf_url = best_oa.get("pdf_url") or open_access.get("oa_url") or None
        if isinstance(pdf_url, str) and not pdf_url.strip():
            pdf_url = None

        keywords: list[str] = []
        for topic in item.get("topics") or item.get("concepts") or []:
            name = topic.get("display_name")
            if name and name not in keywords:
                keywords.append(name)

        raw_title = item.get("display_name") or item.get("title") or ""
        title = " ".join(str(raw_title).split()) or "Untitled"

        return Paper(
            paper_id=f"openalex:{work_id}",
            title=title,
            authors=authors,
            abstract=reconstruct_abstract(item.get("abstract_inverted_index")),
            publication_date=pub_date,
            source="openalex",
            doi=doi,
            paper_url=paper_url,
            pdf_url=pdf_url,
            keywords=keywords[:10],
            status="new",
        )
