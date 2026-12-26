from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl


class Paper(BaseModel):
    """Unified data structure for research papers."""

    paper_id: str
    title: str

    authors: list[str] = Field(default_factory=list)
    abstract: str | None = None

    publication_date: date | None = None

    source: Literal["arxiv", "semantic_scholar", "openalex"]

    doi: str | None = None

    paper_url: HttpUrl
    pdf_url: HttpUrl | None = None
    pdf_path: str | None = None

    keywords: list[str] = Field(default_factory=list)

    status: Literal[
        "new",
        "downloaded",
        "processed",
        "failed"
    ] = "new"
