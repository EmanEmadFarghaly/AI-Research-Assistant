"""Structured output of the Research Insights Agent."""

from typing import Literal

from pydantic import BaseModel, Field

from src.analysis.schemas import AnalysisRecord


class Finding(BaseModel):
    """One claim, always tied to the papers (P1, P2, ...) that support it."""

    text: str
    papers: list[str]


class Comparison(BaseModel):
    """LLM output when comparing methodologies or results."""

    overview: str
    similarities: list[Finding]
    differences: list[Finding]


class CommonLimitations(BaseModel):
    limitations: list[Finding]


class ResearchGap(BaseModel):
    gap: str
    evidence: str
    suggested_direction: str
    # "stated": the authors say it. "inferred": deduced by comparing papers.
    basis: Literal["stated", "inferred"]
    papers: list[str]


class ResearchGaps(BaseModel):
    gaps: list[ResearchGap]


class InsightsReport(BaseModel):
    """Everything Agent 3 produces, as saved to disk and shown on the dashboard."""

    created_at: str
    model: str
    # Paper label (P1, P2, ...) -> analysis from Agent 2.
    papers: dict[str, AnalysisRecord]
    methodology: Comparison
    results: Comparison
    # Dataset name -> labels of the papers using it (two papers or more).
    shared_datasets: dict[str, list[str]] = Field(default_factory=dict)
    common_limitations: list[Finding] = Field(default_factory=list)
    research_gaps: list[ResearchGap] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
