"""Structured output of the Paper Analysis Agent (the contract with Agent 3)."""

from typing import Literal

from pydantic import BaseModel, Field


class PaperAnalysis(BaseModel):
    """Fields the LLM must extract. Empty means "not stated in the text"."""

    summary: str = ""
    methodology: str = ""
    datasets: list[str] = Field(default_factory=list)
    results: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    future_work: list[str] = Field(default_factory=list)


class AnalysisRecord(BaseModel):
    """One analyzed paper, as saved to disk and passed to Agent 3."""

    paper_id: str
    title: str
    analysis_level: Literal["full_text", "abstract_only"]
    model: str
    analysis: PaperAnalysis
