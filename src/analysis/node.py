"""LangGraph node that plugs Agent 2 into the orchestrator."""

from src.analysis.analyzer import PaperAnalyzer
from src.analysis.llm_client import LLMError


def make_analysis_node(analyzer: PaperAnalyzer | None = None, limit: int = 3):
    """Return a node: reads state["papers"], writes "analyses" and "errors"."""

    analyzer = analyzer or PaperAnalyzer()

    def analysis_node(state: dict) -> dict:
        analyses, errors = [], []
        # Papers with a downloaded PDF go first.
        papers = sorted(state.get("papers", []), key=lambda p: p.pdf_path is None)

        for paper in papers[:limit]:
            try:
                record = analyzer.analyze_paper(paper)
                analyses.append(record.model_dump())
            except (LLMError, ValueError, OSError) as error:
                paper.status = "failed"
                errors.append(f"{paper.paper_id}: {error}")

        return {"analyses": analyses, "errors": errors}

    return analysis_node
