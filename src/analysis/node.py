"""LangGraph node that plugs Agent 2 into the orchestrator."""

from src.analysis.analyzer import PaperAnalyzer
from src.analysis.llm_client import LLMError


def make_analysis_node(
    analyzer: PaperAnalyzer | None = None,
    limit: int = 3,
    sheets_client=None,
):
    """Return a node: reads state["papers"], writes "analyses" and "errors".

    When sheets_client is provided, paper statuses and extracted analysis
    fields are synced back to the Google Sheet after analysis completes.
    """

    analyzer = analyzer or PaperAnalyzer()

    def analysis_node(state: dict) -> dict:
        records, analyses, errors = [], [], []
        # Papers with a downloaded PDF go first.
        papers = sorted(state.get("papers", []), key=lambda p: p.pdf_path is None)
        selected = papers[:limit]

        for paper in selected:
            try:
                record = analyzer.analyze_paper(paper)
                records.append(record)
                analyses.append(record.model_dump())
            except (LLMError, ValueError, OSError) as error:
                paper.status = "failed"
                errors.append(f"{paper.paper_id}: {error}")

        if sheets_client and selected:
            try:
                synced = sheets_client.update_analyses(records, papers=selected)
                print(
                    f"\nGoogle Sheets analysis sync: {synced['updated']} updated, "
                    f"{synced['skipped']} not found"
                )
            # A Sheets problem must never stop report generation.
            except Exception as error:
                errors.append(f"google sheets (analysis): {error}")

        return {"analyses": analyses, "errors": errors}

    return analysis_node
