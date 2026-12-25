"""LangGraph node that plugs Agent 3 into the orchestrator."""

from src.analysis.llm_client import LLMError
from src.analysis.schemas import AnalysisRecord
from src.insights.agent import ResearchInsightsAgent


def make_insights_node(agent: ResearchInsightsAgent | None = None):
    """Return a node: reads "analyses", writes "insights", "report_path", "errors"."""

    agent = agent or ResearchInsightsAgent()

    def insights_node(state: dict) -> dict:
        try:
            records = [
                AnalysisRecord.model_validate(item)
                for item in state.get("analyses", [])
            ]
            report = agent.generate(records)
            _, markdown_path = agent.save(report)
        except (LLMError, ValueError, OSError) as error:
            return {"errors": [f"insights: {error}"]}

        return {"insights": report.model_dump(), "report_path": str(markdown_path)}

    return insights_node
