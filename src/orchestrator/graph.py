"""LangGraph workflow: Discovery -> Analysis -> Insights."""

import operator
import time
from datetime import datetime, timezone
from typing import Annotated, Callable, TypedDict

import requests
from langgraph.graph import END, START, StateGraph

from src.analysis.node import make_analysis_node
from src.discovery.discovery_pipeline import DiscoveryPipeline
from src.insights.node import make_insights_node
from src.integrations.google_sheets_client import GoogleSheetsClient


class ResearchState(TypedDict, total=False):
    papers: list
    analyses: list[dict]
    insights: dict
    report_path: str
    # Each agent's errors are added to the list instead of replacing it.
    errors: Annotated[list[str], operator.add]


def make_discovery_node(
    pipeline: DiscoveryPipeline | None = None,
    sheets_client: GoogleSheetsClient | None = None,
    **options,
):
    """Wrap Agent 1. Options are passed to DiscoveryPipeline.run().

    Papers are saved to Google Sheets only when a sheets_client is given.
    """

    pipeline = pipeline or DiscoveryPipeline()

    def discovery_node(state: dict) -> dict:
        try:
            papers = pipeline.run(**options)
        except (requests.RequestException, ValueError) as error:
            return {"papers": [], "errors": [f"discovery: {error}"]}

        errors = []
        if sheets_client and papers:
            try:
                synced = sheets_client.sync_papers(papers)
                print(
                    f"\nGoogle Sheets: {synced['added']} added, "
                    f"{synced['skipped']} already saved"
                )
            # A Sheets problem must never stop the analysis.
            except Exception as error:
                errors.append(f"google sheets: {error}")
        return {"papers": papers, "errors": errors}

    return discovery_node


def build_graph(
    discovery: Callable | None = None,
    analysis: Callable | None = None,
    insights: Callable | None = None,
):
    """Compile the workflow. Pass custom nodes to configure or test it."""

    graph = StateGraph(ResearchState)
    graph.add_node("discovery", discovery or make_discovery_node())
    graph.add_node("analysis", analysis or make_analysis_node())
    # A node cannot share its name with the "insights" state key.
    graph.add_node("research_insights", insights or make_insights_node())

    graph.add_edge(START, "discovery")
    graph.add_conditional_edges(
        "discovery", lambda s: "analysis" if s.get("papers") else END, ["analysis", END]
    )
    graph.add_edge("analysis", "research_insights")
    graph.add_edge("research_insights", END)
    return graph.compile()


def run_scheduled_workflow(
    graph,
    interval_seconds: int = 3600,
    max_runs: int | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[dict]:
    """Invoke the compiled LangGraph workflow repeatedly on an interval."""

    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive.")

    if max_runs is not None and max_runs < 1:
        raise ValueError("max_runs must be at least 1.")

    results: list[dict] = []
    run_number = 0

    while max_runs is None or run_number < max_runs:
        run_number += 1
        timestamp = datetime.now(timezone.utc).isoformat()
        print("\n" + "=" * 70)
        print(f"WORKFLOW RUN {run_number} - {timestamp}")
        print("=" * 70)

        try:
            state = graph.invoke({})
            results.append(state)
            print(
                f"Papers found: {len(state.get('papers', []))}, "
                f"analyzed: {len(state.get('analyses', []))}, "
                f"report: {state.get('report_path') or 'none'}"
            )
            for error in state.get("errors", []):
                print(f"Error: {error}")
        except KeyboardInterrupt:
            print("\nScheduled workflow stopped by user.")
            break
        except Exception as error:
            print(f"Workflow run {run_number} failed: {error}")
            results.append({"timestamp": timestamp, "errors": [str(error)]})

        if max_runs is not None and run_number >= max_runs:
            break

        print(f"\nSleeping for {interval_seconds} seconds...")
        try:
            sleep_fn(interval_seconds)
        except KeyboardInterrupt:
            print("\nScheduled workflow stopped by user.")
            break

    return results
