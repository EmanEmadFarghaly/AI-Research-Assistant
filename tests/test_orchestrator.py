import requests

from src.analysis.analyzer import PaperAnalyzer
from src.analysis.node import make_analysis_node
from src.insights.agent import ResearchInsightsAgent
from src.insights.node import make_insights_node
from src.orchestrator.graph import (
    build_graph,
    make_discovery_node,
    run_scheduled_workflow,
)
from test_analysis import FakeLLM as FakeAnalysisLLM
from test_analysis import make_paper
from test_insights import FakeLLM as FakeInsightsLLM


class FakePipeline:
    def __init__(self, papers):
        self.papers = papers

    def run(self, **options):
        if isinstance(self.papers, Exception):
            raise self.papers
        return self.papers


def run(tmp_path, papers):
    return build_graph(
        make_discovery_node(FakePipeline(papers)),
        make_analysis_node(PaperAnalyzer(FakeAnalysisLLM(), tmp_path / "analysis")),
        make_insights_node(ResearchInsightsAgent(FakeInsightsLLM(), tmp_path)),
    ).invoke({})


def test_three_agents_produce_a_report(tmp_path):
    state = run(tmp_path, [make_paper(paper_id=f"arxiv:{i}") for i in range(3)])
    assert len(state["insights"]["papers"]) == 3
    assert state["report_path"].endswith(".md") and not state.get("errors")


def test_errors_from_every_agent_are_kept(tmp_path):
    papers = [make_paper(), make_paper(paper_id="arxiv:2", abstract=None)]
    errors = run(tmp_path, papers)["errors"]
    assert len(errors) == 2
    assert "arxiv:2" in errors[0] and "at least 2" in errors[1]


def test_workflow_stops_when_discovery_finds_nothing(tmp_path):
    assert "analyses" not in run(tmp_path, [])
    offline = run(tmp_path, requests.ConnectionError("offline"))
    assert "discovery: offline" in offline["errors"][0]


class FakeSheets:
    def __init__(self, error=None):
        self.error, self.saved = error, []

    def sync_papers(self, papers):
        if self.error:
            raise self.error
        self.saved += papers
        return {"added": len(papers), "skipped": 0}


def test_discovery_saves_papers_to_sheets():
    sheets = FakeSheets()
    result = make_discovery_node(FakePipeline([make_paper()]), sheets)({})
    assert len(sheets.saved) == 1 and result["errors"] == []


def test_sheets_failure_keeps_the_papers():
    sheets = FakeSheets(PermissionError("no access"))
    result = make_discovery_node(FakePipeline([make_paper()]), sheets)({})
    assert len(result["papers"]) == 1
    assert result["errors"] == ["google sheets: no access"]


def test_analysis_node_updates_sheets_and_survives_error(tmp_path):
    class AnalysisSheets:
        def __init__(self, error=None):
            self.error = error
            self.updated = []

        def update_analyses(self, records, papers=None):
            if self.error:
                raise self.error
            self.updated.extend(records)
            return {"updated": len(records), "skipped": 0}

    ok_sheets = AnalysisSheets()
    node = make_analysis_node(
        PaperAnalyzer(FakeAnalysisLLM(), tmp_path / "ok"),
        sheets_client=ok_sheets,
    )
    ok_result = node({"papers": [make_paper()]})
    assert len(ok_sheets.updated) == 1 and ok_result["errors"] == []

    bad_sheets = AnalysisSheets(RuntimeError("quota"))
    bad_node = make_analysis_node(
        PaperAnalyzer(FakeAnalysisLLM(), tmp_path / "bad"),
        sheets_client=bad_sheets,
    )
    bad_result = bad_node({"papers": [make_paper()]})
    assert len(bad_result["analyses"]) == 1
    assert bad_result["errors"] == ["google sheets (analysis): quota"]


def test_run_scheduled_workflow_runs_and_handles_errors():
    class FakeGraph:
        def __init__(self):
            self.calls = 0

        def invoke(self, state):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("transient")
            return {"papers": [1], "analyses": [1], "report_path": "r.md"}

    sleeps = []
    results = run_scheduled_workflow(
        FakeGraph(),
        interval_seconds=30,
        max_runs=2,
        sleep_fn=sleeps.append,
    )
    assert len(results) == 2
    assert sleeps == [30]
    assert "transient" in results[0]["errors"][0]
    assert results[1]["report_path"] == "r.md"
