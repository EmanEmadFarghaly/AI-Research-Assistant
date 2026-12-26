import json
from pathlib import Path

import pytest
import requests

from src.analysis.llm_client import LLMError
from src.analysis.schemas import AnalysisRecord, PaperAnalysis
from src.insights.agent import (
    NOTES_BUDGET,
    ResearchInsightsAgent,
    build_notes,
    load_records,
    numbers,
    shared_datasets,
)
from src.insights.llm_client import InsightsLLM
from src.insights.node import make_insights_node
from src.insights.report import render_markdown
from src.insights.schemas import (
    CommonLimitations,
    Comparison,
    Finding,
    ResearchGap,
    ResearchGaps,
)


def finding(text="Both use attention.", papers=("P1", "P2")):
    return Finding(text=text, papers=list(papers))


def gap(text="No robustness test.", papers=("P1",)):
    return ResearchGap(
        gap=text, evidence="Not evaluated.", suggested_direction="Test 100 scenes.",
        basis="inferred", papers=list(papers),
    )


class FakeLLM:
    model = "fake"

    def __init__(self, **replies):
        self.asked = []
        self.replies = {
            Comparison: Comparison(
                overview="Related.", similarities=[finding()], differences=[]
            ),
            CommonLimitations: CommonLimitations(limitations=[finding("Both slow.")]),
            ResearchGaps: ResearchGaps(gaps=[gap()]),
        } | {type(reply): reply for reply in replies.values()}

    def generate_as(self, schema, system, prompt):
        self.asked.append(schema)
        return self.replies[schema].model_copy(deep=True)


def make_record(number=1, level="full_text", **analysis):
    data = dict(summary="S", methodology="Attention", datasets=["COCO"],
                results=["mAP 51.2"], limitations=["slow"], future_work=[])
    return AnalysisRecord(
        paper_id=f"arxiv:{number}", title=f"Paper {number}", analysis_level=level,
        model="fake", analysis=PaperAnalysis(**(data | analysis)),
    )


def test_full_report_is_generated_and_saved(tmp_path):
    agent = ResearchInsightsAgent(FakeLLM(), tmp_path)
    report = agent.generate([make_record(1), make_record(2)])
    json_path, markdown_path = agent.save(report)

    assert list(report.papers) == ["P1", "P2"] and report.warnings == []
    assert json.loads(json_path.read_text("utf-8"))["shared_datasets"] == {
        "COCO": ["P1", "P2"]
    }
    text = markdown_path.read_text("utf-8")
    for expected in ("Both use attention. [P1, P2]", "Both slow.", "Gap 1", "mAP 51.2"):
        assert expected in text


def test_needs_two_different_papers():
    with pytest.raises(ValueError, match="at least 2"):
        ResearchInsightsAgent(FakeLLM()).generate([make_record(1), make_record(1)])


def test_unsupported_items_are_removed():
    comparison = Comparison(
        overview="", differences=[],
        similarities=[
            finding("Both reach 51.2 mAP."),
            finding("Both reach 99.9 mAP."),
            finding("Only one source.", ["P1"]),
            finding("Unknown source.", ["P1", "P7"]),
        ],
    )
    gaps = ResearchGaps(gaps=[gap(), gap("Unsourced.", [])])
    report = ResearchInsightsAgent(FakeLLM(c=comparison, g=gaps)).generate(
        [make_record(1), make_record(2)]
    )
    assert [f.text for f in report.results.similarities] == ["Both reach 51.2 mAP."]
    assert len(report.research_gaps) == 1
    assert any("3 unsupported" in w for w in report.warnings)
    assert any("research gaps" in w for w in report.warnings)


def test_common_limitations_skipped_when_only_one_paper_has_any():
    llm = FakeLLM()
    report = ResearchInsightsAgent(llm).generate(
        [make_record(1), make_record(2, limitations=[])]
    )
    assert report.common_limitations == [] and CommonLimitations not in llm.asked


def test_abstract_only_papers_are_flagged():
    report = ResearchInsightsAgent(FakeLLM()).generate(
        [make_record(1), make_record(2, level="abstract_only")]
    )
    assert report.warnings == ["P2 was analyzed from its abstract only."]


def test_numbers_ignore_labels_and_model_names():
    assert numbers("P1 and GPT-4 reach 51.2% on 1,000 images") == {"51.2", "1000"}


def test_shared_datasets_ignore_case_and_punctuation():
    papers = {
        "P1": make_record(1, datasets=["MS-COCO", "KITTI"]),
        "P2": make_record(2, datasets=["ms coco"]),
    }
    assert shared_datasets(papers) == {"MS-COCO": ["P1", "P2"]}


def test_notes_stay_inside_the_budget():
    papers = {f"P{i}": make_record(i, summary="x" * 20000) for i in range(1, 11)}
    assert len(build_notes(papers, ["summary"])) < NOTES_BUDGET * 1.2


def test_notes_reallocate_unused_budget_and_flag_truncation():
    long_summary = ("Sentence one. " * 200).strip()
    papers = {
        "P1": make_record(1, summary="Short summary."),
        "P2": make_record(2, summary=long_summary),
    }
    notes_json = build_notes(papers, ["summary"], budget=500)
    parsed = json.loads(notes_json)
    assert parsed["P1"]["summary"] == "Short summary."
    assert parsed["P2"]["summary"].endswith("...")
    assert len(parsed["P2"]["summary"]) > 250

    agent = ResearchInsightsAgent(FakeLLM(), notes_budget=200)
    report = agent.generate([papers["P1"], papers["P2"]])
    assert any("truncated" in w for w in report.warnings)


def test_markdown_table_survives_pipes_and_newlines():
    records = [make_record(1, methodology="a | b\nc"), make_record(2)]
    text = render_markdown(ResearchInsightsAgent(FakeLLM()).generate(records))
    assert "| P1 | a \\| b c |" in text


def test_load_records_reads_agent_2_files(tmp_path):
    (tmp_path / "a.json").write_text(make_record(1).model_dump_json(), "utf-8")
    assert load_records(tmp_path)[0].paper_id == "arxiv:1"
    assert load_records(tmp_path / "missing") == []


class FakeSession:
    def __init__(self, *replies):
        self.replies = list(replies)

    def post(self, *args, **kwargs):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps({"message": {"content": reply}}).encode()
        return response


def test_llm_client_retries_bad_replies_then_gives_up():
    llm = InsightsLLM(model="m", max_retries=1)
    llm.session = FakeSession("not json", '{"limitations": []}')
    assert llm.generate_as(CommonLimitations, "s", "p").limitations == []

    llm.session = FakeSession("bad", "{}")
    with pytest.raises(LLMError, match="failed"):
        llm.generate_as(CommonLimitations, "s", "p")

    llm.session = FakeSession(requests.ConnectionError())
    with pytest.raises(LLMError, match="Cannot reach"):
        llm.generate_as(CommonLimitations, "s", "p")


def test_node_returns_report_or_error(tmp_path):
    node = make_insights_node(ResearchInsightsAgent(FakeLLM(), tmp_path))
    good = node({"analyses": [make_record(i).model_dump() for i in (1, 2)]})
    assert good["insights"]["model"] == "fake" and Path(good["report_path"]).exists()
    assert "at least 2" in node({"analyses": []})["errors"][0]


def test_dashboard_shows_saved_report(tmp_path, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    script = str(Path(__file__).parent.parent / "dashboard.py")
    monkeypatch.chdir(tmp_path)

    empty = testing.AppTest.from_file(script, default_timeout=30).run()
    assert not empty.exception and "No reports yet" in empty.info[0].value

    agent = ResearchInsightsAgent(FakeLLM())
    agent.save(agent.generate([make_record(1), make_record(2)]))
    app = testing.AppTest.from_file(script, default_timeout=30).run()
    assert not app.exception
    assert [m.value for m in app.metric] == ["2", "1", "1", "1"]


def test_dashboard_button_generates_report(tmp_path, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    script = str(Path(__file__).parent.parent / "dashboard.py")
    monkeypatch.chdir(tmp_path)
    fake = FakeLLM()
    monkeypatch.setattr(
        InsightsLLM, "generate_as", lambda self, *args: fake.generate_as(*args)
    )
    Path("data/analysis").mkdir(parents=True)
    for i in (1, 2):
        Path(f"data/analysis/{i}.json").write_text(make_record(i).model_dump_json())

    app = testing.AppTest.from_file(script, default_timeout=30).run()
    generate = next(b for b in app.button if b.label == "Generate report")
    generate.click().run()
    assert not app.exception and app.metric[0].value == "2"
