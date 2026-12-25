import pytest

from src.analysis import analyzer as analyzer_module
from src.analysis.analyzer import PaperAnalyzer
from src.analysis.chunker import split_text
from src.analysis.llm_client import LLMError, OllamaClient
from src.analysis.node import make_analysis_node
from src.analysis.pdf_extractor import clean_text, remove_references
from src.analysis.schemas import PaperAnalysis
from src.models.paper import Paper


class FakeLLM:
    model = "fake"

    def __init__(self):
        self.calls = 0

    def generate(self, system, prompt):
        self.calls += 1
        return PaperAnalysis(summary="ok")


def make_paper(**kwargs):
    data = dict(paper_id="arxiv:1", title="T", source="arxiv",
                paper_url="https://arxiv.org/abs/1", abstract="An abstract.")
    return Paper(**(data | kwargs))


def test_chunks_cover_text_within_size():
    text = " ".join(f"word{i}" for i in range(2000))
    chunks = split_text(text, chunk_size=1000, overlap=100)
    assert all(len(c) <= 1000 for c in chunks)
    assert all(word in " ".join(chunks) for word in text.split())


def test_cleaning_and_reference_removal():
    assert clean_text("segmen-\ntation") == "segmentation"
    text = "body " * 100 + "\nReferences\n[1] X\nAppendix A\nextra"
    result = remove_references(text)
    assert "[1] X" not in result and "extra" in result


def test_parse_rejects_bad_replies():
    full = PaperAnalysis(summary="s").model_dump_json()
    assert OllamaClient.parse(f"x {full} y").summary == "s"
    for bad in ("no json", "{}", '{"datasets": 5}', '{"summary": "s"}'):
        with pytest.raises(ValueError):
            OllamaClient.parse(bad)


def test_long_paper_is_mapped_then_merged(tmp_path):
    llm = FakeLLM()
    PaperAnalyzer(llm, tmp_path, chunk_size=2000).analyze_text("T", "word " * 1200)
    assert llm.calls > 2


def test_abstract_fallback_cache_and_upgrade(tmp_path, monkeypatch):
    llm = FakeLLM()
    analyzer = PaperAnalyzer(llm, tmp_path)
    paper = make_paper()
    assert analyzer.analyze_paper(paper).analysis_level == "abstract_only"
    analyzer.analyze_paper(paper)
    assert llm.calls == 1 and paper.status == "processed"

    pdf = tmp_path / "p.pdf"
    pdf.write_bytes(b"%PDF-")
    monkeypatch.setattr(analyzer_module, "extract_text", lambda _: "full text")
    paper.pdf_path = str(pdf)
    assert analyzer.analyze_paper(paper).analysis_level == "full_text"


def test_node_collects_errors(tmp_path):
    class Broken(FakeLLM):
        def generate(self, system, prompt):
            raise LLMError("offline")

    node = make_analysis_node(PaperAnalyzer(Broken(), tmp_path))
    result = node({"papers": [make_paper()]})
    assert result["analyses"] == [] and "offline" in result["errors"][0]


def test_node_runs_inside_langgraph(tmp_path):
    graph_module = pytest.importorskip("langgraph.graph")
    from typing import TypedDict

    class State(TypedDict):
        papers: list
        analyses: list
        errors: list

    graph = graph_module.StateGraph(State)
    graph.add_node("analysis", make_analysis_node(PaperAnalyzer(FakeLLM(), tmp_path)))
    graph.add_edge(graph_module.START, "analysis")
    graph.add_edge("analysis", graph_module.END)
    result = graph.compile().invoke({"papers": [make_paper()]})
    assert result["analyses"][0]["analysis"]["summary"] == "ok"


def test_merge_keeps_fields_the_model_dropped(tmp_path):
    notes = [PaperAnalysis(datasets=["A"]), PaperAnalysis(datasets=["A", "B"])]
    merged = PaperAnalyzer(FakeLLM(), tmp_path)._merge("T", notes)
    assert merged.datasets == ["A", "B"]
