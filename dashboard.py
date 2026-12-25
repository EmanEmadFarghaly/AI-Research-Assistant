"""Research dashboard: streamlit run dashboard.py"""

from pathlib import Path

import pandas as pd
import streamlit as st

from src.analysis.llm_client import LLMError
from src.insights.agent import ResearchInsightsAgent, load_records
from src.insights.report import render_markdown
from src.insights.schemas import Comparison, Finding, InsightsReport

REPORTS_DIR = Path("data/reports")


def show_findings(items: list[Finding], empty: str) -> None:
    for item in items:
        st.markdown(f"- {item.text} `{', '.join(item.papers)}`")
    if not items:
        st.caption(empty)


def show_comparison(part: Comparison) -> None:
    st.write(part.overview)
    left, right = st.columns(2)
    with left:
        st.subheader("Similarities")
        show_findings(part.similarities, "No supported similarities found.")
    with right:
        st.subheader("Differences")
        show_findings(part.differences, "No supported differences found.")


def show_table(report: InsightsReport, fields: list[str]) -> None:
    rows = []
    for label, record in report.papers.items():
        row = {"Paper": label}
        for field in fields:
            value = getattr(record.analysis, field)
            text = value if isinstance(value, str) else "; ".join(value)
            row[field.capitalize()] = text or "Not stated"
        rows.append(row)
    st.table(pd.DataFrame(rows).set_index("Paper"))


st.set_page_config(page_title="AI Research Assistant", layout="wide")
st.title("AI Research Assistant")

with st.sidebar:
    st.header("New report")
    records = load_records()
    titles = {record.paper_id: record.title for record in records}
    chosen = st.multiselect(
        "Analyzed papers",
        list(titles),
        default=list(titles)[:5],
        format_func=titles.get,
        help="Papers analyzed by Agent 2 (data/analysis).",
    )
    if st.button("Generate report", type="primary", disabled=len(chosen) < 2):
        agent = ResearchInsightsAgent()
        with st.spinner(f"Comparing {len(chosen)} papers with {agent.llm.model}..."):
            try:
                agent.save(agent.generate([r for r in records if r.paper_id in chosen]))
                # Show the new report instead of the one selected before.
                st.session_state.pop("report", None)
            except (LLMError, ValueError, OSError) as error:
                st.error(str(error))
    if len(chosen) < 2:
        st.caption("Select at least 2 papers.")

    st.header("Saved reports")
    files = sorted(REPORTS_DIR.glob("report_*.json"), reverse=True)
    selected = st.selectbox(
        "Report", files, format_func=lambda f: f.stem, key="report"
    )

if selected is None:
    st.info(
        "No reports yet. Run `python -m src.orchestrator`, or analyze at least "
        "2 papers and press **Generate report**."
    )
    st.stop()

report = InsightsReport.model_validate_json(selected.read_text("utf-8"))

metrics = st.columns(4)
metrics[0].metric("Papers", len(report.papers))
metrics[1].metric("Shared datasets", len(report.shared_datasets))
metrics[2].metric("Common limitations", len(report.common_limitations))
metrics[3].metric("Research gaps", len(report.research_gaps))

for warning in report.warnings:
    st.warning(warning)

papers, methods, results, limitations, gaps, full = st.tabs(
    ["Papers", "Methodologies", "Results", "Limitations", "Research gaps", "Report"]
)

with papers:
    for label, record in report.papers.items():
        with st.expander(f"{label}: {record.title}", expanded=True):
            st.caption(f"{record.paper_id}, {record.analysis_level.replace('_', ' ')}")
            st.write(record.analysis.summary or "No summary.")

with methods:
    show_comparison(report.methodology)
    show_table(report, ["methodology"])

with results:
    show_comparison(report.results)
    for name, labels in report.shared_datasets.items():
        st.markdown(f"Shared dataset: **{name}** `{', '.join(labels)}`")
    show_table(report, ["datasets", "results"])

with limitations:
    st.subheader("Common limitations")
    show_findings(
        report.common_limitations, "No limitation is shared by two or more papers."
    )
    st.subheader("Stated by each paper")
    show_table(report, ["limitations"])

with gaps:
    for gap in report.research_gaps:
        with st.container(border=True):
            st.markdown(f"**{gap.gap}** `{', '.join(gap.papers)}`")
            st.markdown(f"Evidence ({gap.basis}): {gap.evidence}")
            st.markdown(f"Suggested direction: {gap.suggested_direction}")
    if not report.research_gaps:
        st.caption("No supported research gaps found.")

with full:
    markdown = render_markdown(report)
    st.download_button("Download report", markdown, f"{selected.stem}.md")
    st.markdown(markdown)
