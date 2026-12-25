"""Render the final research report as Markdown."""

from src.insights.schemas import Comparison, Finding, InsightsReport


def _cell(value: str | list[str]) -> str:
    """Make text safe for a one-line Markdown table cell."""

    text = value if isinstance(value, str) else "; ".join(value)
    return " ".join(text.split()).replace("|", "\\|") or "Not stated"


def _findings(items: list[Finding], empty: str) -> list[str]:
    if not items:
        return [f"_{empty}_"]
    return [f"- {item.text} [{', '.join(item.papers)}]" for item in items]


def _comparison(part: Comparison) -> list[str]:
    return [
        part.overview,
        "",
        "**Similarities**",
        "",
        *_findings(part.similarities, "No supported similarities found."),
        "",
        "**Differences**",
        "",
        *_findings(part.differences, "No supported differences found."),
        "",
    ]


def render_markdown(report: InsightsReport) -> str:
    papers = report.papers
    lines = [
        "# Research Insights Report",
        "",
        f"Generated {report.created_at} with `{report.model}` "
        f"from {len(papers)} papers.",
        "",
        "## 1. Papers",
        "",
    ]
    for label, record in papers.items():
        lines += [
            f"### {label}: {record.title}",
            "",
            f"`{record.paper_id}` ({record.analysis_level.replace('_', ' ')})",
            "",
            record.analysis.summary or "_No summary._",
            "",
        ]

    lines += ["## 2. Methodology comparison", "", *_comparison(report.methodology)]
    lines += ["| Paper | Methodology |", "|---|---|"]
    lines += [
        f"| {label} | {_cell(r.analysis.methodology)} |" for label, r in papers.items()
    ]

    lines += ["", "## 3. Results comparison", "", *_comparison(report.results)]
    lines += ["| Paper | Datasets | Results |", "|---|---|---|"]
    lines += [
        f"| {label} | {_cell(r.analysis.datasets)} | {_cell(r.analysis.results)} |"
        for label, r in papers.items()
    ]
    shared = [f"{n} ({', '.join(p)})" for n, p in report.shared_datasets.items()]
    lines += ["", f"Shared datasets: {'; '.join(shared) or 'none'}.", ""]

    lines += ["## 4. Common limitations", ""]
    lines += _findings(
        report.common_limitations, "No limitation is shared by two or more papers."
    )
    lines += ["", "**Limitations stated by each paper**", ""]
    lines += [
        f"- {label}: {_cell(r.analysis.limitations)}" for label, r in papers.items()
    ]

    lines += ["", "## 5. Potential research gaps", ""]
    if not report.research_gaps:
        lines += ["_No supported research gaps found._", ""]
    for number, gap in enumerate(report.research_gaps, start=1):
        lines += [
            f"### Gap {number}: {gap.gap}",
            "",
            f"- Evidence: {gap.evidence} [{', '.join(gap.papers)}]",
            f"- Basis: {gap.basis}",
            f"- Suggested direction: {gap.suggested_direction}",
            "",
        ]

    lines += ["## 6. Notes on reliability", ""]
    lines += [f"- {warning}" for warning in report.warnings]
    lines += [
        "- Written by a language model from automatic paper analyses. "
        "Check claims against the original papers before citing them.",
        "",
    ]
    return "\n".join(lines)
