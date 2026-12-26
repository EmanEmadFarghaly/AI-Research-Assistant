"""Run Agent 2 on its own: python -m src.analysis [--pdf FILE]"""

import argparse
from pathlib import Path

from pypdf import PdfReader

from src.analysis.analyzer import PaperAnalyzer
from src.analysis.llm_client import LLMError
from src.models.paper import Paper


KNOWN_PREFIXES = ("semantic_scholar", "openalex", "arxiv")


def infer_paper_id(stem: str) -> str:
    """Restore the canonical '<source>:<id>' format from a downloaded PDF name."""

    for prefix in KNOWN_PREFIXES:
        marker = f"{prefix}_"
        if stem.startswith(marker):
            return f"{prefix}:{stem[len(marker):]}"
    return stem


def pdf_title(file: Path) -> str:
    """Use the title stored in the PDF, falling back to the file name."""

    try:
        metadata = PdfReader(str(file)).metadata
        return (metadata.title or "").strip() or file.stem if metadata else file.stem
    except Exception:
        return file.stem


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze research paper PDFs.")
    parser.add_argument("--pdf", help="Analyze one PDF file.")
    parser.add_argument("--pdf-dir", default="data/papers")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--force", action="store_true", help="Ignore saved results.")
    args = parser.parse_args()

    files = [Path(args.pdf)] if args.pdf else sorted(Path(args.pdf_dir).glob("*.pdf"))
    if not files:
        raise SystemExit("No PDFs found. Run `python -m src.main` first.")

    analyzer = PaperAnalyzer()

    for file in files[:args.limit]:
        print(f"Analyzing {file.name} with {analyzer.llm.model} ...")
        paper_id = infer_paper_id(file.stem)
        source = (
            paper_id.split(":", 1)[0]
            if ":" in paper_id and paper_id.split(":", 1)[0] in KNOWN_PREFIXES
            else "arxiv"
        )
        paper = Paper(
            paper_id=paper_id,
            title=pdf_title(file),
            source=source,
            paper_url="https://arxiv.org",
            pdf_path=str(file),
        )
        try:
            analyzer.analyze_paper(paper, force=args.force)
            print(f"Saved: {analyzer.output_path(paper.paper_id)}")
        except (LLMError, ValueError, OSError) as error:
            print(f"Failed: {error}")


if __name__ == "__main__":
    main()
