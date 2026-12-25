"""Run Agent 2 on its own: python -m src.analysis [--pdf FILE]"""

import argparse
from pathlib import Path

from pypdf import PdfReader

from src.analysis.analyzer import PaperAnalyzer
from src.analysis.llm_client import LLMError
from src.models.paper import Paper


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
        paper = Paper(
            paper_id=file.stem,
            title=pdf_title(file),
            source="arxiv",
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
