"""Extract clean text from a research paper PDF."""

import re
from pathlib import Path

from pypdf import PdfReader

REFERENCES_HEADING = re.compile(
    r"^\s*(?:\d+\.?\s*)?(references|bibliography)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
APPENDIX_HEADING = re.compile(
    r"^\s*(?:appendix\b.*|[A-Z]\.?\s+appendix\b.*|supplementary material.*)$",
    re.IGNORECASE | re.MULTILINE,
)


def clean_text(text: str) -> str:
    """Fix common PDF artifacts."""

    text = text.replace("\x00", "")
    # Re-join words hyphenated across lines: "segmen-\ntation".
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def remove_references(text: str) -> str:
    """Drop the reference list, keeping any appendix that follows it."""

    matches = list(REFERENCES_HEADING.finditer(text))
    # Only trust a heading in the second half (not a table of contents).
    if not matches or matches[-1].start() < len(text) * 0.4:
        return text

    start = matches[-1].start()
    appendix = APPENDIX_HEADING.search(text, matches[-1].end())
    tail = text[appendix.start():] if appendix else ""
    return (text[:start] + tail).strip()


def extract_text(pdf_path: str | Path) -> str:
    """Return the cleaned body text of a PDF."""

    reader = PdfReader(str(pdf_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    text = remove_references(clean_text("\n".join(pages)))

    if len(text) < 200:
        raise ValueError(
            f"No usable text in {pdf_path} (it may be a scanned PDF)."
        )
    return text
