"""Extract clean text from a research paper PDF."""

import importlib.util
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


def ocr_available() -> bool:
    """Return True when optional OCR libraries (pytesseract + pdf2image) exist."""

    return (
        importlib.util.find_spec("pytesseract") is not None
        and importlib.util.find_spec("pdf2image") is not None
    )


def _extract_text_with_ocr(pdf_path: str | Path) -> str:
    """Extract text from a scanned PDF using optional pytesseract + pdf2image."""

    import pdf2image
    import pytesseract

    images = pdf2image.convert_from_path(str(pdf_path))
    pages = [pytesseract.image_to_string(image) or "" for image in images]
    return remove_references(clean_text("\n".join(pages)))


def extract_text(pdf_path: str | Path, enable_ocr: bool = True) -> str:
    """Return the cleaned body text of a PDF, falling back to optional OCR."""

    reader = PdfReader(str(pdf_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    text = remove_references(clean_text("\n".join(pages)))

    if len(text) < 200 and enable_ocr and ocr_available():
        try:
            text = _extract_text_with_ocr(pdf_path)
        except Exception as error:
            raise ValueError(
                f"No usable text in {pdf_path} and OCR failed: {error}"
            ) from error

    if len(text) < 200:
        hint = (
            "Install optional 'pytesseract' and 'pdf2image' (plus Tesseract) "
            "to enable OCR for scanned PDFs."
            if not ocr_available()
            else "OCR also produced insufficient text."
        )
        raise ValueError(
            f"No usable text in {pdf_path} (it may be a scanned PDF). {hint}"
        )
    return text
