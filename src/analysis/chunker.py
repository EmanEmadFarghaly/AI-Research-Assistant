"""Split long papers into overlapping chunks that fit the model context."""


def split_text(text: str, chunk_size: int = 12000, overlap: int = 800) -> list[str]:
    """Split on paragraph, line or sentence boundaries where possible."""

    if chunk_size <= 0 or not 0 <= overlap < chunk_size // 2:
        raise ValueError("Need chunk_size > 0 and 0 <= overlap < chunk_size // 2.")

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            for separator in ("\n\n", "\n", ". ", " "):
                cut = text.rfind(separator, start + chunk_size // 2, end)
                if cut != -1:
                    end = cut + len(separator)
                    break

        chunks.append(text[start:end].strip())

        if end >= len(text):
            break
        start = end - overlap

    return [chunk for chunk in chunks if chunk]
