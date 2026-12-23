import re
from pathlib import Path

import requests

from src.models.paper import Paper


class PDFDownloader:
    """Download and validate research paper PDF files."""

    def __init__(self, output_dir: str = "data/papers"):
        self.output_dir = Path(output_dir)

        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "AI-Research-Assistant/1.0"
        })

    def download_pdf(self, paper: Paper) -> str:
        """
        Download a paper PDF, validate it, and update its metadata.

        Returns:
            The local path of the downloaded PDF.
        """

        if not paper.pdf_url:
            paper.status = "failed"
            raise ValueError(
                f"Paper {paper.paper_id} does not have a PDF URL."
            )

        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Create a safe filename from the paper ID.
        safe_id = re.sub(
            r"[^A-Za-z0-9._-]+",
            "_",
            paper.paper_id
        )

        destination = self.output_dir / f"{safe_id}.pdf"
        temporary_file = self.output_dir / f"{safe_id}.part"

        # Reuse an existing valid PDF.
        if destination.exists():
            with destination.open("rb") as file:
                if file.read(5) == b"%PDF-":
                    paper.pdf_path = str(destination)
                    paper.status = "downloaded"
                    return str(destination)

            destination.unlink()

        try:
            response = self.session.get(
                str(paper.pdf_url),
                stream=True,
                timeout=(10, 60)
            )

            response.raise_for_status()

            with temporary_file.open("wb") as file:
                for chunk in response.iter_content(
                    chunk_size=8192
                ):
                    if chunk:
                        file.write(chunk)

            # A real PDF file starts with the %PDF- signature.
            with temporary_file.open("rb") as file:
                signature = file.read(5)

            if signature != b"%PDF-":
                raise ValueError(
                    f"Downloaded content is not a valid PDF: "
                    f"{paper.paper_id}"
                )

            # Move the complete file into its final location.
            temporary_file.replace(destination)

            paper.pdf_path = str(destination)
            paper.status = "downloaded"

            return str(destination)

        except Exception:
            paper.status = "failed"

            if temporary_file.exists():
                temporary_file.unlink()

            raise

        finally:
            if "response" in locals():
                response.close()
