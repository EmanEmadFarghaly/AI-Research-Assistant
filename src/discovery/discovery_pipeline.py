
import requests

from src.discovery.arxiv_client import ArxivClient
from src.discovery.paper_filter import PaperFilter
from src.discovery.pdf_downloader import PDFDownloader
from src.discovery.semantic_scholar_client import SemanticScholarClient
from src.models.paper import Paper


class DiscoveryPipeline:
    """Orchestrates the paper discovery and collection workflow."""

    def __init__(self):
        self.arxiv_client = ArxivClient()
        self.semantic_scholar_client = SemanticScholarClient()
        self.paper_filter = PaperFilter()
        self.pdf_downloader = PDFDownloader()

    def run(
        self,
        category: str = "cs.CV",
        max_results: int = 10,
        download_limit: int = 3,
        semantic_scholar_query: str | None = None,
        semantic_scholar_limit: int = 10,
        keywords: list[str] | None = None,
    ) -> list[Paper]:
        """Fetch, deduplicate, filter, and download research papers."""

        if download_limit < 0:
            raise ValueError("download_limit cannot be negative.")

        print("\n[1/5] Fetching papers from arXiv...")

        papers = self.arxiv_client.search_papers(
            category=category,
            max_results=max_results
        )

        print(f"Fetched from arXiv: {len(papers)} papers")

        if semantic_scholar_query:
            print("\n[2/5] Fetching papers from Semantic Scholar...")

            try:
                semantic_papers = self.semantic_scholar_client.search_papers(
                    query=semantic_scholar_query,
                    limit=semantic_scholar_limit
                )
                print(
                    f"Fetched from Semantic Scholar: "
                    f"{len(semantic_papers)} papers"
                )
                papers.extend(semantic_papers)

            except requests.RequestException as error:
                print(f"Semantic Scholar fetch failed: {error}")
        else:
            print("\n[2/5] Skipping Semantic Scholar (no query provided).")

        print("\n[3/5] Removing duplicates...")

        papers = self.paper_filter.deduplicate(papers)

        print(f"Unique papers: {len(papers)}")

        print("\n[4/5] Filtering papers...")

        papers = self.paper_filter.filter_papers(
            papers,
            keywords=keywords,
            require_abstract=True
        )

        print(f"Papers after filtering: {len(papers)}")

        print("\n[5/5] Downloading PDFs...")

        papers_to_download = papers[:download_limit]

        for index, paper in enumerate(papers_to_download, start=1):
            print(
                f"\nDownloading {index}/{len(papers_to_download)}: "
                f"{paper.title}"
            )

            try:
                path = self.pdf_downloader.download_pdf(paper)
                print(f"Downloaded successfully: {path}")

            except Exception as error:
                print(f"Download failed: {error}")
                # The downloader already sets status to "failed".
                continue

        return papers
