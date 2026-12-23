
from src.discovery.arxiv_client import ArxivClient
from src.discovery.paper_filter import PaperFilter
from src.discovery.pdf_downloader import PDFDownloader
from src.models.paper import Paper


class DiscoveryPipeline:
    """Orchestrates the paper discovery and collection workflow."""

    def __init__(self):
        self.arxiv_client = ArxivClient()
        self.paper_filter = PaperFilter()
        self.pdf_downloader = PDFDownloader()

    def run(
        self,
        category: str = "cs.CV",
        max_results: int = 10,
        download_limit: int = 3
    ) -> list[Paper]:
        """Fetch, deduplicate, filter, and download research papers."""

        if download_limit < 0:
            raise ValueError("download_limit cannot be negative.")

        print("\n[1/4] Fetching papers from arXiv...")

        papers = self.arxiv_client.search_papers(
            category=category,
            max_results=max_results
        )

        print(f"Fetched: {len(papers)} papers")

        print("\n[2/4] Removing duplicates...")

        papers = self.paper_filter.deduplicate(papers)

        print(f"Unique papers: {len(papers)}")

        print("\n[3/4] Filtering papers...")

        papers = self.paper_filter.filter_papers(
            papers,
            require_abstract=True
        )

        print(f"Papers with abstracts: {len(papers)}")

        print("\n[4/4] Downloading PDFs...")

        papers_to_download = papers[:download_limit]

        for index, paper in enumerate(papers_to_download, start=1):
            print(
                f"\nDownloading {index}/{len(papers_to_download)}: "
                f"{paper.title}"
            )

            try:
                path = self.pdf_downloader.download_pdf(paper)
                print(f"Downloaded successfully: {path}")

            except (Exception) as error:
                print(f"Download failed: {error}")
                # The downloader already sets status to "failed".
                continue

        return papers
