
from src.discovery.discovery_pipeline import DiscoveryPipeline


def main():
    pipeline = DiscoveryPipeline()

    papers = pipeline.run(
        category="cs.CV",
        max_results=10,
        download_limit=3
    )

    print("\n" + "=" * 70)
    print("DISCOVERY PIPELINE SUMMARY")
    print("=" * 70)

    downloaded = [
        paper for paper in papers
        if paper.status == "downloaded"
    ]

    failed = [
        paper for paper in papers
        if paper.status == "failed"
    ]

    print(f"Total papers collected: {len(papers)}")
    print(f"Successfully downloaded: {len(downloaded)}")
    print(f"Failed downloads: {len(failed)}")

    print("\nCollected Papers:")

    for index, paper in enumerate(papers, start=1):
        print(f"\n{index}. {paper.title}")
        print(f"Paper ID: {paper.paper_id}")
        print(f"Status: {paper.status}")
        print(f"PDF Path: {paper.pdf_path}")


if __name__ == "__main__":
    main()
