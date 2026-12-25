"""Run Agent 3 on saved analyses: python -m src.insights [--limit N]"""

import argparse

from src.analysis.llm_client import LLMError
from src.insights.agent import ResearchInsightsAgent, load_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare analyzed papers.")
    parser.add_argument("--analysis-dir", default="data/analysis")
    parser.add_argument("--limit", type=int, default=5, help="Newest N analyses.")
    args = parser.parse_args()

    agent = ResearchInsightsAgent()
    try:
        records = load_records(args.analysis_dir)[:args.limit]
        print(f"Comparing {len(records)} papers with {agent.llm.model} ...")
        _, markdown_path = agent.save(agent.generate(records))
    except (LLMError, ValueError, OSError) as error:
        raise SystemExit(f"Failed: {error}")
    print(f"Saved: {markdown_path}")


if __name__ == "__main__":
    main()
