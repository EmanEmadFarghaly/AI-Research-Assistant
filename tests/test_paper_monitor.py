import json
from unittest.mock import Mock

import pytest

from src.models.paper import Paper
from src.monitoring.paper_monitor import PaperMonitor


def create_paper(paper_id, status="new"):
    return Paper(
        paper_id=paper_id,
        title=f"Paper {paper_id}",
        authors=["Author A"],
        abstract="A computer vision research paper.",
        source="arxiv",
        paper_url=f"https://arxiv.org/abs/{paper_id}",
        pdf_url=f"https://arxiv.org/pdf/{paper_id}",
        status=status,
    )


def test_run_once_tracks_new_papers_and_syncs_sheets(tmp_path):
    state_file = tmp_path / "seen_papers.json"

    pipeline = Mock()
    pipeline.run.return_value = [
        create_paper("arxiv:1", status="downloaded"),
        create_paper("semantic_scholar:2", status="new"),
    ]

    sheets_client = Mock()
    sheets_client.is_configured.return_value = True
    sheets_client.sync_papers.return_value = {"added": 2, "skipped": 0}

    monitor = PaperMonitor(
        pipeline=pipeline,
        sheets_client=sheets_client,
        state_path=str(state_file),
    )

    first_summary = monitor.run_once(
        category="cs.CV",
        max_results=5,
        download_limit=1,
        semantic_scholar_query="computer vision",
    )

    assert first_summary["total_papers"] == 2
    assert first_summary["new_papers"] == 2
    assert first_summary["downloaded"] == 1
    assert first_summary["sheets_added"] == 2
    assert first_summary["sheets_skipped"] == 0
    assert json.loads(state_file.read_text(encoding="utf-8")) == [
        "arxiv:1",
        "semantic_scholar:2",
    ]

    # Second run with the same papers should report 0 new papers.
    sheets_client.sync_papers.return_value = {"added": 0, "skipped": 2}
    second_summary = monitor.run_once()

    assert second_summary["total_papers"] == 2
    assert second_summary["new_papers"] == 0
    assert second_summary["sheets_added"] == 0
    assert second_summary["sheets_skipped"] == 2


def test_run_once_skips_sheets_when_unconfigured(tmp_path):
    pipeline = Mock()
    pipeline.run.return_value = [create_paper("arxiv:1")]

    sheets_client = Mock()
    sheets_client.is_configured.return_value = False

    monitor = PaperMonitor(
        pipeline=pipeline,
        sheets_client=sheets_client,
        state_path=str(tmp_path / "seen.json"),
    )

    summary = monitor.run_once()

    assert summary["new_papers"] == 1
    sheets_client.sync_papers.assert_not_called()


def test_run_once_survives_sheets_error(tmp_path):
    pipeline = Mock()
    pipeline.run.return_value = [create_paper("arxiv:1")]

    sheets_client = Mock()
    sheets_client.is_configured.return_value = True
    sheets_client.sync_papers.side_effect = RuntimeError("API error")

    monitor = PaperMonitor(
        pipeline=pipeline,
        sheets_client=sheets_client,
        state_path=str(tmp_path / "seen.json"),
    )

    summary = monitor.run_once()

    assert summary["total_papers"] == 1
    assert summary["new_papers"] == 1
    assert summary["sheets_added"] == 0


def test_run_scheduled_runs_expected_number_of_times(tmp_path):
    pipeline = Mock()
    pipeline.run.return_value = [create_paper("arxiv:1")]

    sheets_client = Mock()
    sheets_client.is_configured.return_value = False

    sleep_mock = Mock()

    monitor = PaperMonitor(
        pipeline=pipeline,
        sheets_client=sheets_client,
        state_path=str(tmp_path / "seen.json"),
    )

    summaries = monitor.run_scheduled(
        interval_seconds=60,
        max_runs=3,
        sleep_fn=sleep_mock,
    )

    assert len(summaries) == 3
    assert sleep_mock.call_count == 2
    sleep_mock.assert_called_with(60)


def test_run_scheduled_continues_after_run_failure(tmp_path):
    pipeline = Mock()
    pipeline.run.side_effect = [
        RuntimeError("temporary failure"),
        [create_paper("arxiv:1")],
    ]

    sheets_client = Mock()
    sheets_client.is_configured.return_value = False

    monitor = PaperMonitor(
        pipeline=pipeline,
        sheets_client=sheets_client,
        state_path=str(tmp_path / "seen.json"),
    )

    summaries = monitor.run_scheduled(
        interval_seconds=10,
        max_runs=2,
        sleep_fn=lambda _: None,
    )

    assert len(summaries) == 2
    assert "error" in summaries[0]
    assert summaries[1]["new_papers"] == 1


def test_run_scheduled_rejects_invalid_arguments(tmp_path):
    monitor = PaperMonitor(
        pipeline=Mock(),
        sheets_client=Mock(),
        state_path=str(tmp_path / "seen.json"),
    )

    with pytest.raises(ValueError):
        monitor.run_scheduled(interval_seconds=0)

    with pytest.raises(ValueError):
        monitor.run_scheduled(interval_seconds=10, max_runs=0)


def test_load_seen_paper_ids_rejects_non_list_json(tmp_path):
    state_file = tmp_path / "seen.json"
    state_file.write_text('{"invalid": true}', encoding="utf-8")

    monitor = PaperMonitor(
        pipeline=Mock(),
        sheets_client=Mock(),
        state_path=str(state_file),
    )

    with pytest.raises(ValueError):
        monitor.load_seen_paper_ids()
