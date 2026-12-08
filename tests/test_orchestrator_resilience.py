from pathlib import Path

from src.pipeline import orchestrator


def test_pipeline_finishes_with_evidence_gap_when_search_returns_no_sources(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(orchestrator, "reset_usage", lambda: None)
    monkeypatch.setattr(
        orchestrator,
        "create_research_plan",
        lambda _q: (_ for _ in ()).throw(RuntimeError("planner unavailable")),
    )
    monkeypatch.setattr(orchestrator, "collect_sources", lambda _topics: [])
    monkeypatch.setattr(orchestrator, "evaluate_sources", lambda **_kwargs: [])
    monkeypatch.setattr(orchestrator, "select_sources_for_evidence", lambda **_kwargs: [])
    monkeypatch.setattr(orchestrator, "extract_evidence", lambda **_kwargs: [])
    monkeypatch.setattr(orchestrator, "map_claims", lambda **_kwargs: [])
    monkeypatch.setattr(orchestrator, "run_output_validation", lambda **_kwargs: {
        "overall_status": "passed",
        "deterministic_error_count": 0,
        "deterministic_warning_count": 0,
        "semantic_review": None,
    })
    monkeypatch.setattr(orchestrator, "print_usage", lambda: None)

    orchestrator.run_research("Research a subject with no retrievable sources")

    output_root = tmp_path / "data" / "outputs"
    run_dirs = list(output_root.glob("run_*"))
    assert len(run_dirs) == 1
    report = (run_dirs[0] / "final_report.md").read_text(encoding="utf-8")
    assert "Insufficient verified evidence" in report
    assert (run_dirs[0] / "research_summary.json").exists()
    assert (run_dirs[0] / "validation_report.json").exists()
    import json
    summary = json.loads((run_dirs[0] / "research_summary.json").read_text(encoding="utf-8"))
    assert summary["research_topics"] == 3
    assert summary["sources_collected"] == 0
