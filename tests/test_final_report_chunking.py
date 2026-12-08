from types import SimpleNamespace

from src.pipeline import reporting


def _response(content, finish_reason="stop"):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(content=content),
            )
        ]
    )


def _mapping(claim_id, topic, evidence_id, source_id, url):
    evidence = {
        "evidence_id": evidence_id,
        "source_id": source_id,
        "source_title": f"Source {source_id}",
        "source_url": url,
        "source_domain": "example.org",
        "topic_name": topic,
        "statement": f"Evidence statement for {claim_id}.",
        "supporting_text": f"Evidence statement for {claim_id}.",
        "verification_status": "supported",
        "reasoning": "Directly supports the claim.",
    }
    return {
        "claim_id": claim_id,
        "claim": f"Claim {claim_id}.",
        "support_status": "supported",
        "reasoning": "Direct support.",
        "corroboration_status": "single_domain_support",
        "distinct_supporting_source_count": 1,
        "supporting_evidence": [evidence],
        "partially_supporting_evidence": [],
        "contradicting_evidence": [],
        "uncertain_contradicting_evidence": [],
    }


def test_report_is_generated_in_one_request_per_topic(monkeypatch):
    calls = []
    monkeypatch.setattr(
        reporting,
        "chat_completion",
        lambda **kwargs: (calls.append(kwargs) or _response(
            "A concise evidence-grounded section 【E001】. "
            "Unsupported link: https://invented.example/page"
        )),
    )
    topics = [
        {"topic_id": "T01", "topic_name": "Diagnosis"},
        {"topic_id": "T02", "topic_name": "Imaging"},
    ]
    mappings = [
        _mapping("C001", "Diagnosis", "E001", "S001", "https://example.org/1"),
        _mapping("C002", "Imaging", "E002", "S002", "https://example.org/2"),
    ]

    report = reporting.generate_final_report("Research question", topics, mappings)

    assert len(calls) == 2
    assert "### Diagnosis" in report
    assert "### Imaging" in report
    assert "https://example.org/1" in report
    assert "https://example.org/2" in report
    assert "https://invented.example/page" not in report
    assert reporting.generate_final_report.last_run_metadata["status"] == "complete"


def test_truncated_report_section_uses_traceable_fallback(monkeypatch):
    monkeypatch.setattr(
        reporting,
        "chat_completion",
        lambda **kwargs: _response("incomplete", finish_reason="length"),
    )
    topics = [{"topic_id": "T01", "topic_name": "Diagnosis"}]
    mappings = [
        _mapping("C001", "Diagnosis", "E001", "S001", "https://example.org/1")
    ]

    report = reporting.generate_final_report("Research question", topics, mappings)

    assert "C001" in report
    assert "https://example.org/1" in report
    assert reporting.generate_final_report.last_run_metadata["status"] == "partial_fallback"
    assert reporting.generate_final_report.last_run_metadata["sections_fallback"] == 1
