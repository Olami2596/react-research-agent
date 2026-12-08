"""Tests for bounded, fault-tolerant topic-scoped claim synthesis."""
import json
from types import SimpleNamespace
from unittest.mock import patch
import main


def _response(content=None, finish_reason="stop"):
    return SimpleNamespace(choices=[SimpleNamespace(
        finish_reason=finish_reason,
        message=SimpleNamespace(content=content),
    )])


def _evidence(evidence_id, topic="Diagnostics", status="supported"):
    return {
        "evidence_id": evidence_id,
        "source_id": f"S-{evidence_id}",
        "source_title": f"Source {evidence_id}",
        "source_url": f"https://example.com/{evidence_id}",
        "topic_name": topic,
        "statement": f"Evidence statement for {evidence_id}.",
        "verification_status": status,
    }


def test_synthesizes_separately_by_topic():
    evidence = [
        _evidence("E001", "Diagnostics"),
        _evidence("E002", "Diagnostics", "partially_supported"),
        _evidence("E003", "Benefits"),
    ]
    topics = [
        {"topic_name": "Diagnostics", "topic_id": "T01"},
        {"topic_name": "Benefits", "topic_id": "T02"},
    ]
    responses = [
        _response(json.dumps({"claims": [
            {"claim": "AI is used in diagnostic workflows.", "evidence_ids": ["E001", "E002"]}
        ]})),
        _response(json.dumps({"claims": [
            {"claim": "AI has reported operational benefits.", "evidence_ids": ["E003"]}
        ]})),
    ]
    with patch.object(main, "chat_completion", side_effect=responses) as llm:
        claims = main.synthesize_claims("Research AI", topics, evidence)
    assert llm.call_count == 2
    assert len(claims) == 2
    assert claims[0]["evidence_ids"] == ["E001", "E002"]
    assert claims[1]["evidence_ids"] == ["E003"]


def test_truncated_response_falls_back_without_retry_amplification():
    evidence = [_evidence("E001"), _evidence("E002")]
    topics = [{"topic_name": "Diagnostics", "topic_id": "T01"}]
    with patch.object(main, "chat_completion", return_value=_response(None, "length")) as llm:
        claims = main.synthesize_claims("Research AI", topics, evidence)
    assert llm.call_count == 1
    assert {e for claim in claims for e in claim["evidence_ids"]} == {"E001", "E002"}


def test_fabricated_evidence_ids_are_rejected_and_fallback_is_used():
    evidence = [_evidence("E001")]
    topics = [{"topic_name": "Diagnostics", "topic_id": "T01"}]
    bad = _response(json.dumps({"claims": [
        {"claim": "Fabricated claim.", "evidence_ids": ["E999"]}
    ]}))
    with patch.object(main, "chat_completion", return_value=bad) as llm:
        claims = main.synthesize_claims("Research AI", topics, evidence)
    assert llm.call_count == 1
    assert claims[0]["claim"] == "Evidence statement for E001."
    assert claims[0]["evidence_ids"] == ["E001"]
