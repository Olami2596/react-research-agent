from unittest.mock import patch

from src.agent import source_evaluator, claim_mapper


def _source(index):
    return {
        "title": f"Source {index}",
        "url": f"https://example.org/{index}",
        "content": f"Useful source content for source {index}.",
        "topic_name": "Research",
        "topic_id": "T01",
    }


def test_source_evaluation_failure_retains_sources_as_not_evaluated():
    with patch.object(source_evaluator, "_evaluate_batch", side_effect=RuntimeError("provider unavailable")) as call:
        result = source_evaluator.evaluate_sources("research question", [_source(1), _source(2), _source(3)])
    assert len(result) == 3
    assert all(item["evaluation_status"] == "not_evaluated" for item in result)
    # A failed multi-source batch is split into smaller requests, then
    # individual failures are retained as not_evaluated.
    assert call.call_count == 4


def test_claim_mapping_failure_returns_unsupported_mapping_and_continues():
    evidence = [{
        "evidence_id": "E001",
        "source_id": "S001",
        "source_url": "https://example.org/source",
        "source_domain": "example.org",
        "statement": "A supplied evidence statement.",
        "verification_status": "supported",
    }]
    with patch.object(claim_mapper, "chat_completion", side_effect=RuntimeError("provider unavailable")):
        mappings = claim_mapper.map_claims("research", ["A claim based on evidence."], evidence)
    assert len(mappings) == 1
    assert mappings[0]["support_status"] == "unsupported"
    assert mappings[0]["supporting_evidence"] == []
    assert "unavailable" in mappings[0]["reasoning"]


def test_source_evaluation_uses_compact_multi_source_batches():
    assert source_evaluator.BATCH_SIZE == 2
    assert source_evaluator.CONTENT_LIMIT <= 3000
    assert source_evaluator.MAX_TOKENS <= 1000


def test_extraction_failure_isolated_to_its_batch(monkeypatch):
    from src.agent import evidence_extractor

    sources = [
        {
            "source_id": f"S{i:03d}",
            "title": f"Source {i}",
            "url": f"https://example.org/{i}",
            "content": f"Content for source {i}",
        }
        for i in range(1, 5)
    ]
    with patch.object(
        evidence_extractor,
        "_extract_batch",
        side_effect=[RuntimeError("temporary provider failure"), [], [], []],
    ) as extract:
        result = evidence_extractor.extract_evidence("research", sources)
    assert result == []
    # A failed two-source batch is salvaged as two independent source calls;
    # the next batch still runs normally.
    assert extract.call_count == 4
