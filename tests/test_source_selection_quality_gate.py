from src.pipeline.research import select_sources_for_evidence


def test_unevaluated_sources_are_not_selected_for_evidence_extraction():
    topics = [{"topic_id": "T01", "topic_name": "Diagnosis"}]
    sources = [
        {
            "source_id": "S001",
            "topic_id": "T01",
            "topic_name": "Diagnosis",
            "evaluation_status": "not_evaluated",
            "evidence_quality": "insufficient",
            "suitability": "low",
            "url": "https://example.org/a",
        },
        {
            "source_id": "S002",
            "topic_id": "T01",
            "topic_name": "Diagnosis",
            "evaluation_status": "evaluated",
            "evidence_quality": "moderate",
            "suitability": "medium",
            "url": "https://example.net/b",
        },
    ]

    selected = select_sources_for_evidence(sources, topics)

    assert [item["source_id"] for item in selected] == ["S002"]
