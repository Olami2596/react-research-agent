from src.agent.output_validator import validate_claim_mappings


def test_single_source_supported_claim_is_not_misrepresented_as_corroborated():
    evidence = {
        "evidence_id": "E001",
        "source_id": "S001",
        "source_url": "https://example.org/source",
        "source_domain": "example.org",
        "verification_status": "supported",
    }
    mapping = {
        "claim_id": "C001",
        "claim": "A claim.",
        "support_status": "supported",
        "corroboration_status": "single_domain_support",
        "distinct_supporting_source_count": 1,
        "distinct_domain_count": 1,
        "supporting_evidence": [evidence],
        "partially_supporting_evidence": [],
        "contradicting_evidence": [],
        "uncertain_contradicting_evidence": [],
        "synthesis_evidence_ids": ["E001"],
    }

    result = validate_claim_mappings([mapping], [evidence])

    assert result["single_source_supported_claims"] == 1
    assert any(
        issue["code"] == "single_source_support_not_corroborated"
        for issue in result["issues"]
    )
