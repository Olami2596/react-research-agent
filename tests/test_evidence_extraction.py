"""
Small integration test for the evidence extraction pipeline.

Run from the project root:
    python test_evidence_extraction.py

This calls the real extract_evidence() function and therefore uses the
configured LLM provider/API credentials in your .env file.
"""

from src.agent.evidence_extractor import extract_evidence


RESEARCH_QUESTION = (
    "How is artificial intelligence being used in healthcare, and what "
    "benefits and challenges does it create?"
)

SAMPLE_SOURCE = {
    "source_id": "S001",
    "title": "Artificial Intelligence in Healthcare: Sample Research Source",
    "url": "https://example.com/ai-in-healthcare-sample",
    "category": "healthcare",
    "suitability": "high",
    "evidence_quality": "strong",
    "content": """
Artificial intelligence is increasingly used in healthcare to support
medical image analysis, clinical decision support, and administrative
workflows. Machine learning systems can help clinicians identify patterns
in medical images, including X-rays and MRI scans.

AI tools may help healthcare professionals process large volumes of
clinical information more quickly. However, their performance depends on
the quality and representativeness of the data used to develop them.
Systems trained on datasets that do not adequately represent some patient
groups may perform less accurately for those groups.

Healthcare organisations must also consider patient privacy, data
security, transparency, and human oversight when deploying AI systems.
AI tools are intended to support clinical professionals, and their outputs
should be evaluated in the context of a patient's clinical circumstances.
""".strip(),
}


def main() -> None:
    print("=" * 72)
    print("EVIDENCE EXTRACTION INTEGRATION TEST")
    print("=" * 72)
    print(f"Research question: {RESEARCH_QUESTION}")
    print(f"Sample source: {SAMPLE_SOURCE['source_id']} - {SAMPLE_SOURCE['title']}")
    print("\nCalling extract_evidence()...")

    evidence_records = extract_evidence(
        query=RESEARCH_QUESTION,
        evaluated_sources=[SAMPLE_SOURCE],
    )

    print("\n" + "=" * 72)
    print(f"RESULTS: {len(evidence_records)} evidence record(s)")
    print("=" * 72)

    if not evidence_records:
        print(
            "No evidence was returned. Check the extraction logs, model "
            "response, and API configuration."
        )
        return

    valid_statuses = {
        "supported",
        "partially_supported",
        "unsupported",
        "unverified",
    }

    for record in evidence_records:
        evidence_id = record.get("evidence_id", "NO_ID")
        quote = record.get("supporting_text", "")
        status = record.get("verification_status", "missing")
        quote_is_exact = quote in SAMPLE_SOURCE["content"]

        print(f"\n{evidence_id}")
        print(f"Statement: {record.get('statement', '')}")
        print(f"Evidence type: {record.get('evidence_type', 'missing')}")
        print(f'Quotation: "{quote}"')
        print(f"Quotation appears verbatim in source: {quote_is_exact}")
        print(f"Verification status: {status}")
        print(f"Verification reason: {record.get('verification_reason', '')}")

        if status not in valid_statuses:
            print("WARNING: Unexpected or missing verification status.")

    all_quotes_exact = all(
        record.get("supporting_text", "") in SAMPLE_SOURCE["content"]
        for record in evidence_records
    )
    all_have_status = all(
        record.get("verification_status") in valid_statuses
        for record in evidence_records
    )

    print("\n" + "=" * 72)
    print("TEST CHECKS")
    print("=" * 72)
    print(f"Evidence records returned: {len(evidence_records) > 0}")
    print(f"All quotations are verbatim: {all_quotes_exact}")
    print(f"All records have a valid verification status: {all_have_status}")

    if not all_quotes_exact or not all_have_status:
        raise SystemExit("TEST FINISHED WITH VALIDATION WARNINGS.")

    print("\nTest completed. Review the evidence and verification reasons above.")


if __name__ == "__main__":
    main()
