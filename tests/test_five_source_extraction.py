
import json
from pathlib import Path

from src.agent.evidence_extractor import extract_evidence


RESEARCH_QUESTION = (
    "How is Artificial Intelligence transforming healthcare, "
    "education, finance, cybersecurity, and the global labour market?"
)

SOURCES_PATH = Path("data/source_evaluation.json")
TEST_SOURCE_COUNT = 5


def main():
    if not SOURCES_PATH.exists():
        raise FileNotFoundError(
            f"Selected sources file not found: {SOURCES_PATH}"
        )

    with SOURCES_PATH.open("r", encoding="utf-8") as file:
        sources = json.load(file)

    if not isinstance(sources, list) or len(sources) < TEST_SOURCE_COUNT:
        raise ValueError(
            f"Expected at least {TEST_SOURCE_COUNT} sources, "
            f"but found {len(sources) if isinstance(sources, list) else 0}."
        )

    test_sources = sources[:TEST_SOURCE_COUNT]

    print("=" * 70)
    print("FIVE-SOURCE EVIDENCE EXTRACTION TEST")
    print("=" * 70)

    for source in test_sources:
        print(f"\n{source.get('source_id')} - {source.get('title')}")
        print(f"Topic: {source.get('topic_name')}")

    print("\nStarting extraction...")

    evidence = extract_evidence(
        query=RESEARCH_QUESTION,
        evaluated_sources=test_sources,
    )

    print("\n" + "=" * 70)
    print("EVIDENCE RESULTS")
    print("=" * 70)

    for record in evidence:
        print(f"\n{record['evidence_id']}")
        print(f"Source: {record.get('source_title')}")
        print(f"Statement: {record.get('statement')}")
        print(f"Evidence type: {record.get('evidence_type')}")
        print(f"Verification: {record.get('verification_status')}")
        print(f"Quotation: {record.get('supporting_text')}")

    # Validation checks
    evidence_ids = [item.get("evidence_id") for item in evidence]

    source_counts = {}
    for item in evidence:
        source_id = item.get("source_id")
        source_counts[source_id] = source_counts.get(source_id, 0) + 1

    source_content = {
        source["source_id"]: source["content"]
        for source in test_sources
    }

    all_quotes_exact = all(
        item.get("supporting_text", "")
        in source_content.get(item.get("source_id"), "")
        for item in evidence
    )

    all_ids_unique = len(evidence_ids) == len(set(evidence_ids))

    all_ids_sequential = evidence_ids == [
        f"E{i:03d}" for i in range(1, len(evidence) + 1)
    ]

    within_record_limit = all(
        count <= 3 for count in source_counts.values()
    )

    valid_statuses = {
        "supported",
        "partially_supported",
        "unsupported",
        "unverified",
    }

    all_statuses_valid = all(
        item.get("verification_status") in valid_statuses
        for item in evidence
    )

    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)

    checks = {
        "Evidence records returned": len(evidence) > 0,
        "All quotations are exact": all_quotes_exact,
        "Evidence IDs are unique": all_ids_unique,
        "Evidence IDs are sequential": all_ids_sequential,
        "Maximum 3 records per source": within_record_limit,
        "All verification statuses valid": all_statuses_valid,
    }

    for description, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {description}")

    print("\nEvidence records per source:")
    for source_id, count in source_counts.items():
        print(f"  {source_id}: {count}")

    if not all(checks.values()):
        raise SystemExit("\nTEST FAILED: Review the validation results.")

    print("\nALL AUTOMATED CHECKS PASSED.")


if __name__ == "__main__":
    main()
