"""
Focused integration test for evidence verification edge cases.

Run from the project root:
    python test_evidence_verification.py

This calls the real verify_evidence() function and therefore uses the
configured LLM provider/API credentials in your .env file.
"""

from src.agent.evidence_extractor import verify_evidence


TEST_CASES = [
    {
        "evidence_id": "E001",
        "statement": (
            "The hospital deployed an AI system to analyse chest X-rays."
        ),
        "evidence_type": "explicit",
        "supporting_text": (
            "The hospital deployed an AI system to analyse chest X-rays."
        ),
        "expected": "supported",
        "purpose": "Direct support",
    },
    {
        "evidence_id": "E002",
        "statement": (
            "The system reduced image review time in all hospitals "
            "and improved diagnostic accuracy."
        ),
        "evidence_type": "explicit",
        "supporting_text": (
            "The system reduced image review time in a pilot study."
        ),
        "expected": "partially_supported",
        "purpose": "Partially supported; statement adds unsupported scope "
                   "and a diagnostic-accuracy claim",
    },
    {
        "evidence_id": "E003",
        "statement": "The AI system reduced hospital costs by 40%.",
        "evidence_type": "explicit",
        "supporting_text": (
            "The hospital deployed an AI system to analyse chest X-rays."
        ),
        "expected": "unsupported",
        "purpose": "Unrelated quotation",
    },
]


def main() -> None:
    print("=" * 72)
    print("EVIDENCE VERIFICATION EDGE-CASE TEST")
    print("=" * 72)

    print("\nSubmitting three deliberately different evidence cases...")
    results = verify_evidence(TEST_CASES)

    result_by_id = {
        item.get("evidence_id"): item
        for item in results
        if isinstance(item, dict)
    }

    valid_statuses = {
        "supported",
        "partially_supported",
        "unsupported",
        "unverified",
    }

    print("\n" + "=" * 72)
    print("RESULTS")
    print("=" * 72)

    for case in TEST_CASES:
        result = result_by_id.get(case["evidence_id"], {})
        actual = result.get("verification_status", "missing")
        expected = case["expected"]
        matched = actual == expected

        print(f"\n{case['evidence_id']} - {case['purpose']}")
        print(f"Statement: {case['statement']}")
        print(f'Quotation: "{case["supporting_text"]}"')
        print(f"Expected: {expected}")
        print(f"Actual:   {actual}")
        print(f"Reason:   {result.get('verification_reason', 'No result returned')}")
        print(f"Expected classification matched: {matched}")

    all_records_returned = len(result_by_id) == len(TEST_CASES)
    all_statuses_valid = all(
        result_by_id.get(case["evidence_id"], {}).get("verification_status")
        in valid_statuses
        for case in TEST_CASES
    )
    all_classifications_matched = all(
        result_by_id.get(case["evidence_id"], {}).get("verification_status")
        == case["expected"]
        for case in TEST_CASES
    )

    print("\n" + "=" * 72)
    print("TEST SUMMARY")
    print("=" * 72)
    print(f"All three records returned: {all_records_returned}")
    print(f"All statuses valid: {all_statuses_valid}")
    print(f"All expected classifications matched: {all_classifications_matched}")

    if not all_records_returned or not all_statuses_valid:
        raise SystemExit("TEST FAILED: missing records or invalid statuses.")

    if not all_classifications_matched:
        print(
            "\nWARNING: The verifier returned valid results, but one or more "
            "classifications differed from expectations. Review the reasons "
            "above; this is the behaviour we are testing."
        )
    else:
        print("\nAll verification edge cases behaved as expected.")


if __name__ == "__main__":
    main()
