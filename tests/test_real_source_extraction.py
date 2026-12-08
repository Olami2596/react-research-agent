import json
from pathlib import Path

from src.agent.evidence_extractor import extract_evidence

QUESTION = (
    "How is artificial intelligence being used in healthcare, "
    "and what benefits and challenges does it create?"
)

SOURCES_PATH = Path("data/outputs/selected_sources.json")
OUTPUT_PATH = Path("data/outputs/real_source_evidence.json")


def main():
    if not SOURCES_PATH.exists():
        raise FileNotFoundError(
            f"Selected sources file not found: {SOURCES_PATH}. "
            "Run test_pipeline_source_integration.py first."
        )

    with SOURCES_PATH.open("r", encoding="utf-8") as file:
        selected_sources = json.load(file)

    if not isinstance(selected_sources, list) or not selected_sources:
        raise RuntimeError("No selected sources available.")

    # Select two sources from different research topics.
    test_sources = []
    used_topics = set()

    for source in selected_sources:
        if not isinstance(source, dict):
            continue

        topic = source.get("topic_name")

        if topic and topic not in used_topics:
            test_sources.append(source)
            used_topics.add(topic)

        if len(test_sources) == 2:
            break

    if len(test_sources) < 2:
        raise RuntimeError("Could not find two sources from different research topics.")

    print("=" * 70)
    print("REAL-SOURCE EVIDENCE EXTRACTION TEST")
    print("=" * 70)

    for source in test_sources:
        print(f"\nSource: {source.get('source_id')}")
        print(f"Topic: {source.get('topic_name')}")
        print(f"Title: {source.get('title')}")
        print(f"Content length: {len(source.get('content', ''))}")

    # Extract and verify evidence.
    evidence = extract_evidence(
        query=QUESTION,
        evaluated_sources=test_sources,
    )

    if not isinstance(evidence, list) or not evidence:
        raise RuntimeError("No evidence was extracted.")

    print("\n========== EVIDENCE RESULTS ==========")

    checks = {
        "Evidence was returned": len(evidence) > 0,
        "Evidence IDs are unique": len({item.get("evidence_id") for item in evidence})
        == len(evidence),
        "Every record has a source ID": all(item.get("source_id") for item in evidence),
        "Every record has a supporting quote": all(
            item.get("supporting_text") for item in evidence
        ),
        "Every record has a verification status": all(
            item.get("verification_status") for item in evidence
        ),
        "Every supporting quote exists in original source": True,
    }

    source_registry = {
        source["source_id"]: source
        for source in test_sources
        if source.get("source_id")
    }

    for item in evidence:
        source = source_registry.get(item.get("source_id"), {})
        quote = item.get("supporting_text", "")
        original_content = source.get("content", "")

        exact_quote = bool(quote) and quote in original_content

        print(f"\nEvidence ID: {item.get('evidence_id')}")
        print(f"Source ID: {item.get('source_id')}")
        print(f"Statement: {item.get('statement')}")
        print(f"Verification: {item.get('verification_status')}")
        print(f"Exact quote: {exact_quote}")

        if not exact_quote:
            checks["Every supporting quote exists in original source"] = False

    print("\n========== INTEGRATION CHECKS ==========")

    for description, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {description}")

    if not all(checks.values()):
        raise SystemExit("\nREAL-SOURCE EXTRACTION TEST FAILED.")

    # Persist complete evidence records for downstream tests.
    # Later tests can load this file without repeating extraction.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            evidence,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(f"\nEvidence saved to: {OUTPUT_PATH}")
    print("\nALL REAL-SOURCE EXTRACTION CHECKS PASSED.")


if __name__ == "__main__":
    main()
