import json
from pathlib import Path
from collections import Counter

from main import enrich_evidence_metadata, synthesize_claims
from src.agent.claim_mapper import map_claims

QUESTION = (
    "How is artificial intelligence being used in healthcare, "
    "and what benefits and challenges does it create?"
)

OUTPUT_DIR = Path("data/outputs")
EVIDENCE_PATH = OUTPUT_DIR / "real_source_evidence.json"
SOURCES_PATH = OUTPUT_DIR / "selected_sources.json"
CLAIMS_PATH = OUTPUT_DIR / "real_source_claims.json"
MAPPINGS_PATH = OUTPUT_DIR / "real_source_claim_mappings.json"

EVIDENCE_FIELDS = (
    "supporting_evidence",
    "partially_supporting_evidence",
    "contradicting_evidence",
    "uncertain_contradicting_evidence",
)

VALID_SUPPORT_STATUSES = {
    "supported",
    "partially_supported",
    "contradicted",
    "mixed",
    "unsupported",
}


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}. "
            "Run the real-source extraction test first."
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def build_topics(selected_sources: list[dict]) -> list[dict]:
    """Rebuild the topic metadata needed by claim synthesis."""
    topics_by_id = {}

    for source in selected_sources:
        topic_id = source.get("topic_id")
        topic_name = source.get("topic_name")

        if not topic_id or not topic_name:
            continue

        if topic_id not in topics_by_id:
            topics_by_id[topic_id] = {
                "topic_id": topic_id,
                "topic_name": topic_name,
                "search_query": source.get("research_topic", ""),
            }

    return list(topics_by_id.values())


def main():
    print("=" * 70)
    print("REAL-SOURCE CLAIM SYNTHESIS AND MAPPING TEST")
    print("=" * 70)

    evidence_records = load_json(EVIDENCE_PATH)
    selected_sources = load_json(SOURCES_PATH)

    if not isinstance(evidence_records, list) or not evidence_records:
        raise RuntimeError("The evidence file contains no evidence records.")

    if not isinstance(selected_sources, list) or not selected_sources:
        raise RuntimeError("The selected-sources file contains no sources.")

    # Restore source/topic metadata just as the main pipeline does.
    evidence_records = enrich_evidence_metadata(
        evidence_records=evidence_records,
        selected_sources=selected_sources,
    )

    topics = build_topics(selected_sources)

    print(f"\nEvidence records loaded: {len(evidence_records)}")
    print(f"Research topics loaded: {len(topics)}")

    eligible_evidence = [
        item
        for item in evidence_records
        if item.get("verification_status") in ("supported", "partially_supported")
        and item.get("evidence_id")
        and item.get("statement")
    ]

    if not eligible_evidence:
        raise RuntimeError("No eligible verified evidence is available.")

    valid_evidence_ids = {item["evidence_id"] for item in eligible_evidence}

    # --------------------------------------------------------
    # STEP 1: SYNTHESIZE CLAIMS
    # --------------------------------------------------------

    print("\n========== CLAIM SYNTHESIS ==========")

    synthesized_claims = synthesize_claims(
        question=QUESTION,
        topics=topics,
        evidence_records=evidence_records,
    )

    if not isinstance(synthesized_claims, list) or not synthesized_claims:
        raise RuntimeError("Claim synthesis returned no valid claims.")

    synthesis_checks = {
        "Claims were synthesized": len(synthesized_claims) > 0,
        "Every claim has text": all(
            isinstance(item.get("claim"), str) and item["claim"].strip()
            for item in synthesized_claims
        ),
        "Every claim has evidence IDs": all(
            isinstance(item.get("evidence_ids"), list) and bool(item["evidence_ids"])
            for item in synthesized_claims
        ),
        "Every synthesis evidence ID exists": all(
            evidence_id in valid_evidence_ids
            for item in synthesized_claims
            for evidence_id in item.get("evidence_ids", [])
        ),
    }

    for index, item in enumerate(synthesized_claims, start=1):
        print(f"\nC{index:03d}: {item['claim']}")
        print(f"Evidence IDs: {', '.join(item['evidence_ids'])}")

    for description, passed in synthesis_checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {description}")

    if not all(synthesis_checks.values()):
        raise SystemExit("\nCLAIM SYNTHESIS CHECKS FAILED.")

    with CLAIMS_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            synthesized_claims,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(f"\nSynthesized claims saved to: {CLAIMS_PATH}")

    # --------------------------------------------------------
    # STEP 2: MAP CLAIMS TO EVIDENCE
    # --------------------------------------------------------

    print("\n========== CLAIM-TO-EVIDENCE MAPPING ==========")

    claims = [item["claim"] for item in synthesized_claims]

    claim_provenance = {
        item["claim"].casefold(): item["evidence_ids"] for item in synthesized_claims
    }

    mappings = map_claims(
        query=QUESTION,
        claims=claims,
        evidence_records=evidence_records,
    )

    if not isinstance(mappings, list) or not mappings:
        raise RuntimeError("Claim mapping returned no results.")

    mapping_checks = {
        "Mappings were returned": len(mappings) > 0,
        "Every mapping has a claim ID": all(item.get("claim_id") for item in mappings),
        "Every mapping has claim text": all(
            isinstance(item.get("claim"), str) and item["claim"].strip()
            for item in mappings
        ),
        "Every mapping has a valid support status": all(
            item.get("support_status") in VALID_SUPPORT_STATUSES for item in mappings
        ),
        "Every mapping has all evidence relationship groups": all(
            isinstance(item.get(field), list)
            for item in mappings
            for field in EVIDENCE_FIELDS
        ),
        "Every mapped evidence ID exists": all(
            evidence.get("evidence_id") in valid_evidence_ids
            for item in mappings
            for field in EVIDENCE_FIELDS
            for evidence in item.get(field, [])
        ),
    }

    for mapping in mappings:
        claim_text = mapping.get("claim", "").casefold()
        mapping["synthesis_evidence_ids"] = claim_provenance.get(
            claim_text,
            [],
        )

        print(
            f"\n{mapping.get('claim_id')} | "
            f"{str(mapping.get('support_status', 'unknown')).upper()}"
        )
        print(mapping.get("claim"))
        print(
            "Supporting: "
            f"{len(mapping.get('supporting_evidence', []))} | "
            "Partially supporting: "
            f"{len(mapping.get('partially_supporting_evidence', []))} | "
            "Contradicting: "
            f"{len(mapping.get('contradicting_evidence', []))} | "
            "Uncertain contradictions: "
            f"{len(mapping.get('uncertain_contradicting_evidence', []))}"
        )
        print(f"Corroboration: {mapping.get('corroboration_status')}")
        print(
            "Synthesis evidence IDs: " f"{', '.join(mapping['synthesis_evidence_ids'])}"
        )

    for description, passed in mapping_checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {description}")

    if not all(mapping_checks.values()):
        raise SystemExit("\nCLAIM MAPPING CHECKS FAILED.")

    with MAPPINGS_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            mappings,
            file,
            indent=4,
            ensure_ascii=False,
        )

    status_counts = Counter(item.get("support_status", "unknown") for item in mappings)

    print(f"\nClaim mappings saved to: {MAPPINGS_PATH}")
    print("\nClaim status distribution:")
    for status, count in status_counts.items():
        print(f"  {status}: {count}")

    print("\nALL REAL-SOURCE CLAIM SYNTHESIS AND MAPPING CHECKS PASSED.")


if __name__ == "__main__":
    main()
