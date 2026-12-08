import json
from pathlib import Path
from src.agent.evidence_extractor import extract_evidence


def main():
    evaluation_file = Path("data/source_evaluation.json")

    if not evaluation_file.exists():
        raise FileNotFoundError(
            "Source evaluation file not found. " "Run test_source_evaluator.py first."
        )

    with evaluation_file.open("r", encoding="utf-8") as file:
        evaluated_sources = json.load(file)

    query = (
        "Research the role of MCP and security risks "
        "associated with autonomous AI agents."
    )

    print("\n========== EVIDENCE EXTRACTION ==========")

    evidence_records = extract_evidence(
        query=query,
        evaluated_sources=evaluated_sources,
    )

    if evidence_records:

        print(f"\nTotal evidence records: {len(evidence_records)}")

        for evidence in evidence_records:

            print(f"\nEvidence ID: {evidence['evidence_id']}")
            print(f"Source ID: {evidence['source_id']}")
            print(f"Source: {evidence['source_title']}")
            print(f"Statement: {evidence['statement']}")
            print(f"Evidence Type: {evidence['evidence_type']}")
            print(f"Supporting Text: {evidence['supporting_text']}")
            print(f"Source URL: {evidence['source_url']}")
            print(f"Verification: {evidence['verification_status']}")
            print(f"Verification Reason: {evidence['verification_reason']}")

            print("-" * 60)

    else:

        print("No valid evidence was extracted.")

    output_file = Path("data/evidence.json")

    with output_file.open("w", encoding="utf-8") as file:

        json.dump(
            evidence_records,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(f"\nEvidence saved to {output_file}")


if __name__ == "__main__":
    main()
