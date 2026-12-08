import json
from pathlib import Path
from src.agent.claim_mapper import map_claims


def main():
    evidence_file = Path("data/evidence.json")

    if not evidence_file.exists():
        raise FileNotFoundError(
            "Evidence file not found. " "Run test_evidence_extractor.py first."
        )

    with evidence_file.open("r", encoding="utf-8") as file:
        evidence_records = json.load(file)

    query = (
        "Research the role of MCP and security risks "
        "associated with autonomous AI agents."
    )

    claims = [
        (
            "MCP is an open protocol that standardizes "
            "how applications provide context to LLMs."
        ),
        (
            "The supplied security research investigates "
            "vulnerabilities in autonomous AI agent architectures."
        ),
        ("MCP guarantees secure connections with external tools."),
        (
            "OWASP provides security guidance for applications "
            "incorporating artificial intelligence."
        ),
    ]

    print("\n========== CLAIM-TO-SOURCE MAPPING ==========")

    mappings = map_claims(
        query=query,
        claims=claims,
        evidence_records=evidence_records,
    )

    for mapping in mappings:

        print(f"\nClaim ID: {mapping['claim_id']}")
        print(f"Claim: {mapping['claim']}")
        print(f"Status: {mapping['support_status']}")

        print("\nSupporting Evidence:")

        for evidence in mapping["supporting_evidence"]:

            print(f"  Evidence ID: {evidence['evidence_id']}")
            print(f"  Source ID: {evidence['source_id']}")
            print(f"  URL: {evidence['source_url']}")

        print("\nPartially Supporting Evidence:")

        for evidence in mapping["partially_supporting_evidence"]:

            print(f"  Evidence ID: {evidence['evidence_id']}")
            print(f"  URL: {evidence['source_url']}")

        print("\nContradicting Evidence:")

        for evidence in mapping["contradicting_evidence"]:

            print(f"  Evidence ID: {evidence['evidence_id']}")
            print(f"  URL: {evidence['source_url']}")

        print(f"\nReasoning: {mapping['reasoning']}")

        print("-" * 60)

    output_file = Path("data/claim_mapping.json")

    with output_file.open("w", encoding="utf-8") as file:

        json.dump(
            mappings,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(f"\nClaim mappings saved to {output_file}")

    print("\n========== MAPPING SUMMARY ==========")

    for status in (
        "supported",
        "partially_supported",
        "contradicted",
        "unsupported",
    ):

        count = sum(1 for item in mappings if item["support_status"] == status)

        print(f"{status}: {count}")


if __name__ == "__main__":
    main()
