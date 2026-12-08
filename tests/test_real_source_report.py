import json
from pathlib import Path
from collections import OrderedDict

from main import generate_final_report

OUTPUT_DIR = Path("data/outputs")
SELECTED_SOURCES_PATH = OUTPUT_DIR / "selected_sources.json"
MAPPINGS_PATH = OUTPUT_DIR / "real_source_claim_mappings.json"
REPORT_PATH = OUTPUT_DIR / "real_source_final_report.md"

RESEARCH_QUESTION = (
    "How is artificial intelligence being used in healthcare, particularly "
    "in clinical diagnostics, drug discovery, healthcare delivery, and the "
    "ethical and practical challenges of implementation?"
)


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}\n"
            "Run the earlier source-integration and claim-mapping tests first."
        )
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def reconstruct_topics(selected_sources: list[dict]) -> list[dict]:
    """Rebuild unique topic records from the topic metadata on selected sources."""
    topics = OrderedDict()

    for source in selected_sources:
        topic_id = source.get("topic_id")
        topic_name = source.get("topic_name") or source.get("research_topic")

        if not topic_name:
            continue

        key = topic_id or topic_name
        if key not in topics:
            topics[key] = {
                "topic_id": topic_id,
                "topic_name": topic_name,
                "research_topic": source.get("research_topic") or topic_name,
            }

    return list(topics.values())


def main():
    print("=" * 72)
    print("REAL-SOURCE FINAL REPORT GENERATION TEST")
    print("=" * 72)

    selected_sources = load_json(SELECTED_SOURCES_PATH)
    claim_mappings = load_json(MAPPINGS_PATH)

    if not isinstance(selected_sources, list):
        raise TypeError("selected_sources.json must contain a JSON list.")
    if not isinstance(claim_mappings, list):
        raise TypeError("real_source_claim_mappings.json must contain a JSON list.")
    if not claim_mappings:
        raise ValueError("No claim mappings were loaded.")

    topics = reconstruct_topics(selected_sources)

    print(f"Selected sources loaded: {len(selected_sources)}")
    print(f"Research topics reconstructed: {len(topics)}")
    print(f"Claim mappings loaded: {len(claim_mappings)}")

    if not topics:
        raise ValueError(
            "No topic metadata could be reconstructed from selected_sources.json."
        )

    print("\nGenerating the final report...")
    report = generate_final_report(
        RESEARCH_QUESTION,
        topics,
        claim_mappings,
    )

    if not isinstance(report, str) or not report.strip():
        raise AssertionError("Report generation returned an empty or invalid result.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report.strip() + "\n", encoding="utf-8")

    # Informational URL coverage check. This is not a strict citation validator;
    # rigorous citation validation belongs to the next validation batch.
    source_urls = {
        source.get("url")
        for source in selected_sources
        if isinstance(source.get("url"), str) and source["url"].strip()
    }
    urls_present = sum(1 for url in source_urls if url in report)

    print("\n" + "=" * 72)
    print("REPORT GENERATION CHECKS")
    print("=" * 72)
    print(f"Non-empty report: {'PASS' if report.strip() else 'FAIL'}")
    print(f"Report length: {len(report)} characters")
    print(f"Report word count: {len(report.split())}")
    print(f"Selected source URLs: {len(source_urls)}")
    print(f"Exact source URLs appearing in report: {urls_present}")
    print(f"Report saved to: {REPORT_PATH}")
    print("\n--- GENERATED REPORT ---\n")
    print(report)

    print("\n" + "=" * 72)
    print("BASIC REPORT GENERATION TEST: PASSED")
    print("Note: URL coverage is informational, not a citation-validity verdict.")
    print("=" * 72)


if __name__ == "__main__":
    main()
