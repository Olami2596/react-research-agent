
from main import (
    create_research_plan,
    collect_sources,
    select_sources_for_evidence,
)
from src.agent.source_evaluator import evaluate_sources


QUESTION = (
    "How is artificial intelligence being used in healthcare, "
    "and what benefits and challenges does it create?"
)


def main():
    print("=" * 70)
    print("PIPELINE SOURCE INTEGRATION TEST")
    print("=" * 70)

    # 1. Generate research plan
    topics = create_research_plan(QUESTION)

    print(f"\nResearch topics: {len(topics)}")

    # 2. Collect real Tavily sources
    sources = collect_sources(topics)

    if not sources:
        raise RuntimeError("No sources collected.")

    print(f"\nSources collected: {len(sources)}")

    # 3. Evaluate sources
    evaluated = evaluate_sources(
        query=QUESTION,
        sources=sources,
    )

    if not evaluated:
        raise RuntimeError("No sources evaluated.")

    print(f"\nSources evaluated: {len(evaluated)}")

    # 4. Select sources
    selected = select_sources_for_evidence(
        evaluated_sources=evaluated,
        topics=topics,
    )

    if not selected:
        raise RuntimeError("No sources selected.")

    # Save selected sources for the next integration test.
    from pathlib import Path
    import json

    output_dir = Path("data/outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "selected_sources.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            selected,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(f"\nSelected sources saved to: {output_path}")

    # 5. Verify content preservation
    print("\n========== INTEGRATION CHECKS ==========")

    checks = {
        "Sources collected": len(sources) > 0,
        "Sources evaluated": len(evaluated) > 0,
        "Sources selected": len(selected) > 0,
        "Every selected source has content": all(
            isinstance(s.get("content"), str) and bool(s["content"].strip())
            for s in selected
        ),
        "Every selected source has a source ID": all(
            s.get("source_id") for s in selected
        ),
        "Every selected source retains topic metadata": all(
            s.get("topic_name") and s.get("topic_id")
            for s in selected
        ),
        "Every selected source has at most 5000 characters": all(
            len(s.get("content", "")) <= 5000
            for s in selected
        ),
    }

    for description, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {description}")

    print("\nSelected source content lengths:")

    for source in selected:
        print(
            f"{source['source_id']} | "
            f"{source['topic_name']} | "
            f"{len(source['content'])} characters | "
            f"{source['title']}"
        )

    if not all(checks.values()):
        raise SystemExit("\nINTEGRATION TEST FAILED.")

    print("\nALL SOURCE INTEGRATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
