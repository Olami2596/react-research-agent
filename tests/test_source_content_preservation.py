
from src.tools.web_search import search_web
from src.agent.source_evaluator import evaluate_sources


QUERY = (
    "Model Context Protocol official documentation "
    "architecture tools resources prompts"
)


def main():
    print("=" * 70)
    print("SOURCE CONTENT PRESERVATION TEST")
    print("=" * 70)

    # STEP 1: Retrieve sources from Tavily.
    print("\nSTEP 1: Tavily retrieval")

    search_response = search_web(QUERY)

    if not search_response or not search_response.get("results"):
        raise RuntimeError("Tavily returned no usable sources.")

    source = search_response["results"][0]

    original_content = source["content"]

    print(f"Title: {source['title']}")
    print(f"Original content length: {len(original_content)}")

    # STEP 2: Evaluate the source.
    print("\nSTEP 2: Source evaluation")

    evaluated_sources = evaluate_sources(
        query=QUERY,
        sources=[source],
    )

    if not evaluated_sources:
        raise RuntimeError("Source evaluation returned no results.")

    evaluated_source = evaluated_sources[0]
    evaluated_content = evaluated_source["content"]

    print(f"Evaluated content length: {len(evaluated_content)}")
    print(f"Source ID: {evaluated_source['source_id']}")

    # STEP 3: Verify content preservation.
    print("\nSTEP 3: Content preservation checks")

    expected_content = original_content[:5000]

    checks = {
        "Original content was retrieved": len(original_content) > 0,
        "Evaluated content is not empty": len(evaluated_content) > 0,
        "Content respects the 5000-character limit": (
            len(evaluated_content) <= 5000
        ),
        "Content matches the original retrieved text": (
            evaluated_content == expected_content
        ),
    }

    for description, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {description}")

    print("\nContent comparison:")
    print(f"Original: {len(original_content)} characters")
    print(f"Expected after truncation: {len(expected_content)} characters")
    print(f"Actually evaluated: {len(evaluated_content)} characters")

    if not all(checks.values()):
        raise SystemExit("\nCONTENT PRESERVATION TEST FAILED.")

    print("\nALL CONTENT PRESERVATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
