import json
from src.agent.source_evaluator import (
    extract_domain,
    classify_source,
    evaluate_sources,
)
from pathlib import Path


def main():
    sources = [
        {
            "title": "Model Context Protocol Documentation",
            "url": "https://modelcontextprotocol.io/docs",
            "content": (
                "MCP is an open protocol that standardizes "
                "how applications provide context to LLMs."
            ),
            "score": 0.98,
        },
        {
            "title": "AI Agent Security Research",
            "url": "https://arxiv.org/abs/example",
            "content": (
                "This research investigates security vulnerabilities "
                "in autonomous AI agent architectures."
            ),
            "score": 0.94,
        },
        {
            "title": "OWASP AI Security",
            "url": "https://owasp.org/",
            "content": (
                "Security guidance for applications incorporating "
                "artificial intelligence."
            ),
            "score": 0.91,
        },
        {
            "title": "Understanding AI Agents",
            "url": "https://medium.com/example",
            "content": (
                "An author's perspective on the development " "of autonomous AI agents."
            ),
            "score": 0.85,
        },
        {
            "title": "AI Discussion",
            "url": "https://reddit.com/r/artificial",
            "content": (
                "A discussion about recent developments " "in artificial intelligence."
            ),
            "score": 0.72,
        },
    ]

    print("\n========== DOMAIN CLASSIFICATION ==========")

    for source in sources:

        domain = extract_domain(source["url"])
        category = classify_source(domain)

        print(f"\nTitle: {source['title']}")
        print(f"Domain: {domain}")
        print(f"Category: {category}")

    print("\n========== SOURCE EVALUATION ==========")

    query = (
        "Research the role of MCP and security risks "
        "associated with autonomous AI agents."
    )

    evaluated_sources = evaluate_sources(
        query=query,
        sources=sources,
    )

    for source in evaluated_sources:

        print(f"\nSource ID: {source['source_id']}")
        print(f"Title: {source['title']}")
        print(f"Category: {source['category']}")
        print(f"Suitability: {source['suitability']}")
        print(f"Evidence Quality: {source['evidence_quality']}")
        print(f"Reasoning: {source['evaluation_reasoning']}")
        print(f"URL: {source['url']}")

        print("-" * 60)

    test_output_dir = Path("data/test")

    test_output_dir.mkdir(parents=True, exist_ok=True)

    test_output_path = test_output_dir / "source_evaluation_test.json"

    with test_output_path.open("w", encoding="utf-8") as file:
        json.dump(
            evaluated_sources,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(f"\nTest evaluation saved to {test_output_path}")


if __name__ == "__main__":
    main()
