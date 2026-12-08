import json
from datetime import datetime

from src.pipeline.common import *
from src.llm.model_router import chat_completion
from src.tools.web_search import search_web

MAX_TOPICS = 5
MIN_TOPICS = 3
RESULTS_PER_TOPIC = 5
MAX_SEARCH_CONTENT_CHARS = 3500
MAX_SOURCES_PER_TOPIC_FOR_EVIDENCE = 2
MAX_PLANNING_TOKENS = 1800

def create_research_plan(question: str) -> list[dict]:
    """
    Convert a research question into focused research topics
    and independent search queries.
    """

    system_prompt = """
You are an expert research strategist and research planner.

Your job is to investigate a subject that the user may know
little or nothing about.

First understand the user's overall research question.
Then identify the most important areas that must be researched
to produce a useful, balanced and comprehensive answer.

Return a research plan as valid JSON.

Required format:

{
    "topics": [
        {
            "topic_id": "T01",
            "topic_name": "A short topic name",
            "description": "What this research area should investigate.",
            "search_query": "A focused web search query."
        }
    ]
}

RESEARCH PLANNING RULES:

1. Identify between 3 and 5 distinct research topics.
2. Do not simply rewrite the user's question several times.
3. Break broad subjects into meaningful research dimensions.
4. Include foundational concepts when the subject is unfamiliar
   or technically complex.
5. Include important recent developments when relevant.
6. Consider practical applications, benefits, limitations,
   risks, controversies and future implications where relevant.
7. Do not force irrelevant categories into every research plan.
8. Make every search query specific enough to produce useful
   search results.
9. Avoid overlapping topics and repetitive search queries.
10. Do not assume the user's question is about technology.
    Adapt the research structure to the actual subject.
11. If the user asks about a specific event, policy, product,
    person or organization, make the research plan appropriate
    to that subject.
12. Do not invent research findings or pretend that research
    has already been conducted.

Return JSON only.
"""

    current_date = datetime.now().date().isoformat()
    dated_system_prompt = (
        f"CURRENT DATE: {current_date}.\n"
        "For questions asking about recent, latest, current or emerging "
        "developments, prioritize evidence from the current year and the "
        "preceding 12-18 months where relevant. Include explicit date or "
        "year terms in search queries. Do not impose recency constraints "
        "on questions that are inherently historical or timeless.\n\n" + system_prompt
    )

    response = chat_completion(
        messages=[
            {"role": "system", "content": dated_system_prompt},
            {"role": "user", "content": question},
        ],
        temperature=0.2,
        max_tokens=MAX_PLANNING_TOKENS,
        response_format={"type": "json_object"},
    )

    plan_data = parse_json_response(response.choices[0].message.content)

    topics = plan_data.get("topics")

    if not isinstance(topics, list):
        raise ValueError("Research planner did not return a topics list.")

    validated_topics = []

    for topic in topics[:MAX_TOPICS]:

        if not isinstance(topic, dict):
            continue

        topic_name = clean_text(topic.get("topic_name"), 150)

        description = clean_text(topic.get("description"), 500)

        search_query = clean_text(topic.get("search_query"), 500)

        if not all([topic_name, description, search_query]):
            continue

        validated_topics.append(
            {
                "topic_id": f"T{len(validated_topics) + 1:02d}",
                "topic_name": topic_name,
                "description": description,
                "search_query": search_query,
            }
        )

    if len(validated_topics) < MIN_TOPICS:
        raise ValueError(
            f"Research planner returned only "
            f"{len(validated_topics)} valid topics. "
            f"At least {MIN_TOPICS} are required."
        )

    return validated_topics

def collect_sources(topics: list[dict]) -> list[dict]:
    """Run one direct Tavily search per topic; avoid extra LLM tool-call overhead."""
    all_sources = []
    seen_urls = set()
    successful_queries = set()

    for topic in topics:
        topic_name = topic["topic_name"]
        planned_query = topic["search_query"]
        print(f"\nSearching: {topic_name} | {planned_query}")
        try:
            result = search_web(query=planned_query)
        except Exception as error:
            print(f"Search failed for {topic_name}; continuing: {error}")
            continue

        if not isinstance(result, dict):
            print(f"No usable search response for {topic_name}.")
            continue

        results = result.get("results", [])
        if not isinstance(results, list):
            continue

        added = 0
        for item in results[:RESULTS_PER_TOPIC]:
            if not isinstance(item, dict):
                continue
            title = clean_text(item.get("title"), 200)
            url = clean_text(item.get("url"), 800)
            content = clean_text(
                item.get("content") or item.get("snippet") or item.get("description"),
                MAX_SEARCH_CONTENT_CHARS,
            )
            if not title or not url or not content:
                continue

            normalized = normalize_url(url)
            if not normalized or normalized in seen_urls:
                continue

            seen_urls.add(normalized)
            all_sources.append({
                "title": title,
                "url": url,
                "content": content,
                "score": item.get("score"),
                "research_topic": planned_query,
                "search_query": clean_text(result.get("query"), 300) or planned_query,
                "topic_name": topic_name,
                "topic_id": topic["topic_id"],
                "domain": get_source_domain(url),
            })
            added += 1

        if added:
            successful_queries.add(planned_query)
        print(f"Sources collected: {added}")

    print(f"\nTotal unique sources: {len(all_sources)}")
    print(f"Distinct queries returning results: {len(successful_queries)}")
    print("Search strategy: direct Tavily search (no ReAct LLM calls)")
    return all_sources

def select_sources_for_evidence(
    evaluated_sources: list[dict],
    topics: list[dict],
) -> list[dict]:
    """Select at most two sources per topic, prioritizing evaluated quality."""
    quality_rank = {"strong": 3, "moderate": 2, "weak": 1, "insufficient": 0}
    suitability_rank = {"high": 3, "medium": 2, "low": 1}

    selected = []
    for topic in topics:
        candidates = [
            source for source in evaluated_sources
            if (
                isinstance(source, dict)
                and source.get("evaluation_status") == "evaluated"
                and (
                    source.get("topic_id") == topic.get("topic_id")
                    or source.get("topic_name") == topic.get("topic_name")
                )
            )
        ]
        candidates.sort(
            key=lambda source: (
                source.get("evaluation_status") == "evaluated",
                quality_rank.get(str(source.get("evidence_quality", "insufficient")).lower(), 0),
                suitability_rank.get(str(source.get("suitability", "low")).lower(), 0),
                source.get("relevance_score", 0) if isinstance(source.get("relevance_score"), (int, float)) else 0,
                source.get("score", 0) if isinstance(source.get("score"), (int, float)) else 0,
            ),
            reverse=True,
        )
        chosen = []
        domains = set()
        for source in candidates:
            domain = get_source_domain(source.get("url", ""))
            if domain and domain in domains:
                continue
            chosen.append(source)
            if domain:
                domains.add(domain)
            if len(chosen) >= MAX_SOURCES_PER_TOPIC_FOR_EVIDENCE:
                break
        # If sources share a domain, fill remaining slots rather than dropping coverage.
        if len(chosen) < MAX_SOURCES_PER_TOPIC_FOR_EVIDENCE:
            chosen_ids = {item.get("source_id") for item in chosen}
            for source in candidates:
                if source.get("source_id") in chosen_ids:
                    continue
                chosen.append(source)
                if len(chosen) >= MAX_SOURCES_PER_TOPIC_FOR_EVIDENCE:
                    break
        selected.extend(chosen)
        print(
            f"{topic['topic_name']}: {len(chosen)} evaluated source(s) selected "
            f"(unevaluated sources excluded)."
        )
    return selected

def enrich_evidence_metadata(
    evidence_records: list[dict],
    selected_sources: list[dict],
) -> list[dict]:
    """
    Restore topic and source-evaluation metadata to evidence.

    Evidence extraction may return only a subset of the original
    source metadata. This function reconnects each evidence record
    to its evaluated source using source_id.
    """

    source_registry = {}

    for source in selected_sources:

        source_id = source.get("source_id")

        if source_id:
            source_registry[source_id] = source

    enriched_records = []

    for evidence in evidence_records:

        if not isinstance(evidence, dict):
            continue

        record = evidence.copy()

        source = source_registry.get(
            record.get("source_id"),
            {},
        )

        record["topic_name"] = source.get("topic_name")
        record["topic_id"] = source.get("topic_id")
        record["research_topic"] = source.get("research_topic")

        record["source_domain"] = get_source_domain(
            record.get("source_url") or source.get("url", "")
        )

        record["source_suitability"] = source.get("suitability")

        record["source_evidence_quality"] = source.get("evidence_quality")

        record["source_relevance_score"] = source.get("relevance_score")

        enriched_records.append(record)

    return enriched_records
