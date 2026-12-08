"""Tavily web search with a cached client and bounded source payloads."""
import os
from functools import lru_cache

from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

MAX_RESULTS = 5
MAX_CONTENT_CHARS = 4500


@lru_cache(maxsize=1)
def _get_client(api_key: str):
    """Create the Tavily client once per process rather than once per query."""
    return TavilyClient(api_key=api_key)


def search_web(query: str) -> dict | None:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty.")

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("TAVILY_API_KEY is missing.")

    client = _get_client(api_key)
    try:
        response = client.search(
            query=query.strip(),
            search_depth="advanced",
            max_results=MAX_RESULTS,
            include_raw_content="text",
            include_answer=False,
        )
    except TypeError:
        # Compatibility with older Tavily SDK versions.
        response = client.search(query=query.strip(), max_results=MAX_RESULTS)

    formatted = []
    for item in response.get("results", []) or []:
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        content = item.get("raw_content") or item.get("content")
        if not isinstance(url, str) or not url.strip():
            continue
        if not isinstance(content, str) or not content.strip():
            continue
        formatted.append({
            "title": item.get("title") or "",
            "url": url.strip(),
            "content": content.strip()[:MAX_CONTENT_CHARS],
            "score": item.get("score"),
        })

    return {
        "query": query.strip(),
        "search_depth": "advanced",
        "results": formatted,
    }
