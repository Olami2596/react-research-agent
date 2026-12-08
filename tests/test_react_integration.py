"""Search strategy tests: direct search is the low-cost default."""
from unittest.mock import patch
import main


def _topic():
    return {
        "topic_id": "T01",
        "topic_name": "Clinical applications",
        "description": "Investigate clinical AI applications",
        "search_query": "AI clinical applications",
    }


def test_direct_search_is_default_and_preserves_topic_metadata(monkeypatch):
    result = {"query": "AI clinical applications", "results": [{
        "title": "Clinical AI review",
        "url": "https://example.org/clinical-ai",
        "content": "Review of clinical AI applications.",
        "score": 0.91,
    }]}
    monkeypatch.delenv("USE_REACT_SEARCH", raising=False)
    with patch.object(main, "search_web", return_value=result) as search, \
         patch.object(main, "run_research_agent") as react:
        sources = main.collect_sources([_topic()])
    search.assert_called_once_with(query="AI clinical applications")
    react.assert_not_called()
    assert sources[0]["topic_id"] == "T01"
    assert sources[0]["topic_name"] == "Clinical applications"


def test_pipeline_keeps_react_disabled_even_if_legacy_flag_is_set(monkeypatch):
    # ReAct remains available as a separate component, but this low-cost
    # research pipeline always uses direct Tavily queries.
    monkeypatch.setenv("USE_REACT_SEARCH", "true")
    result = {"query": "AI clinical applications", "results": [{
        "title": "Clinical AI review",
        "url": "https://example.org/clinical-ai",
        "content": "Review of clinical AI applications.",
    }]}
    with (
        patch.object(main, "run_research_agent") as react,
        patch.object(main, "search_web", return_value=result) as direct,
    ):
        sources = main.collect_sources([_topic()])
    react.assert_not_called()
    direct.assert_called_once_with(query="AI clinical applications")
    assert sources[0]["search_query"] == "AI clinical applications"

def test_search_failure_for_one_topic_does_not_abort_other_topics():
    topics = [_topic(), {**_topic(), "topic_id": "T02", "topic_name": "Risks", "search_query": "AI risks"}]
    result = {"query": "AI risks", "results": [{
        "title": "AI risks", "url": "https://example.org/risks", "content": "Risk details"
    }]}
    with patch.object(main, "search_web", side_effect=[RuntimeError("temporary failure"), result]):
        sources = main.collect_sources(topics)
    assert len(sources) == 1
    assert sources[0]["topic_name"] == "Risks"
