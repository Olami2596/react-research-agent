import json
from types import SimpleNamespace
from unittest.mock import patch

from src.agent import react_agent


def _response(message):
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _tool_call():
    return SimpleNamespace(
        id="call_full_trace",
        type="function",
        function=SimpleNamespace(
            name="search_web",
            arguments=json.dumps({"query": "recent AI research"}),
        ),
    )


def test_react_limits_model_observation_but_preserves_full_search_trace():
    long_content = "evidence " * 2500
    raw_payload = {
        "query": "recent AI research",
        "results": [{
            "title": "Long source",
            "url": "https://example.org/research",
            "content": long_content,
            "score": 0.9,
        }],
    }
    tool_response = _response(SimpleNamespace(content=None, tool_calls=[_tool_call()]))
    final_response = _response(SimpleNamespace(content="Finished.", tool_calls=None))

    with patch.object(react_agent, "chat_completion", side_effect=[tool_response, final_response]) as llm, \
         patch.object(react_agent, "search_web", return_value=raw_payload):
        result = react_agent.run_research_agent(
            "Research recent AI", max_iterations=1, return_trace=True
        )

    assert result["search_results"][0]["results"][0]["content"] == long_content
    tool_message = next(
        item for item in llm.call_args_list[1].kwargs["messages"]
        if item["role"] == "tool"
    )
    compact_content = json.loads(tool_message["content"])["results"][0]["content"]
    assert len(compact_content) < len(long_content)
    assert len(compact_content) <= 900


def test_search_observation_budget_never_exceeds_configured_character_limit():
    payload = {
        "query": "budget test",
        "results": [
            {
                "title": f"Source {index}",
                "url": f"https://example.org/{index}",
                "content": "x" * 5000,
                "score": 0.8,
            }
            for index in range(10)
        ],
    }
    compact = react_agent._compact_search_result(payload, max_chars=5000)
    measured = sum(
        len(item["title"]) + len(item["url"]) + len(item["content"])
        for item in compact["results"]
    )
    assert measured <= 5000


def test_semantic_review_failure_is_not_reported_as_a_pass(monkeypatch):
    from src.agent import output_validator

    monkeypatch.setattr(
        output_validator,
        "validate_evidence_records",
        lambda *_: {"issues": [], "quotes_checked": 0},
    )
    monkeypatch.setattr(
        output_validator,
        "validate_claim_mappings",
        lambda *_: {"issues": [], "relationships_checked": 0},
    )
    monkeypatch.setattr(
        output_validator,
        "validate_report_citations",
        lambda *_: {"issues": [], "report_urls_found": 0, "missing_claim_citations": []},
    )

    def fail_review(**_kwargs):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(output_validator, "review_report_grounding", fail_review)
    result = output_validator.run_output_validation(
        question="Research question",
        report="Report text",
        selected_sources=[],
        evidence_records=[],
        claim_mappings=[],
        run_semantic_review=True,
    )

    assert result["overall_status"] == "incomplete_semantic_review"
    assert "provider unavailable" in result["semantic_review_error"]
