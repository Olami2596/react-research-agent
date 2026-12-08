import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.agent import react_agent


def tool_call(call_id="call_1", name="search_web", arguments=None):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(
            name=name,
            arguments=arguments or json.dumps({"query": "AI in healthcare"}),
        ),
    )


def response(message):
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_tool_call_then_final_answer():
    first = response(SimpleNamespace(content=None, tool_calls=[tool_call()]))
    second = response(SimpleNamespace(content="AI is being used in diagnosis and workflow support.", tool_calls=None))

    with patch.object(react_agent, "chat_completion", side_effect=[first, second]) as llm, \
         patch.object(react_agent, "search_web", return_value={
             "query": "AI in healthcare",
             "search_depth": "advanced",
             "results": [{"title": "Study", "url": "https://example.com", "content": "Evidence"}],
         }) as search:
        answer = react_agent.run_research_agent("How is AI used in healthcare?")

    assert "diagnosis" in answer
    search.assert_called_once_with("AI in healthcare")
    assert llm.call_count == 2
    tool_messages = [m for m in llm.call_args_list[1].kwargs["messages"] if m["role"] == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "call_1"


def test_returns_direct_answer_without_search():
    with patch.object(
        react_agent, "chat_completion",
        return_value=response(SimpleNamespace(content="Direct answer.", tool_calls=None)),
    ) as llm, patch.object(react_agent, "search_web") as search:
        answer = react_agent.run_research_agent("What is RAG?")

    assert answer == "Direct answer."
    search.assert_not_called()
    assert llm.call_count == 1


def test_synthesizes_after_tool_iteration_limit():
    tool_response = response(SimpleNamespace(content=None, tool_calls=[tool_call()]))
    final_response = response(SimpleNamespace(content="Synthesis from the collected evidence.", tool_calls=None))

    with patch.object(react_agent, "chat_completion", side_effect=[tool_response, final_response]) as llm, \
         patch.object(react_agent, "search_web", return_value={"query": "AI in healthcare", "results": []}):
        answer = react_agent.run_research_agent("Research AI in healthcare", max_iterations=1)

    assert answer.startswith("Synthesis")
    assert llm.call_count == 2
    final_call = llm.call_args_list[1]
    assert "tools" not in final_call.kwargs
    assert "tool_choice" not in final_call.kwargs


def test_invalid_json_tool_arguments_are_reported_to_model():
    bad_call = tool_call(arguments="{not-json")
    first = response(SimpleNamespace(content=None, tool_calls=[bad_call]))
    second = response(SimpleNamespace(content="The search request was invalid, so I cannot cite search findings.", tool_calls=None))

    with patch.object(react_agent, "chat_completion", side_effect=[first, second]) as llm, \
         patch.object(react_agent, "search_web") as search:
        answer = react_agent.run_research_agent("Find evidence")

    assert "invalid" in answer
    search.assert_not_called()
    tool_message = [m for m in llm.call_args_list[1].kwargs["messages"] if m["role"] == "tool"][0]
    assert "valid JSON" in json.loads(tool_message["content"])["error"]


def test_unknown_tool_is_not_executed():
    unknown = tool_call(name="delete_everything")
    result = react_agent._run_tool(unknown)
    assert "Unsupported tool" in result["result"]["error"]


@pytest.mark.parametrize("question,iterations", [("", 5), ("hello", 0), ("hello", -1)])
def test_invalid_inputs(question, iterations):
    with pytest.raises(ValueError):
        react_agent.run_research_agent(question, max_iterations=iterations)



def test_return_trace_exposes_successful_search_observations():
    first = response(SimpleNamespace(content=None, tool_calls=[tool_call()]))
    second = response(SimpleNamespace(content="Search complete.", tool_calls=None))
    search_payload = {
        "query": "AI in healthcare",
        "search_depth": "advanced",
        "results": [{"title": "Study", "url": "https://example.com", "content": "Evidence"}],
    }

    with patch.object(react_agent, "chat_completion", side_effect=[first, second]), \
         patch.object(react_agent, "search_web", return_value=search_payload):
        result = react_agent.run_research_agent(
            "Research AI in healthcare",
            return_trace=True,
        )

    assert result["answer"] == "Search complete."
    assert len(result["search_results"]) == 1
    assert result["search_results"][0]["query"] == "AI in healthcare"


def test_return_trace_keeps_failed_search_out_of_source_results():
    first = response(SimpleNamespace(content=None, tool_calls=[tool_call()]))
    second = response(SimpleNamespace(content="Search failed.", tool_calls=None))

    with patch.object(react_agent, "chat_completion", side_effect=[first, second]), \
         patch.object(react_agent, "search_web", return_value=None):
        result = react_agent.run_research_agent(
            "Research AI in healthcare",
            return_trace=True,
        )

    assert result["search_results"] == []
