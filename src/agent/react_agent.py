"""A small, standalone ReAct research agent.

The agent reuses the project's central LLM router and Tavily search tool.
`max_iterations` limits tool-use rounds; a final synthesis call is made with
no tools supplied, so providers cannot accidentally emit another tool call.
"""

from __future__ import annotations

import json
from typing import Any

from src.llm.model_router import chat_completion
from src.tools.web_search import search_web

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_web",
        "description": (
            "Search the web for current information relevant to the research "
            "question. Use focused queries. The only accepted argument is "
            "query, a non-empty string."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A focused web search query.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}

TOOLS = [SEARCH_TOOL]

# This agent has exactly one permitted tool. Force that function explicitly
# instead of letting the model choose a tool name from free-form generation.
SEARCH_TOOL_CHOICE = {
    "type": "function",
    "function": {"name": "search_web"},
}

DEFAULT_SYSTEM_PROMPT = """You are a careful research assistant using a ReAct process.
You have exactly one available tool: search_web.
When calling it, use exactly this JSON argument object: {"query": "your search query"}.
Do not add search_depth, cursor, id, or any other arguments. Do not call any
other tool. Use focused queries and search only when external evidence is
needed. Do not invent search results, sources, quotations, URLs, or facts.
Distinguish what the evidence supports from uncertainty. Once you have enough
evidence, provide a clear answer with source titles and URLs from the tool
observations. If a search fails, say so or try a revised query; never pretend
it succeeded."""

TOOL_RETRY_INSTRUCTION = (
    "Your previous tool request could not be processed. Retry using only the "
    "available search_web tool. Its arguments must be exactly one JSON object "
    'with one key: {"query": "a focused search query"}. Do not include '
    "search_depth, cursor, id, or any other keys. Do not call other tools."
)


class ReactAgentError(RuntimeError):
    """Raised when the LLM returns an unusable response."""


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _message_content(message: Any) -> str:
    content = _get(message, "content")
    if isinstance(content, str):
        return content.strip()
    if content is None:
        return ""
    return str(content).strip()


def _extract_tool_calls(message: Any) -> list[Any]:
    calls = _get(message, "tool_calls", [])
    return list(calls or [])


def _tool_call_parts(call: Any, fallback_id: str = "") -> tuple[str, str, str]:
    call_id = _get(call, "id", "") or fallback_id
    function = _get(call, "function", {})
    name = _get(function, "name", "")
    arguments = _get(function, "arguments", "{}")
    if isinstance(arguments, dict):
        arguments = json.dumps(arguments, ensure_ascii=False)
    elif not isinstance(arguments, str):
        arguments = str(arguments)
    return str(call_id), str(name), arguments


def _compact_search_result(result: Any, max_chars: int = 5000) -> dict[str, Any]:
    """Bound tool observations before adding them to the model context."""
    if result is None:
        return {"error": "Web search returned no results (the search tool failed)."}
    if not isinstance(result, dict):
        return {"error": "Web search returned an unexpected result format."}

    compact: dict[str, Any] = {
        "query": result.get("query", ""),
        "search_depth": result.get("search_depth", ""),
        "results": [],
    }
    remaining = max_chars
    for item in result.get("results", []) or []:
        if not isinstance(item, dict) or remaining <= 0:
            continue
        title = str(item.get("title", ""))[:250]
        url = str(item.get("url", ""))[:1000]
        available_content = max(0, remaining - len(title) - len(url))
        if available_content <= 0:
            break
        entry = {
            "title": title,
            "url": url,
            "content": str(item.get("content", ""))[: min(900, available_content)],
            "score": item.get("score"),
        }
        size = len(title) + len(url) + len(entry["content"])
        remaining -= size
        compact["results"].append(entry)
    return compact


def _assistant_tool_message(
    message: Any, calls: list[Any], round_number: int
) -> dict[str, Any]:
    """Build an OpenAI-compatible assistant tool-call message."""
    normalized = []
    for index, call in enumerate(calls):
        call_id, name, arguments = _tool_call_parts(
            call, fallback_id=f"react_{round_number}_{index}"
        )
        normalized.append(
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        )
    content = _message_content(message)
    return {"role": "assistant", "content": content or None, "tool_calls": normalized}


def _run_tool(call: Any, fallback_id: str = "") -> dict[str, Any]:
    call_id, name, raw_arguments = _tool_call_parts(call, fallback_id=fallback_id)
    if name != "search_web":
        return {
            "tool_call_id": call_id,
            "result": {"error": f"Unsupported tool: {name}"},
        }

    try:
        arguments = json.loads(raw_arguments)
    except (TypeError, json.JSONDecodeError):
        return {
            "tool_call_id": call_id,
            "result": {"error": "Tool arguments were not valid JSON."},
        }

    if not isinstance(arguments, dict):
        return {
            "tool_call_id": call_id,
            "result": {"error": "Tool arguments must be a JSON object."},
        }

    # Reject extra keys rather than silently accepting a schema mismatch.
    if set(arguments) != {"query"}:
        return {
            "tool_call_id": call_id,
            "result": {
                "error": "Invalid arguments. Provide exactly one key: query (string)."
            },
        }

    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        return {
            "tool_call_id": call_id,
            "result": {"error": "A non-empty string query is required."},
        }
    query = query.strip()
    if len(query) > 500:
        return {
            "tool_call_id": call_id,
            "result": {"error": "Search query exceeds the 500-character limit."},
        }

    try:
        result = search_web(query)
        return {
            "tool_call_id": call_id,
            "result": _compact_search_result(result),
            "raw_result": result,
        }
    except Exception as exc:  # keep tool failures observable to the model
        return {
            "tool_call_id": call_id,
            "result": {"error": f"Search tool raised {type(exc).__name__}: {exc}"},
        }


def _is_tool_request_error(exc: Exception) -> bool:
    """Identify provider errors likely caused by malformed tool-call output."""
    message = str(exc).lower()
    markers = (
        "tool_use_failed",
        "tool call validation failed",
        "tool choice",
        "failed_generation",
        "parameters for tool",
        "invalid_request_error",
    )
    return any(marker in message for marker in markers)


def _request_tool_response(messages: list[dict[str, Any]], **kwargs: Any) -> Any:
    """Request a tool-capable response, retrying once on tool-format failures."""
    try:
        return chat_completion(messages=messages, tools=TOOLS, **kwargs)
    except Exception as first_error:
        if not _is_tool_request_error(first_error):
            raise
        retry_messages = messages + [
            {"role": "system", "content": TOOL_RETRY_INSTRUCTION}
        ]
        try:
            return chat_completion(messages=retry_messages, tools=TOOLS, **kwargs)
        except Exception as retry_error:
            raise ReactAgentError(
                "The model repeatedly produced an invalid tool request. "
                f"First error: {first_error}. Retry error: {retry_error}"
            ) from retry_error


def run_research_agent(
    question: str,
    *,
    max_iterations: int = 5,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    temperature: float = 0.2,
    max_tokens: int = 2500,
    return_trace: bool = False,
) -> str | dict[str, Any]:
    """Run the ReAct agent and optionally return its search observations."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if (
        not isinstance(max_iterations, int)
        or isinstance(max_iterations, bool)
        or max_iterations < 1
    ):
        raise ValueError("max_iterations must be an integer greater than zero")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question.strip()},
    ]
    search_trace: list[dict[str, Any]] = []
    tool_use_rounds = 0

    def finish(answer: str) -> str | dict[str, Any]:
        if not return_trace:
            return answer
        return {
            "answer": answer,
            "search_results": search_trace,
            "tool_use_rounds": tool_use_rounds,
        }

    for iteration in range(max_iterations):
        response = _request_tool_response(
            messages,
            tool_choice=SEARCH_TOOL_CHOICE,
            parallel_tool_calls=False,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        choices = _get(response, "choices", [])
        if not choices:
            raise ReactAgentError("The model returned no response choices.")

        message = _get(choices[0], "message")
        if message is None:
            raise ReactAgentError("The model response did not contain a message.")

        tool_calls = _extract_tool_calls(message)
        if not tool_calls:
            answer = _message_content(message)
            if not answer:
                raise ReactAgentError(
                    "The model returned neither an answer nor tool calls."
                )
            return finish(answer)

        tool_use_rounds += 1
        messages.append(_assistant_tool_message(message, tool_calls, tool_use_rounds))
        for index, call in enumerate(tool_calls):
            observation = _run_tool(
                call, fallback_id=f"react_{tool_use_rounds}_{index}"
            )
            observed_result = observation["result"]
            raw_observed_result = observation.get("raw_result", observed_result)
            if (
                isinstance(raw_observed_result, dict)
                and not raw_observed_result.get("error")
                and isinstance(raw_observed_result.get("results"), list)
            ):
                search_trace.append(raw_observed_result)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": observation["tool_call_id"],
                    "content": json.dumps(observation["result"], ensure_ascii=False),
                }
            )

    # IMPORTANT: Do not pass tools or tool_choice="none" here. Some providers
    # still emit tool calls when given both; omitting tools makes them impossible.
    messages.append(
        {
            "role": "system",
            "content": (
                "The web-search tool-use limit has been reached. Answer using "
                "only the observations already present in this conversation. "
                "Do not request tools or invent missing evidence. State any "
                "remaining uncertainty."
            ),
        }
    )
    final_response = chat_completion(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    final_choices = _get(final_response, "choices", [])
    if not final_choices:
        raise ReactAgentError("The model returned no final synthesis choice.")
    final_message = _get(final_choices[0], "message")
    answer = _message_content(final_message) if final_message is not None else ""
    if not answer:
        raise ReactAgentError("The model could not produce a final synthesis.")
    # Defensive check: with no tools supplied, a provider should not return calls.
    if _extract_tool_calls(final_message):
        raise ReactAgentError("The final synthesis unexpectedly contained tool calls.")
    return finish(answer)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the standalone ReAct agent.")
    parser.add_argument("question", help="Research question")
    parser.add_argument("--max-iterations", type=int, default=5)
    args = parser.parse_args()
    print(run_research_agent(args.question, max_iterations=args.max_iterations))
