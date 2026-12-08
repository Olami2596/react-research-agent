"""Central LLM router with provider fallback and non-blocking usage telemetry.

There is intentionally no global run-token budget. Request-level max_tokens
limits remain on individual stages, while actual usage is recorded for review.
"""
import math
import os

from dotenv import load_dotenv
from groq import (
    Groq,
    APIStatusError as GroqAPIStatusError,
    APIConnectionError as GroqAPIConnectionError,
)
from openai import OpenAI

load_dotenv()

GROQ_MODEL = "openai/gpt-oss-120b"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"

_groq_disabled_reason = None

groq_key = os.getenv("GROQ_API_KEY")
openrouter_key = os.getenv("OPENROUTER_API_KEY")

if not groq_key:
    raise ValueError("GROQ_API_KEY is missing.")

groq_client = Groq(api_key=groq_key)
openrouter_client = (
    OpenAI(
        api_key=openrouter_key,
        base_url="https://openrouter.ai/api/v1",
        default_headers={"X-Title": "ReAct Research Agent"},
    )
    if openrouter_key
    else None
)

usage_stats = {
    "total_calls": 0,
    "groq_calls": 0,
    "openrouter_calls": 0,
    "groq_attempts": 0,
    "openrouter_attempts": 0,
    "fallback_events": 0,
    "failed_calls": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0,
    # Informational estimate only. It never blocks a request.
    "estimated_tokens_used": 0,
}


def _estimate_request_tokens(kwargs):
    """Approximate prompt + requested completion size for diagnostics only."""
    prompt_chars = 0
    for message in kwargs.get("messages", []) or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content", "")
        if isinstance(content, str):
            prompt_chars += len(content)
        elif content is not None:
            prompt_chars += len(str(content))
    prompt_estimate = math.ceil(prompt_chars / 3)
    completion_estimate = int(kwargs.get("max_tokens", 1000) or 1000)
    return prompt_estimate + completion_estimate


def record_usage(response, provider):
    usage_stats["total_calls"] += 1
    usage_stats[f"{provider}_calls"] += 1
    usage = getattr(response, "usage", None)
    if usage:
        prompt = getattr(usage, "prompt_tokens", 0) or 0
        completion = getattr(usage, "completion_tokens", 0) or 0
        usage_stats["prompt_tokens"] += prompt
        usage_stats["completion_tokens"] += completion
        usage_stats["total_tokens"] += prompt + completion


def reset_usage():
    """Reset counters and provider circuit-breaker at the start of each run."""
    global _groq_disabled_reason
    for key in usage_stats:
        usage_stats[key] = 0
    _groq_disabled_reason = None


def print_usage():
    print("\n========== API USAGE SUMMARY ==========")
    print(f"Total successful calls: {usage_stats['total_calls']}")
    print("\nProvider attempts:")
    print(f"Groq attempts: {usage_stats['groq_attempts']}")
    print(f"OpenRouter attempts: {usage_stats['openrouter_attempts']}")
    print("\nSuccessful calls:")
    print(f"Groq: {usage_stats['groq_calls']}")
    print(f"OpenRouter: {usage_stats['openrouter_calls']}")
    print(f"\nFallback events: {usage_stats['fallback_events']}")
    print(f"Failed calls: {usage_stats['failed_calls']}")
    print("\nProvider-reported token usage:")
    print(f"Prompt tokens: {usage_stats['prompt_tokens']:,}")
    print(f"Completion tokens: {usage_stats['completion_tokens']:,}")
    print(f"Total tokens: {usage_stats['total_tokens']:,}")
    print(
        "Estimated tokens for successful requests "
        f"(informational only): {usage_stats['estimated_tokens_used']:,}"
    )
    print("Global run-token limit: disabled")
    print("=======================================")


def should_use_fallback(error):
    if isinstance(error, GroqAPIConnectionError):
        return True
    if isinstance(error, GroqAPIStatusError):
        status = getattr(error, "status_code", 0)
        message = str(error).lower()
        if status in (408, 429) or status >= 500:
            return True
        if status == 413 and (
            "tokens per minute" in message or "rate_limit_exceeded" in message
        ):
            return True
    return False


def _is_daily_quota_error(error):
    message = str(error).lower()
    return getattr(error, "status_code", None) == 429 and any(
        term in message
        for term in ("per day", "daily", "tokens per day", "tpd", "limit reached")
    )


def chat_completion(**kwargs):
    """Call Groq first, then OpenRouter when Groq is unavailable.

    Usage estimates are telemetry only; this function never blocks a request
    based on cumulative token consumption.
    """
    global _groq_disabled_reason
    kwargs.pop("model", None)
    estimated_request = _estimate_request_tokens(kwargs)

    if _groq_disabled_reason is None:
        try:
            print(f"[LLM] Using Groq: {GROQ_MODEL}")
            usage_stats["groq_attempts"] += 1
            response = groq_client.chat.completions.create(
                model=GROQ_MODEL, **kwargs
            )
            print("[LLM] Groq request successful.")
            record_usage(response, "groq")
            usage_stats["estimated_tokens_used"] += estimated_request
            return response
        except (GroqAPIStatusError, GroqAPIConnectionError) as error:
            if not should_use_fallback(error):
                usage_stats["failed_calls"] += 1
                raise
            if _is_daily_quota_error(error):
                _groq_disabled_reason = str(error)
                print(
                    "[LLM] Groq daily quota exhausted; using OpenRouter "
                    "for the remainder of this run."
                )
            else:
                print(f"[LLM] Groq unavailable; trying OpenRouter: {error}")
    else:
        print("[LLM] Groq bypassed after known quota exhaustion.")

    if openrouter_client is None:
        usage_stats["failed_calls"] += 1
        raise RuntimeError(
            "Groq is unavailable and OPENROUTER_API_KEY is not configured."
        )

    fallback_kwargs = dict(kwargs)
    # OpenRouter's OpenAI-compatible endpoint may not support Groq's
    # response_format extension consistently. Prompts still request JSON.
    fallback_kwargs.pop("response_format", None)

    try:
        print(f"[LLM] Using OpenRouter: {OPENROUTER_MODEL}")
        usage_stats["fallback_events"] += 1
        usage_stats["openrouter_attempts"] += 1
        response = openrouter_client.chat.completions.create(
            model=OPENROUTER_MODEL, **fallback_kwargs
        )
        if not getattr(response, "choices", None):
            raise RuntimeError("OpenRouter returned no response choices.")

        choice = response.choices[0]
        message = choice.message
        content = getattr(message, "content", None)
        tool_calls = getattr(message, "tool_calls", None)
        if not (isinstance(content, str) and content.strip()) and not tool_calls:
            raise RuntimeError(
                "OpenRouter returned empty content. "
                f"Finish reason: {getattr(choice, 'finish_reason', None)!r}. "
                f"Refusal: {getattr(message, 'refusal', None)!r}."
            )

        print("[LLM] OpenRouter request successful.")
        record_usage(response, "openrouter")
        usage_stats["estimated_tokens_used"] += estimated_request
        return response
    except Exception as error:
        usage_stats["failed_calls"] += 1
        raise RuntimeError(
            f"OpenRouter request failed: {type(error).__name__}: {error}"
        ) from error
