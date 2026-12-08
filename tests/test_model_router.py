from types import SimpleNamespace
import pytest

from src.llm import model_router


def test_empty_openrouter_content_reports_finish_reason_and_refusal(monkeypatch):
    # Patch the provider exception boundary so the test does not need to
    # construct an SDK-specific HTTP error object.
    monkeypatch.setattr(model_router, "GroqAPIStatusError", Exception)
    monkeypatch.setattr(model_router, "should_use_fallback", lambda error: True)

    # Bypass the primary provider and exercise the fallback response validation.
    class FakeGroq:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    raise RuntimeError("simulated Groq TPM limit")

    class FakeOpenRouter:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    message = SimpleNamespace(content=None, tool_calls=None, refusal=None)
                    choice = SimpleNamespace(message=message, finish_reason="length")
                    return SimpleNamespace(choices=[choice], usage=None)

    monkeypatch.setattr(model_router, "groq_client", FakeGroq())
    monkeypatch.setattr(model_router, "openrouter_client", FakeOpenRouter())

    with pytest.raises(RuntimeError) as exc:
        model_router.chat_completion(messages=[{"role": "user", "content": "test"}])

    message = str(exc.value)
    assert "OpenRouter returned empty content" in message
    assert "Finish reason: 'length'" in message
    assert "Ellipsis" not in message


def test_openrouter_provider_exception_is_preserved(monkeypatch):
    monkeypatch.setattr(model_router, "GroqAPIConnectionError", Exception)
    monkeypatch.setattr(model_router, "should_use_fallback", lambda error: True)

    class FakeGroq:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    raise RuntimeError("simulated Groq connection failure")

    class FakeOpenRouter:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    raise ValueError("provider rejected request")

    monkeypatch.setattr(model_router, "groq_client", FakeGroq())
    monkeypatch.setattr(model_router, "openrouter_client", FakeOpenRouter())

    with pytest.raises(RuntimeError) as exc:
        model_router.chat_completion(messages=[{"role": "user", "content": "test"}])

    assert "ValueError: provider rejected request" in str(exc.value)


def test_usage_estimate_never_blocks_a_request(monkeypatch):
    model_router.reset_usage()

    class FakeGroq:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    message = SimpleNamespace(content="ok", tool_calls=None)
                    choice = SimpleNamespace(message=message, finish_reason="stop")
                    return SimpleNamespace(choices=[choice], usage=None)

    monkeypatch.setattr(model_router, "groq_client", FakeGroq())
    monkeypatch.setattr(model_router, "_estimate_request_tokens", lambda _kwargs: 10**9)

    response = model_router.chat_completion(
        messages=[{"role": "user", "content": "test"}],
        max_tokens=10,
    )
    assert response.choices[0].message.content == "ok"
    assert model_router.usage_stats["total_calls"] == 1
    assert model_router.usage_stats["estimated_tokens_used"] == 10**9
