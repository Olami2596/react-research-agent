"""Shared, dependency-light helpers used throughout the research pipeline."""
import json
import re
from typing import Any
from urllib.parse import urlparse


def parse_json_response(content: str) -> dict:
    """Parse a JSON object from a model response, including fenced JSON."""
    if not isinstance(content, str) or not content.strip():
        raise ValueError("The model returned an empty response.")
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        # Some compatible providers prepend a short explanation. Recover only
        # a complete JSON object; never attempt to repair its contents.
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise
        parsed = json.loads(text[start:end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object from the model.")
    return parsed


def clean_text(value: Any, limit: int = 1000) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())[:limit]


def normalize_url(url: str) -> str:
    if not isinstance(url, str):
        return ""
    return url.strip().rstrip(".,;:!?)]}】").rstrip("/").lower()


def get_source_domain(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").removeprefix("www.").lower()
    except (ValueError, AttributeError):
        return ""


def unique_strings(values: list[str]) -> list[str]:
    result, seen = [], set()
    for value in values:
        if not isinstance(value, str):
            continue
        cleaned = value.strip()
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result
