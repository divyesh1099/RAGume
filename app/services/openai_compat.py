from __future__ import annotations

from functools import lru_cache
from typing import Any

from openai import OpenAI

from app.config import Settings


def client_available(settings: Settings) -> bool:
    return bool(settings.openai_api_key or settings.openai_base_url)


@lru_cache(maxsize=16)
def create_client(
    *,
    api_key: str | None,
    base_url: str | None = None,
    timeout_seconds: float = 60.0,
    max_retries: int = 1,
) -> OpenAI:
    """Reuse bounded clients so requests share connection pools and retry policy."""
    kwargs: dict[str, Any] = {
        "api_key": api_key or "ollama",
        "timeout": timeout_seconds,
        "max_retries": max_retries,
    }
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def create_settings_client(settings: Settings) -> OpenAI:
    return create_client(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        timeout_seconds=settings.openai_timeout_seconds,
        max_retries=settings.openai_max_retries,
    )
