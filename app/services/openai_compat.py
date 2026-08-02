from __future__ import annotations

from openai import OpenAI

from app.config import Settings


def client_available(settings: Settings) -> bool:
    return bool(settings.openai_api_key or settings.openai_base_url)


def create_client(*, api_key: str | None, base_url: str | None = None) -> OpenAI:
    kwargs: dict[str, str] = {"api_key": api_key or "ollama"}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def create_settings_client(settings: Settings) -> OpenAI:
    return create_client(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
    )
