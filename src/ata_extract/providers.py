"""One-line client setup for the common hosted and local model providers."""

from __future__ import annotations

import os
from typing import Any, Literal

from .clients import (
    AnthropicStructuredClient,
    GeminiStructuredClient,
    OpenAICompatibleStructuredClient,
)

Provider = Literal["anthropic", "gemini", "ollama", "openai", "openrouter"]

_KEY_VARIABLES: dict[str, tuple[str, ...]] = {
    "anthropic": ("ANTHROPIC_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "ollama": (),
    "openai": ("OPENAI_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
}
_CHAT_COMPLETIONS_URLS: dict[str, str] = {
    "ollama": "http://localhost:11434/v1/chat/completions",
    "openai": "https://api.openai.com/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
}


def _resolve_api_key(provider: str, api_key: str | None) -> str:
    if api_key is not None:
        return api_key
    variables = _KEY_VARIABLES[provider]
    if not variables:
        return provider  # Local servers ignore the key, but the header must not be empty.
    for variable in variables:
        value = os.environ.get(variable, "").strip()
        if value:
            return value
    raise ValueError(f"No API key for {provider!r}: set {' or '.join(variables)}, or pass api_key=.")


def create_client(
    provider: Provider,
    model: str,
    *,
    api_key: str | None = None,
    **options: Any,
) -> AnthropicStructuredClient | GeminiStructuredClient | OpenAICompatibleStructuredClient:
    """Build a client for `provider`, reading the API key from the environment by default.

    `options` go to the underlying client unchanged, for example `timeout_seconds`, `base_url`,
    or `disable_reasoning` (OpenAI, OpenRouter and Ollama only). For any other OpenAI-compatible
    service, use `OpenAICompatibleStructuredClient` with its `base_url`.
    """
    if provider not in _KEY_VARIABLES:
        raise ValueError(f"Unknown provider {provider!r}; choose one of {', '.join(sorted(_KEY_VARIABLES))}.")
    if not model.strip():
        raise ValueError("model must be non-empty.")
    key = _resolve_api_key(provider, api_key)
    if provider == "anthropic":
        return AnthropicStructuredClient(api_key=key, model_id=model, **options)
    if provider == "gemini":
        return GeminiStructuredClient(api_key=key, model_id=model, **options)
    options.setdefault("base_url", _CHAT_COMPLETIONS_URLS[provider])
    return OpenAICompatibleStructuredClient(api_key=key, model_id=model, **options)
