from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from analystai_extract import (
    AnthropicStructuredClient,
    GeminiStructuredClient,
    OpenAICompatibleStructuredClient,
    RawExtractionBatch,
    create_client,
)

_KEYS = ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY")
_CHAT_REPLY = {"choices": [{"finish_reason": "stop", "message": {"content": '{"extractions": []}'}}]}


@pytest.fixture(autouse=True)
def _no_real_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _KEYS:
        monkeypatch.delenv(name, raising=False)


async def _sent(client: Any, reply: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, str]]:
    with patch("ata_extract.clients._post_json_sync", return_value=reply) as post:
        await client.extract_structured(system_prompt="s", user_prompt="u", schema=RawExtractionBatch)
    url, payload, headers = post.call_args.args[:3]
    return url, payload, headers


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "variable", "host"),
    [
        ("openrouter", "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1/chat/completions"),
        ("openai", "OPENAI_API_KEY", "https://api.openai.com/v1/chat/completions"),
    ],
)
async def test_chat_providers_use_their_own_url_and_key(
    monkeypatch: pytest.MonkeyPatch, provider: Any, variable: str, host: str
) -> None:
    for name in _KEYS:
        monkeypatch.setenv(name, f"wrong-{name}")
    monkeypatch.setenv(variable, "right-key")
    client = create_client(provider, "some/model")
    assert isinstance(client, OpenAICompatibleStructuredClient)
    url, payload, headers = await _sent(client, _CHAT_REPLY)
    assert url == host
    assert payload["model"] == "some/model"
    assert headers["authorization"] == "Bearer right-key"


@pytest.mark.asyncio
async def test_openai_direct_uses_the_parameters_its_reasoning_models_accept() -> None:
    _, direct, _ = await _sent(create_client("openai", "m", api_key="k", disable_reasoning=True), _CHAT_REPLY)
    assert direct["max_completion_tokens"] == 8_192
    assert direct["reasoning_effort"] == "none"
    assert "max_tokens" not in direct
    assert "reasoning" not in direct

    _, routed, _ = await _sent(create_client("openrouter", "m", api_key="k", disable_reasoning=True), _CHAT_REPLY)
    assert routed["max_tokens"] == 8_192
    assert routed["reasoning"] == {"effort": "none"}


def test_ollama_needs_no_key_and_base_url_can_be_changed() -> None:
    client = create_client("ollama", "qwen3:14b", base_url="http://127.0.0.1:9999/v1/chat/completions")
    assert isinstance(client, OpenAICompatibleStructuredClient)
    assert client._base_url == "http://127.0.0.1:9999/v1/chat/completions"


@pytest.mark.asyncio
async def test_anthropic_and_gemini_use_native_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-key")
    monkeypatch.setenv("GOOGLE_API_KEY", "g-key")
    claude = create_client("anthropic", "claude-haiku-5-5")
    gemini = create_client("gemini", "gemini-3.1-flash-lite")
    assert isinstance(claude, AnthropicStructuredClient)
    assert isinstance(gemini, GeminiStructuredClient)
    _, _, claude_headers = await _sent(
        claude, {"content": [{"type": "tool_use", "name": "emit_extractions", "input": {"extractions": []}}]}
    )
    _, _, gemini_headers = await _sent(gemini, {"candidates": [{"content": {"parts": [{"text": '{"extractions": []}'}]}}]})
    assert claude_headers["x-api-key"] == "a-key"
    assert gemini_headers["x-goog-api-key"] == "g-key"


def test_clear_errors_for_missing_key_and_unknown_provider() -> None:
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        create_client("openrouter", "m")
    with pytest.raises(ValueError, match="openrouter"):
        create_client("open-router", "m", api_key="k")  # type: ignore[arg-type]


async def test_reasoning_effort_uses_each_providers_field() -> None:
    _, direct, _ = await _sent(create_client("openai", "m", api_key="k", reasoning_effort="low"), _CHAT_REPLY)
    _, routed, _ = await _sent(create_client("openrouter", "m", api_key="k", reasoning_effort="low"), _CHAT_REPLY)
    assert direct["reasoning_effort"] == "low" and routed["reasoning"]["effort"] == "low"
    with pytest.raises(ValueError, match="not both"):
        create_client("openrouter", "m", api_key="k", reasoning_effort="low", disable_reasoning=True)
