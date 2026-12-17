"""Built-in lightweight async StructuredModelClient implementations (zero SDK lock-in).

Supports:
- AnthropicStructuredClient: Direct Anthropic Messages API (Claude Haiku 5.5, Sonnet 5.5, etc.)
- GeminiStructuredClient: Direct Google AI Studio API (Gemini 3.1/3.5 Flash-Lite, 3.7/3.8 Flash)
- OpenAICompatibleStructuredClient: OpenAI direct, OpenRouter, DeepSeek, Qwen, DeepInfra, vLLM, Ollama
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
import http.client
import json
import logging
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, TypeVar

from pydantic import BaseModel

from .runner import ExtractionClientError

logger = logging.getLogger(__name__)
_RETRY_AFTER_NUM_RE = re.compile(r"^\d+(?:\.\d+)?$")

T = TypeVar("T", bound=BaseModel)

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(?P<body>.*?)\n?```$", re.IGNORECASE | re.DOTALL)


def strip_json_fence(raw_text: str) -> str:
    """Strip an outer markdown ```json ... ``` fence if a model wraps its JSON response."""
    stripped = raw_text.strip()
    match = _JSON_FENCE_RE.match(stripped)
    return match.group("body").strip() if match else stripped


_RETRYABLE_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})


def _parse_retry_after_seconds(header_value: str | None) -> float | None:
    """Parse numeric seconds or an HTTP-date Retry-After header into a non-negative delay."""
    if not header_value:
        return None
    raw = header_value.strip()
    if not raw:
        return None
    if _RETRY_AFTER_NUM_RE.match(raw):
        return max(0.0, float(raw))
    try:
        dt = parsedate_to_datetime(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        logger.warning("Ignoring unparseable Retry-After header %r: %s", raw, exc)
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return max(0.0, (dt - datetime.now(UTC)).total_seconds())


def _post_json_sync(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_seconds: float,
    provider_label: str,
    max_retries: int = 2,
    max_retry_budget_seconds: float = 60.0,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    slept_total = 0.0
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            if exc.code in _RETRYABLE_HTTP_STATUSES and attempt < max_retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                server_delay = _parse_retry_after_seconds(retry_after)
                if server_delay is not None:
                    delay = server_delay + random.uniform(0.0, 0.5)
                else:
                    base = 1.5 * (2**attempt)
                    delay = random.uniform(0.5 * base, base)
                if slept_total + delay > max_retry_budget_seconds:
                    raise ExtractionClientError(
                        f"{provider_label} HTTP {exc.code} (Retry-After {delay:.1f}s exceeds retry budget {max_retry_budget_seconds:.1f}s): {err_body}"
                    ) from exc
                time.sleep(delay)
                slept_total += delay
                continue
            raise ExtractionClientError(f"{provider_label} HTTP {exc.code}: {err_body}") from exc
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            if attempt < max_retries:
                base = 1.5 * (2**attempt)
                delay = random.uniform(0.5 * base, base)
                if slept_total + delay > max_retry_budget_seconds:
                    raise ExtractionClientError(f"{provider_label} network error: {exc}") from exc
                time.sleep(delay)
                slept_total += delay
                continue
            raise ExtractionClientError(f"{provider_label} network error: {exc}") from exc
    raise ExtractionClientError(f"{provider_label}: exhausted retries")


class AnthropicStructuredClient:
    """Direct Anthropic Messages API client using forced tool_use + prompt caching."""

    def __init__(
        self,
        *,
        api_key: str,
        model_id: str = "claude-haiku-5-5",
        max_tokens: int = 8_192,
        timeout_seconds: float = 90.0,
        base_url: str = "https://api.anthropic.com/v1/messages",
    ) -> None:
        if not api_key.strip():
            raise ValueError("Anthropic api_key must be non-empty.")
        self._api_key = api_key.strip()
        self.model_id = model_id
        self._max_tokens = max_tokens
        self._timeout_seconds = timeout_seconds
        self._base_url = base_url
        self.input_tokens_total = 0
        self.output_tokens_total = 0
        self.cache_read_tokens_total = 0
        self.calls_count = 0

    async def extract_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        tool_name = "emit_extractions"
        payload: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": self._max_tokens,
            "system": [
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "messages": [{"role": "user", "content": user_prompt}],
            "tools": [
                {
                    "name": tool_name,
                    "description": "Emit all verbatim-grounded financial, PE, M&A, real-asset, and real-estate extractions.",
                    "input_schema": schema.model_json_schema(),
                }
            ],
            "tool_choice": {"type": "tool", "name": tool_name},
        }

        data = await asyncio.to_thread(
            _post_json_sync,
            self._base_url,
            payload,
            {
                "content-type": "application/json",
                "x-api-key": self._api_key,
                "anthropic-version": "2023-06-01",
            },
            self._timeout_seconds,
            "Anthropic",
        )
        usage = data.get("usage") or {}
        self.input_tokens_total += int(usage.get("input_tokens") or 0)
        self.output_tokens_total += int(usage.get("output_tokens") or 0)
        self.cache_read_tokens_total += int(usage.get("cache_read_input_tokens") or 0)
        self.calls_count += 1

        stop_reason = data.get("stop_reason")
        if stop_reason == "max_tokens":
            raise ExtractionClientError(
                f"Anthropic response truncated at max_tokens={self._max_tokens}; reduce chunk size or raise max_tokens."
            )
        if stop_reason not in {None, "tool_use", "end_turn"}:
            raise ExtractionClientError(f"Anthropic stopped unexpectedly with stop_reason={stop_reason!r}.")

        for block in data.get("content") or []:
            if block.get("type") == "tool_use" and block.get("name") == tool_name:
                return schema.model_validate(block.get("input") or {})

        raise ExtractionClientError(f"Anthropic response missing tool_use block: stop_reason={data.get('stop_reason')}")


class GeminiStructuredClient:
    """Direct Google AI Studio REST client using native responseMimeType='application/json'."""

    def __init__(
        self,
        *,
        api_key: str,
        model_id: str = "gemini-3.1-flash-lite",
        max_output_tokens: int = 8_192,
        timeout_seconds: float = 90.0,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta/models",
    ) -> None:
        if not api_key.strip():
            raise ValueError("Gemini api_key must be non-empty.")
        self._api_key = api_key.strip()
        self.model_id = model_id
        self._max_output_tokens = max_output_tokens
        self._timeout_seconds = timeout_seconds
        self._base_url = base_url.rstrip("/")
        self.input_tokens_total = 0
        self.output_tokens_total = 0
        self.cache_read_tokens_total = 0
        self.calls_count = 0

    async def extract_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        schema_hint = json.dumps(schema.model_json_schema())
        full_system = (
            f"{system_prompt}\n\n"
            f"Return ONLY valid JSON conforming strictly to this JSON Schema:\n{schema_hint}"
        )
        url = f"{self._base_url}/{self.model_id}:generateContent"
        payload: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": full_system}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "maxOutputTokens": self._max_output_tokens,
            },
        }

        data = await asyncio.to_thread(
            _post_json_sync,
            url,
            payload,
            {"content-type": "application/json", "x-goog-api-key": self._api_key},
            self._timeout_seconds,
            "Gemini",
        )
        usage = data.get("usageMetadata") or {}
        self.input_tokens_total += int(usage.get("promptTokenCount") or 0)
        self.output_tokens_total += int(usage.get("candidatesTokenCount") or 0)
        self.cache_read_tokens_total += int(usage.get("cachedContentTokenCount") or 0)
        self.calls_count += 1

        candidates = data.get("candidates") or []
        if not candidates:
            raise ExtractionClientError(f"Gemini returned no candidates: {data}")
        finish_reason = str(candidates[0].get("finishReason") or "")
        if finish_reason.upper() in {"MAX_TOKENS", "LENGTH"}:
            raise ExtractionClientError(
                f"Gemini response truncated (finishReason={finish_reason!r}, maxOutputTokens={self._max_output_tokens})."
            )
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(str(p.get("text") or "") for p in parts).strip()
        if not text:
            raise ExtractionClientError(f"Gemini returned empty text: finishReason={finish_reason}")
        return schema.model_validate_json(strip_json_fence(text))


class OpenAICompatibleStructuredClient:
    """Client for OpenAI direct, OpenRouter, DeepSeek, Qwen, DeepInfra, vLLM, and Ollama.

    Uses `response_format={"type": "json_object"}` (broadest compatibility across OpenAI,
    DeepSeek, Qwen, GLM, and local gateways) plus explicit JSON Schema in the system prompt
    and local Pydantic validation.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model_id: str,
        base_url: str = "https://api.openai.com/v1/chat/completions",
        max_tokens: int = 8_192,
        timeout_seconds: float = 90.0,
        use_json_object_format: bool = True,
        disable_reasoning: bool = False,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("api_key must be non-empty.")
        self._api_key = api_key.strip()
        self.model_id = model_id
        self._base_url = base_url
        self._max_tokens = max_tokens
        self._timeout_seconds = timeout_seconds
        self._use_json_object_format = use_json_object_format
        self._disable_reasoning = disable_reasoning
        self._extra_headers = dict(extra_headers or {})
        self.input_tokens_total = 0
        self.output_tokens_total = 0
        self.cache_read_tokens_total = 0
        self.calls_count = 0

    async def extract_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        schema_hint = json.dumps(schema.model_json_schema())
        full_system = (
            f"{system_prompt}\n\n"
            f"Return ONLY a valid JSON object matching this exact JSON Schema (no markdown fences, no commentary):\n{schema_hint}"
        )
        parsed_host = (urllib.parse.urlparse(self._base_url).hostname or "").lower()
        is_openrouter_explicit_cache = (
            parsed_host == "openrouter.ai"
            and self.model_id.lower().startswith(("anthropic/", "google/"))
        )
        system_content: Any = (
            [{"type": "text", "text": full_system, "cache_control": {"type": "ephemeral"}}]
            if is_openrouter_explicit_cache
            else full_system
        )
        payload: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": self._max_tokens,
            "messages": [
                {"role": "system", "content": system_content},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self._use_json_object_format:
            payload["response_format"] = {"type": "json_object"}
        if self._disable_reasoning:
            # Prevents DeepSeek / Qwen / GLM thinking models on OpenRouter from burning 40k+
            # hidden reasoning tokens and hitting finish_reason='length' on structured extraction.
            payload["reasoning"] = {"effort": "none"}

        headers = {
            "content-type": "application/json",
            "authorization": f"Bearer {self._api_key}",
            **self._extra_headers,
        }
        data = await asyncio.to_thread(
            _post_json_sync,
            self._base_url,
            payload,
            headers,
            self._timeout_seconds,
            f"OpenAICompatible({self.model_id})",
        )
        usage = data.get("usage") or {}
        self.input_tokens_total += int(usage.get("prompt_tokens") or 0)
        self.output_tokens_total += int(usage.get("completion_tokens") or 0)
        prompt_details = usage.get("prompt_tokens_details") or {}
        self.cache_read_tokens_total += int(prompt_details.get("cached_tokens") or 0)
        self.calls_count += 1

        choices = data.get("choices") or []
        if not choices:
            raise ExtractionClientError(f"No choices returned for {self.model_id}: {data}")
        finish_reason = str(choices[0].get("finish_reason") or "")
        if finish_reason.lower() in {"length", "max_tokens"}:
            raise ExtractionClientError(
                f"{self.model_id} response truncated (finish_reason={finish_reason!r}, max_tokens={self._max_tokens}); reduce chunk size or raise max_tokens."
            )
        content = (choices[0].get("message") or {}).get("content") or ""
        if not str(content).strip():
            raise ExtractionClientError(
                f"Empty content from {self.model_id}: finish_reason={finish_reason}"
            )
        return schema.model_validate_json(strip_json_fence(str(content)))
