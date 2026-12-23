"""Built-in lightweight async StructuredModelClient implementations (zero SDK lock-in).

Supports:
- AnthropicStructuredClient: Direct Anthropic Messages API (Claude Haiku 5.5, Sonnet 5.5, etc.)
- GeminiStructuredClient: Direct Google AI Studio API (Gemini 3.1/3.5 Flash-Lite, 3.7/3.8 Flash)
- OpenAICompatibleStructuredClient: OpenAI direct, OpenRouter, DeepSeek, Qwen, DeepInfra, vLLM, Ollama
"""

from __future__ import annotations

import asyncio
import http.client
import json
import logging
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, TypeVar

from pydantic import BaseModel

from .errors import ExtractionClientError

logger = logging.getLogger(__name__)
_RETRY_AFTER_NUM_RE = re.compile(r"^\d+(?:\.\d+)?$")
_GEMINI_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_LOCAL_HTTP_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_MAX_ERROR_BODY_CHARS = 500


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse all HTTP redirects so API keys are never forwarded to another host."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        raise ExtractionClientError(f"Refusing HTTP {code} redirect to protect API credentials.")


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler)


def _validate_api_key(api_key: str, label: str) -> str:
    """Validate API key without ever echoing the secret into exception messages."""
    key = api_key.strip()
    if not key:
        raise ValueError(f"{label} api_key must be non-empty.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in key):
        raise ValueError(f"{label} api_key contains invalid control or newline characters.")
    return key


def _validate_base_url(base_url: str, label: str) -> str:
    """Allow https:// URLs (and http:// strictly for localhost/loopback dev servers); reject file:// and other schemes."""
    parsed = urllib.parse.urlparse(base_url.strip())
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https" and host:
        return base_url.strip()
    if scheme == "http" and host in _LOCAL_HTTP_HOSTS:
        return base_url.strip()
    raise ValueError(f"{label} base_url must use https:// (or http:// on localhost/127.0.0.1); got scheme {scheme!r}.")


def _safe_int(val: Any) -> int:
    if isinstance(val, bool) or val is None:
        return 0
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val)
    if isinstance(val, str) and val.strip().isdigit():
        return int(val.strip())
    return 0


def _sanitize_error_body(raw_body: str, secrets: tuple[str, ...] = ()) -> str:
    cleaned = raw_body
    for secret in secrets:
        if secret:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    if len(cleaned) > _MAX_ERROR_BODY_CHARS:
        return cleaned[:_MAX_ERROR_BODY_CHARS] + "...[truncated]"  # truncation-ok: cap untrusted upstream error body size
    return cleaned


def strip_json_fence(raw_text: str) -> str:
    """Strip an outer markdown ```json ... ``` fence in O(n) without regex backtracking."""
    stripped = raw_text.strip()
    if not stripped.startswith("```"):
        return stripped
    first_nl = stripped.find("\n")
    if first_nl == -1:
        return stripped
    header = stripped[3:first_nl].strip().lower()
    if header not in {"", "json"}:
        return stripped
    body = stripped[first_nl + 1 :]
    if body.rstrip().endswith("```"):
        end_idx = body.rfind("```")
        return body[:end_idx].strip()
    return stripped


T = TypeVar("T", bound=BaseModel)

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
    redact_secrets: tuple[str, ...] = (),
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    slept_total = 0.0
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with _NO_REDIRECT_OPENER.open(req, timeout=timeout_seconds) as resp:
                parsed = json.loads(resp.read().decode("utf-8"))
                if not isinstance(parsed, dict):
                    raise ExtractionClientError(
                        f"{provider_label} returned non-object JSON ({type(parsed).__name__})."
                    )
                return parsed
        except urllib.error.HTTPError as exc:
            err_body = _sanitize_error_body(exc.read().decode("utf-8", errors="replace"), redact_secrets)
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
                    raise ExtractionClientError(
                        f"{provider_label} network error: {_sanitize_error_body(str(exc), redact_secrets)}"
                    ) from exc
                time.sleep(delay)
                slept_total += delay
                continue
            raise ExtractionClientError(
                f"{provider_label} network error: {_sanitize_error_body(str(exc), redact_secrets)}"
            ) from exc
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
        self._api_key = _validate_api_key(api_key, "Anthropic")
        self.model_id = model_id
        self._max_tokens = max_tokens
        self._timeout_seconds = timeout_seconds
        self._base_url = _validate_base_url(base_url, "Anthropic")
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
            2,
            60.0,
            (self._api_key,),
        )
        raw_usage = data.get("usage")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        self.input_tokens_total += _safe_int(usage.get("input_tokens"))
        self.output_tokens_total += _safe_int(usage.get("output_tokens"))
        self.cache_read_tokens_total += _safe_int(usage.get("cache_read_input_tokens"))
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
        self._api_key = _validate_api_key(api_key, "Gemini")
        clean_model = model_id.strip()
        if not _GEMINI_MODEL_ID_RE.fullmatch(clean_model):
            raise ValueError("Gemini model_id may contain only letters, digits, '.', '_' and '-'.")
        self.model_id = clean_model
        self._max_output_tokens = max_output_tokens
        self._timeout_seconds = timeout_seconds
        self._base_url = _validate_base_url(base_url, "Gemini").rstrip("/")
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
            2,
            60.0,
            (self._api_key,),
        )
        raw_usage = data.get("usageMetadata")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        self.input_tokens_total += _safe_int(usage.get("promptTokenCount"))
        self.output_tokens_total += _safe_int(usage.get("candidatesTokenCount"))
        self.cache_read_tokens_total += _safe_int(usage.get("cachedContentTokenCount"))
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
        reasoning_effort: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self._api_key = _validate_api_key(api_key, "OpenAICompatible")
        self.model_id = model_id
        self._base_url = _validate_base_url(base_url, "OpenAICompatible")
        self._max_tokens = max_tokens
        self._timeout_seconds = timeout_seconds
        self._use_json_object_format = use_json_object_format
        if disable_reasoning and reasoning_effort:
            raise ValueError("Set disable_reasoning or reasoning_effort, not both.")
        self._reasoning_effort = "none" if disable_reasoning else reasoning_effort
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
        is_openai_direct = parsed_host == "api.openai.com"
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
            # OpenAI deprecated `max_tokens`, and its reasoning models reject it.
            "max_completion_tokens" if is_openai_direct else "max_tokens": self._max_tokens,
            "messages": [
                {"role": "system", "content": system_content},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self._use_json_object_format:
            payload["response_format"] = {"type": "json_object"}
        if self._reasoning_effort:
            # Prevents DeepSeek / Qwen / GLM thinking models on OpenRouter from burning 40k+
            # hidden reasoning tokens and hitting finish_reason='length' on structured extraction.
            # OpenAI itself names this field differently, and some of its models refuse "none" (HTTP 400).
            if is_openai_direct:
                payload["reasoning_effort"] = self._reasoning_effort
            else:
                payload["reasoning"] = {"effort": self._reasoning_effort}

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
            2,
            60.0,
            (self._api_key,),
        )
        raw_usage = data.get("usage")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        self.input_tokens_total += _safe_int(usage.get("prompt_tokens"))
        self.output_tokens_total += _safe_int(usage.get("completion_tokens"))
        raw_details = usage.get("prompt_tokens_details")
        prompt_details: dict[str, Any] = raw_details if isinstance(raw_details, dict) else {}
        self.cache_read_tokens_total += _safe_int(prompt_details.get("cached_tokens"))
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
