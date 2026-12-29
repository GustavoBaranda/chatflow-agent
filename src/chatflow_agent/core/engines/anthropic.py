"""Anthropic Claude engine for chatflow-agent."""

import asyncio
import copy
import hashlib
import json
import logging
import math
import random
import re
from typing import TYPE_CHECKING, Any

import httpx

from chatflow_agent.core._redaction import (
    describe_error as _describe,
)
from chatflow_agent.core._redaction import (
    extract_url_secrets as _extract_url_secrets,
)
from chatflow_agent.core._redaction import (
    redact_secrets as _redact_secrets,
)
from chatflow_agent.core._redaction import (
    sanitize_error_body as _sanitize_error_body,
)
from chatflow_agent.core._redaction import (
    validate_header_secret as _validate_header_secret,
)
from chatflow_agent.core.engines._http_pool import _ClientPool, _lent_pool
from chatflow_agent.core.engines.base import (
    BaseEngine,
    EngineTurnResult,
    TurnUsage,
    _optional_non_negative_int,
    replacement_tool_call_id,
    system_prompt,
)
from chatflow_agent.core.engines.openai_compatible import (
    _lowercase_schema_types,
    _resolve_api_key,
    _validate_attempt_timeout_seconds,
    _validate_max_retries,
    _validate_retry_delay,
)
from chatflow_agent.core.json_codec import encode_tool_content
from chatflow_agent.exceptions import ConfigurationError, ProviderError
from chatflow_agent.types import Message, Role, ToolCall

logger = logging.getLogger("chatflow_agent.engine.anthropic")

if TYPE_CHECKING:
    from chatflow_agent.core.agent import Agent

ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"

# The format Anthropic's API reference gives for tool_use.id and tool_result.tool_use_id.
_TOOL_USE_ID = re.compile(r"[a-zA-Z0-9_-]+")

# stop_reason values (#310). A truncated response keeps its text but never runs its tool
# calls; a refused or schema-failed response is discarded. Other values are logged.
_NORMAL_STOP_REASONS = frozenset({"end_turn", "stop_sequence", "tool_use"})
_TRUNCATED_STOP_REASONS = frozenset({"max_tokens", "model_context_window_exceeded"})
_DISCARDED_STOP_REASONS = frozenset({"refusal", "schema_enforcement_failed"})
# stop_details.category is an open set of short identifiers such as "cyber" or "bio".
_REFUSAL_CATEGORY = re.compile(r"[a-z0-9_]{1,40}")


# Content block types that must be preserved verbatim for Anthropic tool loops (#303).
_THINKING_BLOCK_TYPES = frozenset({"thinking", "redacted_thinking"})


def _tool_use_id(call_id: str) -> str:
    """The history's tool-call ID, unless Anthropic would reject it (e.g. one from another provider)."""
    return call_id if _TOOL_USE_ID.fullmatch(call_id) else replacement_tool_call_id(call_id)


def _request_fingerprint(
    *,
    model: str,
    system: str | None,
    tools: list[dict[str, Any]] | None,
) -> str:
    """Digest of the request prefix fields that thinking blocks are bound to."""
    canonical = json.dumps(
        {"model": model, "system": system, "tools": tools},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _usable_anthropic_blocks(
    msg: Message,
    *,
    fingerprint: str,
) -> list[dict[str, Any]] | None:
    """Return a deep copy of stored Anthropic content blocks if valid and matching."""
    data = msg.provider_content
    if not isinstance(data, dict):
        return None
    if data.get("provider") != "anthropic":
        return None
    if data.get("fingerprint") != fingerprint:
        return None
    blocks = data.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        return None
    block_ids: list[str] = []
    for block in blocks:
        if not isinstance(block, dict) or not isinstance(block.get("type"), str):
            return None
        if block["type"] == "tool_use":
            tool_id = block.get("id")
            if not isinstance(tool_id, str) or not _TOOL_USE_ID.fullmatch(tool_id):
                return None
            block_ids.append(tool_id)
    expected_ids = [_tool_use_id(call.id) for call in (msg.tool_calls or [])]
    if block_ids != expected_ids:
        return None
    return copy.deepcopy(blocks)


class AnthropicEngine(BaseEngine):
    """Coordinates API requests with Anthropic Claude using Messages API over httpx."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = ANTHROPIC_BASE_URL,
        anthropic_version: str = "2023-06-01",
        timeout: float = 60.0,
        http_client: httpx.AsyncClient | None = None,
        *,
        max_tokens: int = 4096,
        attempt_timeout_seconds: float | None = None,
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 10.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        # ANTHROPIC_API_KEY goes only to the official endpoint; proxies, gateways
        # and local servers need an explicit api_key.
        self.api_key = _resolve_api_key(
            api_key,
            self.base_url,
            official_base_url=ANTHROPIC_BASE_URL,
            env_key="ANTHROPIC_API_KEY",
        )
        self.anthropic_version = anthropic_version
        self.timeout = timeout
        self.attempt_timeout_seconds = _validate_attempt_timeout_seconds(attempt_timeout_seconds)
        if type(max_tokens) is not int or max_tokens < 1:
            raise ConfigurationError(
                f"AnthropicEngine max_tokens must be a positive int, got {max_tokens!r}."
            )
        self.max_tokens = max_tokens
        self.max_retries = _validate_max_retries(max_retries)
        self.base_delay = _validate_retry_delay("base_delay", base_delay)
        self.max_delay = _validate_retry_delay("max_delay", max_delay)
        self._external_client = http_client

    def _secrets(self) -> list[str]:
        """Credentials to redact from error messages, response bodies, and retry logs."""
        items: list[str] = []
        if self.api_key:
            items.append(self.api_key)
        items.extend(_extract_url_secrets(self.base_url))
        return items

    def _redact(self, text: str) -> str:
        """Remove API key and embedded URL credentials from diagnostic text."""
        return _redact_secrets(text, self._secrets())

    def _format_history(
        self,
        history: list[Message],
        *,
        fingerprint: str | None = None,
    ) -> list[dict[str, Any]]:
        """Convert chatflow history into Anthropic Messages format.

        When ``fingerprint`` is provided, assistant messages in the current turn (after the
        last user message) keep their stored Anthropic content blocks verbatim if their
        fingerprint matches.
        """
        messages: list[dict[str, Any]] = []
        turn_start = (
            max((i for i, m in enumerate(history) if m.role == Role.USER), default=-1)
            if fingerprint is not None
            else len(history)
        )

        for index, msg in enumerate(history):
            if msg.role == Role.USER and msg.content:
                messages.append({"role": "user", "content": msg.content})

            elif msg.role == Role.MODEL:
                usable_blocks = (
                    _usable_anthropic_blocks(msg, fingerprint=fingerprint)
                    if fingerprint is not None and index > turn_start
                    else None
                )
                if usable_blocks is not None:
                    messages.append({"role": "assistant", "content": usable_blocks})
                    continue

                content_blocks: list[dict[str, Any]] = []
                if msg.content:
                    content_blocks.append({"type": "text", "text": msg.content})
                if msg.tool_calls:
                    for call in msg.tool_calls:
                        content_blocks.append(
                            {
                                "type": "tool_use",
                                "id": _tool_use_id(call.id),
                                "name": call.name,
                                "input": call.args,
                            }
                        )
                if content_blocks:
                    messages.append({"role": "assistant", "content": content_blocks})

            elif msg.role == Role.TOOL and msg.tool_results:
                content_blocks = []
                for res in msg.tool_results:
                    content_str = encode_tool_content(res.content)
                    content_blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": _tool_use_id(res.tool_call_id),
                            "content": content_str,
                            "is_error": res.is_error,
                        }
                    )
                if content_blocks:
                    messages.append({"role": "user", "content": content_blocks})

        return messages

    async def generate_turn_async(
        self,
        agent: "Agent",
        history: list[Message],
    ) -> EngineTurnResult:
        """Call Anthropic Messages API asynchronously."""
        # api_key="" is an explicit choice to send no credential (e.g. an
        # unauthenticated gateway); only a missing key is an error.
        if self.api_key is None:
            raise ProviderError(
                "Anthropic API key is not configured. Set ANTHROPIC_API_KEY environment variable."
            )

        all_tools = agent.get_all_tools()
        system = system_prompt(agent.get_instructions(), history)
        anthropic_tools = [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": _lowercase_schema_types(t.to_openai_parameters()),
            }
            for t in all_tools
        ]
        fingerprint = _request_fingerprint(
            model=agent.model,
            system=system,
            tools=anthropic_tools or None,
        )
        messages = self._format_history(history, fingerprint=fingerprint)

        payload: dict[str, Any] = {
            "model": agent.model,
            "max_tokens": self.max_tokens,
            "messages": messages,
        }

        if system:
            payload["system"] = system

        if anthropic_tools:
            payload["tools"] = anthropic_tools

        headers = {
            "anthropic-version": self.anthropic_version,
            "content-type": "application/json",
        }
        if self.api_key:
            _validate_header_secret(self.api_key, label="Anthropic API key")
            headers["x-api-key"] = self.api_key

        url = f"{self.base_url}/messages"

        retries = 0
        while True:
            client_failure: ProviderError | None = None
            pooled_pool: _ClientPool | None = None
            client: httpx.AsyncClient | None = self._external_client
            if client is None:
                pool = _lent_pool.get()
                if pool is not None and pool.loop is asyncio.get_running_loop():
                    try:
                        client = pool.acquire()
                    except Exception as err:
                        client_failure = ProviderError(
                            "Anthropic HTTP client could not be created "
                            f"({type(err).__name__}). Check proxy and TLS environment variables."
                        )
                    else:
                        if client is not None:
                            pooled_pool = pool
                if client_failure is None and client is None:
                    try:
                        client = httpx.AsyncClient(timeout=self.timeout)
                    except Exception as err:
                        client_failure = ProviderError(
                            "Anthropic HTTP client could not be created "
                            f"({type(err).__name__}). Check proxy and TLS environment variables."
                        )
            if client_failure is not None:
                raise client_failure from None
            assert client is not None

            # Errors caught from httpx or JSON decoding may hold request headers or the raw
            # response body on the exception object. Raising after the except block with
            # ``from None`` ensures neither ``__cause__`` nor ``__context__`` retains them.
            failure: ProviderError | None = None
            # Set when this attempt should be retried. The wait happens after the finally
            # block, so a fallback client is closed (and a pooled client already released)
            # before asyncio.sleep.
            retry_delay: float | None = None
            try:
                # Never follow redirects, even on an injected client configured to:
                # httpx keeps x-api-key on cross-origin redirects.
                try:
                    post_kwargs: dict[str, Any] = {
                        "json": payload,
                        "headers": headers,
                        "follow_redirects": False,
                    }
                    if pooled_pool is not None:
                        post_kwargs["timeout"] = self.timeout
                    request_coro = client.post(url, **post_kwargs)
                    if self.attempt_timeout_seconds is not None:
                        resp = await asyncio.wait_for(
                            request_coro, timeout=self.attempt_timeout_seconds
                        )
                    else:
                        resp = await request_coro
                finally:
                    if pooled_pool is not None:
                        pooled_pool.release()
                if 300 <= resp.status_code < 400:
                    raise ProviderError(
                        f"Anthropic API request was redirected (HTTP {resp.status_code}). "
                        "Redirects are not followed; set base_url to the final endpoint."
                    )
                if resp.status_code in (429, 500, 502, 503, 504, 529):
                    if retries < self.max_retries:
                        retry_after_str = resp.headers.get("Retry-After")
                        parsed_delay = None
                        if retry_after_str:
                            try:
                                parsed_delay = float(retry_after_str)
                            except (ValueError, TypeError):
                                parsed_delay = None
                            else:
                                if not math.isfinite(parsed_delay) or parsed_delay < 0:
                                    parsed_delay = None

                        base = (
                            parsed_delay
                            if parsed_delay is not None
                            else self.base_delay * (2**retries)
                        )
                        delay = min(self.max_delay, base + random.uniform(0.0, 0.25 * base))
                        logger.warning(
                            f"Anthropic returned HTTP {resp.status_code}. Retrying in {delay:.2f}s (attempt {retries + 1}/{self.max_retries})..."
                        )
                        retry_delay = delay
                    else:
                        raise ProviderError(
                            f"Anthropic API error ({resp.status_code}): "
                            f"{_sanitize_error_body(resp.text, self._secrets())}"
                        )

                if retry_delay is None and resp.status_code >= 400:
                    raise ProviderError(
                        f"Anthropic API error ({resp.status_code}): "
                        f"{_sanitize_error_body(resp.text, self._secrets())}"
                    )
                if retry_delay is None and resp.status_code < 400:
                    try:
                        data = resp.json()
                    except ValueError as err:
                        failure = ProviderError(
                            f"Anthropic returned a malformed response: {self._redact(_describe(err))}"
                        )
            except asyncio.TimeoutError:
                failure = ProviderError(
                    f"Anthropic API request timed out after "
                    f"{self.attempt_timeout_seconds}s (TimeoutError)."
                )
            except (httpx.ConnectError, httpx.ConnectTimeout) as net_err:
                reason = self._redact(_describe(net_err))
                if retries < self.max_retries:
                    base = self.base_delay * (2**retries)
                    delay = min(self.max_delay, base + random.uniform(0.0, 0.25 * base))
                    logger.warning(
                        f"Anthropic connect error ({type(net_err).__name__}): {reason}. Retrying in {delay:.2f}s..."
                    )
                    retry_delay = delay
                else:
                    failure = ProviderError(
                        f"Anthropic connection error ({type(net_err).__name__}): {reason}"
                    )
            except httpx.RequestError as err:
                failure = ProviderError(
                    f"Anthropic connection error ({type(err).__name__}): "
                    f"{self._redact(_describe(err))}"
                )
            except httpx.InvalidURL as err:
                failure = ProviderError(
                    f"Anthropic request URL is invalid: {self._redact(_describe(err))}"
                )
            finally:
                if self._external_client is None and pooled_pool is None:
                    await client.aclose()

            if failure is not None:
                raise failure from None
            if retry_delay is not None:
                await asyncio.sleep(retry_delay)
                retries += 1
                continue
            break

        if not isinstance(data, dict):
            raise ProviderError(
                "Anthropic returned a malformed response: "
                f"expected a JSON object, got {type(data).__name__}"
            )
        content = data.get("content", [])
        if not isinstance(content, list):
            raise ProviderError("Anthropic returned a malformed response: 'content' is not a list")

        stop_reason = data.get("stop_reason")

        text_chunks: list[str] = []
        extracted_calls: list[ToolCall] = []
        has_thinking = False

        for block in content:
            if not isinstance(block, dict):
                raise ProviderError(
                    "Anthropic returned a malformed response: a content block is not an object"
                )
            b_type = block.get("type")
            if b_type in _THINKING_BLOCK_TYPES:
                has_thinking = True
            elif b_type == "text":
                text = block.get("text", "")
                if not isinstance(text, str):
                    raise ProviderError(
                        "Anthropic returned a malformed response: 'text' is not a string"
                    )
                text_chunks.append(text)
            elif b_type == "tool_use":
                tool_id = block.get("id", "")
                tool_name = block.get("name", "")
                if not isinstance(tool_id, str) or not isinstance(tool_name, str):
                    raise ProviderError(
                        "Anthropic returned a malformed response: "
                        "'tool_use.id' and 'tool_use.name' must be strings"
                    )
                if not tool_name.strip():
                    raise ProviderError(
                        "Anthropic returned a malformed response: 'tool_use.name' is empty"
                    )
                tool_input = block.get("input", {})
                if not isinstance(tool_input, dict):
                    raise ProviderError(
                        "Anthropic returned a malformed response: 'tool_use.input' is not an object"
                    )
                extracted_calls.append(ToolCall(id=tool_id, name=tool_name, args=tool_input))

        self._check_stop_reason(
            stop_reason, data, has_text=any(text_chunks), has_tool_calls=bool(extracted_calls)
        )

        provider_content: dict[str, Any] | None = None
        if has_thinking:
            provider_content = {
                "provider": "anthropic",
                "fingerprint": fingerprint,
                "blocks": copy.deepcopy(content),
            }

        return EngineTurnResult(
            text="".join(text_chunks) if text_chunks else None,
            tool_calls=extracted_calls,
            raw_response=data,
            usage=_extract_usage(data),
            provider_content=provider_content,
        )

    def _check_stop_reason(
        self,
        stop_reason: object,
        data: dict[str, Any],
        *,
        has_text: bool,
        has_tool_calls: bool,
    ) -> None:
        """Raise or warn according to ``stop_reason`` (#310); messages carry no content."""
        if stop_reason is None:
            return
        if not isinstance(stop_reason, str):
            logger.warning(
                "Anthropic returned a non-string stop_reason (%s); using the response as returned.",
                type(stop_reason).__name__,
            )
            return
        if stop_reason in _NORMAL_STOP_REASONS:
            return
        if stop_reason in _DISCARDED_STOP_REASONS:
            detail = f"stop_reason={stop_reason}"
            if stop_reason == "refusal":
                category = _refusal_category(data)
                if category is not None:
                    detail += f", category={category}"
            raise ProviderError(
                f"Anthropic did not return a usable response ({detail}); "
                "the response was discarded."
            )
        if stop_reason in _TRUNCATED_STOP_REASONS:
            if has_tool_calls:
                raise ProviderError(
                    f"Anthropic response was cut off (stop_reason={stop_reason}) while "
                    "requesting tool calls; no tool was run."
                )
            if not has_text:
                raise ProviderError(
                    f"Anthropic response was cut off (stop_reason={stop_reason}) with no content."
                )
            if stop_reason == "max_tokens":
                logger.warning(
                    "Anthropic response stopped because max_tokens=%s was reached; "
                    "output may be truncated.",
                    self.max_tokens,
                )
            else:
                logger.warning(
                    "Anthropic response stopped because the model's context window was "
                    "exceeded (stop_reason=model_context_window_exceeded); output may be "
                    "truncated."
                )
            return
        logger.warning(
            "Anthropic returned an unhandled stop_reason=%r; using the response as returned.",
            stop_reason[:60],
        )


def _refusal_category(data: dict[str, Any]) -> str | None:
    """The refusal category when it is a short identifier; never the explanation."""
    details = data.get("stop_details")
    if not isinstance(details, dict):
        return None
    category = details.get("category")
    if isinstance(category, str) and _REFUSAL_CATEGORY.fullmatch(category):
        return category
    return None


def _extract_usage(data: dict[str, Any]) -> TurnUsage | None:
    """Extract optional token usage metadata from an Anthropic Messages API payload.

    Anthropic reports ``input_tokens`` and ``output_tokens`` without a ``total_tokens``
    field or a separate ``reasoning_tokens`` counter; those fields stay ``None``.
    """
    raw_usage = data.get("usage")
    if not isinstance(raw_usage, dict) or not raw_usage:
        return None
    return TurnUsage(
        input_tokens=_optional_non_negative_int(raw_usage, "input_tokens"),
        output_tokens=_optional_non_negative_int(raw_usage, "output_tokens"),
        total_tokens=None,
        reasoning_tokens=None,
        raw=raw_usage,
    )
