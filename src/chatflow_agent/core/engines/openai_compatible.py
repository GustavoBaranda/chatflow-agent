
"""Universal OpenAI-compatible engine for chatflow-agent.

Supports OpenAI (GPT-4o), xAI Grok, Ollama (Google Gemma, Llama), DeepSeek,
vLLM, LM Studio, Groq, and any endpoint adhering to the OpenAI /chat/completions standard.
"""

import asyncio
import json
import logging
import math
import os
import uuid
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import httpx

from chatflow_agent.core._redaction import (
    body_excerpt as _body_excerpt,  # noqa: F401
)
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
)
from chatflow_agent.core.json_codec import encode_tool_content
from chatflow_agent.exceptions import ConfigurationError, ProviderError
from chatflow_agent.types import Message, Role, ToolCall

logger = logging.getLogger("chatflow_agent.engine.openai")

if TYPE_CHECKING:
    from chatflow_agent.core.agent import Agent

# OpenAI rejects longer tool-call IDs ("string too long", as users report it; its published API
# spec sets no limit). No limit is known for the other OpenAI-compatible providers.
_OPENAI_MAX_TOOL_CALL_ID_LENGTH = 40

# OpenAI's Chat Completions schema lists these values (#302). Support varies by model.
_OPENAI_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

# finish_reason values (#310). OpenAI documents stop, length, tool_calls and content_filter;
# DeepSeek adds insufficient_system_resource and aborted for an interrupted generation. A
# truncated response keeps its text but never runs its tool calls; a filtered response is
# discarded. Other values are logged.
_NORMAL_FINISH_REASONS = frozenset({"stop", "tool_calls"})
_TRUNCATED_FINISH_REASONS = frozenset({"length", "insufficient_system_resource", "aborted"})
_DISCARDED_FINISH_REASONS = frozenset({"content_filter"})


def _synthetic_tool_call_id() -> str:
    """Generate a collision-resistant fallback tool-call ID compatible with all providers.

    Uses ``call_`` plus 24 lowercase hex characters (29 characters total), which satisfies
    OpenAI's 40-character limit, Anthropic's ``[a-zA-Z0-9_-]+`` format, and Gemini.
    """
    return f"call_{uuid.uuid4().hex[:24]}"

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
# Explicit compatibility exception for local dev servers bound to 0.0.0.0 (not a loopback address)
_COMPAT_LOCAL_BIND_HOSTS: frozenset[str] = frozenset({"0.0.0.0"})


def _is_local_base_url(base_url: str) -> bool:
    """Return True only when base_url is a well-formed HTTP(S) URL targeting a local host."""
    try:
        parsed = urlsplit(base_url)
        _ = parsed.port
    except ValueError:
        return False

    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False

    hostname = (parsed.hostname or "").lower().rstrip(".")
    return hostname in _LOOPBACK_HOSTS or hostname in _COMPAT_LOCAL_BIND_HOSTS


def _is_official_endpoint(base_url: str, official_base_url: str) -> bool:
    """Return True only when base_url is exactly the given official HTTPS endpoint.

    Both URLs are parsed with httpx, the client that sends the request, and compared
    by scheme, host, port and path. Look-alike hosts, userinfo, plain HTTP, a query,
    a fragment or a different path never match.
    """
    try:
        url = httpx.URL(base_url)
        official = httpx.URL(official_base_url)
    except (httpx.InvalidURL, TypeError, ValueError):
        return False

    if url.scheme != "https" or url.userinfo or url.query or url.fragment:
        return False
    return (
        url.host == official.host
        and (url.port or 443) == (official.port or 443)
        and url.path.rstrip("/") == official.path.rstrip("/")
    )


def _redact_url(url: str) -> str:
    """Return scheme, host, port and path only, so error messages never echo userinfo or a query.

    Anything that is not an ``http``/``https`` URL with a host returns ``"<invalid URL>"``:
    a malformed value such as ``"https:user:pw@host"`` has no host, and its credentials
    would otherwise end up in the path.
    """
    try:
        parsed = httpx.URL(url)
    except (httpx.InvalidURL, TypeError, ValueError):
        return "<invalid URL>"
    if parsed.scheme not in ("http", "https") or not parsed.host:
        return "<invalid URL>"
    return f"{parsed.scheme}://{parsed.netloc.decode('ascii', 'replace')}{parsed.path}"


def _resolve_api_key(
    api_key: str | None,
    base_url: str,
    *,
    official_base_url: str,
    env_key: str,
) -> str | None:
    """Resolve the credential for a request to base_url.

    An explicit api_key (including "") is always used as given. The environment
    variable env_key is read only when base_url is the official endpoint of the
    provider that issued that key. Any other endpoint requires an explicit api_key.
    """
    if api_key is not None:
        return api_key
    if _is_official_endpoint(base_url, official_base_url):
        return os.environ.get(env_key)
    raise ConfigurationError(
        f"A custom or unofficial base_url was provided ({_redact_url(base_url)!r}) without an explicit api_key. "
        f"{env_key} is only sent to its official endpoint ({official_base_url}), so it is not used here. "
        "Please provide api_key explicitly (or pass api_key='' if no authentication is required)."
    )


# Preset configurations for common OpenAI-compatible providers
PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "env_key": "OPENAI_API_KEY",
    },
    "grok": {
        "base_url": "https://api.x.ai/v1",
        "env_key": "XAI_API_KEY",
    },
    "xai": {
        "base_url": "https://api.x.ai/v1",
        "env_key": "XAI_API_KEY",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "env_key": "OLLAMA_API_KEY",
    },
    "gemma": {
        "base_url": "http://localhost:11434/v1",
        "env_key": "OLLAMA_API_KEY",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "env_key": "DEEPSEEK_API_KEY",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "env_key": "GROQ_API_KEY",
    },
}




def _lowercase_schema_types(schema: Any) -> Any:
    """Normalize schema types while preserving user-provided defaults."""
    if isinstance(schema, dict):
        new_dict: dict[str, Any] = {}

        for k, v in schema.items():
            if k == "type" and isinstance(v, str):
                new_dict[k] = v.lower()
            elif k == "type" and isinstance(v, list):
                # Type lists (e.g. ["INTEGER", "NULL"]) must normalize elementwise.
                new_dict[k] = [
                    item.lower() if isinstance(item, str) else item for item in v
                ]
            elif k == "default":
                # Preserve user-provided default values.
                new_dict[k] = v
            elif k == "properties" and isinstance(v, dict):
                # Property names are arbitrary, including "default".
                new_dict[k] = {
                    name: _lowercase_schema_types(prop_schema)
                    for name, prop_schema in v.items()
                }
            else:
                new_dict[k] = _lowercase_schema_types(v)

        return new_dict

    if isinstance(schema, list):
        return [_lowercase_schema_types(item) for item in schema]

    return schema




def _validate_attempt_timeout_seconds(value: float | None) -> float | None:
    """Validate optional total per-attempt HTTP timeout in seconds."""
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not (math.isfinite(value) and value > 0)
    ):
        raise ConfigurationError(
            f"attempt_timeout_seconds must be a positive finite number or None, got {value!r}."
        )
    return float(value)


def _validate_max_retries(value: object) -> int:
    """Reject bools and any value that is not an integer >= 0."""
    if type(value) is not int or value < 0:
        raise ConfigurationError(
            f"max_retries must be an integer >= 0 (not a bool), got {value!r}."
        )
    return value


def _validate_retry_delay(name: str, value: object) -> float:
    """Reject bools, non-numbers, negatives, and non-finite retry delays."""
    seconds = math.inf
    if not isinstance(value, bool) and isinstance(value, (int, float)):
        try:
            seconds = float(value)
        except (OverflowError, TypeError, ValueError):
            seconds = math.inf
    if not math.isfinite(seconds) or seconds < 0:
        raise ConfigurationError(
            f"{name} must be a finite number of seconds >= 0 (not a bool), got {value!r}."
        )
    return seconds


def _validate_reasoning_effort(value: str | None, provider: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value or value != value.strip():
        raise ConfigurationError(
            "reasoning_effort must be None or a non-empty string without surrounding whitespace."
        )
    if provider == "openai" and value not in _OPENAI_REASONING_EFFORTS:
        raise ConfigurationError(
            f"OpenAI reasoning_effort must be one of {', '.join(_OPENAI_REASONING_EFFORTS)} or None."
        )
    return value


class OpenAIEngine(BaseEngine):
    """Universal OpenAI-compatible API engine powered by async httpx.

    Leave ``reasoning_effort`` at ``None`` to omit it from requests. A string such as
    ``"none"`` applies to every request from this engine, with or without tools.
    Validation uses ``provider`` even when you override ``base_url``.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        provider: str = "openai",
        timeout: float = 60.0,
        http_client: httpx.AsyncClient | None = None,
        *,
        attempt_timeout_seconds: float | None = None,
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 10.0,
        reasoning_effort: str | None = None,
    ) -> None:
        provider_key = provider.lower().strip()
        preset = PROVIDER_PRESETS.get(provider_key, {})
        env_base_url = os.environ.get(f"{provider_key.upper()}_BASE_URL")
        if provider_key not in PROVIDER_PRESETS and not base_url and not env_base_url:
            supported_presets = ", ".join(sorted(PROVIDER_PRESETS.keys()))
            raise ConfigurationError(
                f"Unsupported OpenAI-compatible provider {provider!r} without an explicit base_url. "
                f"Supported preset providers: {supported_presets}."
            )
        self.provider = provider_key
        self.base_url = (
            base_url
            or env_base_url
            or preset.get("base_url", "https://api.openai.com/v1")
        ).rstrip("/")

        env_key_name = preset.get("env_key", f"{provider_key.upper()}_API_KEY")
        self._env_key_name = env_key_name

        self.api_key: str | None
        if api_key is None and _is_local_base_url(self.base_url):
            # For local services (Ollama, LM Studio, vLLM on localhost), do not leak global cloud API keys
            self.api_key = (
                os.environ.get(env_key_name)
                if self.provider in ("ollama", "gemma")
                else None
            ) or "ollama"
        else:
            # The env key of the declared provider goes only to that provider's
            # official endpoint, never to another preset's URL or a custom one.
            self.api_key = _resolve_api_key(
                api_key,
                self.base_url,
                official_base_url=preset.get("base_url", "https://api.openai.com/v1"),
                env_key=env_key_name,
            )
        self.timeout = timeout
        self.attempt_timeout_seconds = _validate_attempt_timeout_seconds(attempt_timeout_seconds)
        self.max_retries = _validate_max_retries(max_retries)
        self.base_delay = _validate_retry_delay("base_delay", base_delay)
        self.max_delay = _validate_retry_delay("max_delay", max_delay)
        self.reasoning_effort = _validate_reasoning_effort(reasoning_effort, self.provider)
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

    def _tool_call_id(self, call_id: str) -> str:
        """The history's tool-call ID, unless OpenAI would reject it (e.g. one from another provider)."""
        if self.provider != "openai" or 0 < len(call_id) <= _OPENAI_MAX_TOOL_CALL_ID_LENGTH:
            return call_id
        return replacement_tool_call_id(call_id)

    def _format_history_to_messages(
        self,
        instructions: str | None,
        history: list[Message],
    ) -> list[dict[str, Any]]:
        """Convert chatflow Message objects into OpenAI messages array."""
        messages: list[dict[str, Any]] = []

        if instructions:
            messages.append({"role": "system", "content": instructions})

        for msg in history:
            if msg.role == Role.USER and msg.content:
                messages.append({"role": "user", "content": msg.content})

            elif msg.role == Role.SYSTEM and msg.content:
                # System messages added to the session keep their place in the conversation.
                messages.append({"role": "system", "content": msg.content})

            elif msg.role == Role.MODEL:
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.content or "",
                }
                if msg.tool_calls:
                    formatted_calls = []
                    for call in msg.tool_calls:
                        formatted_calls.append({
                            "id": self._tool_call_id(call.id),
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(call.args),
                            },
                        })
                    assistant_msg["tool_calls"] = formatted_calls
                messages.append(assistant_msg)

            elif msg.role == Role.TOOL and msg.tool_results:
                for res in msg.tool_results:
                    content_str = encode_tool_content(res.content)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": self._tool_call_id(res.tool_call_id),
                        "name": res.name,
                        "content": content_str,
                    })

        return messages

    async def generate_turn_async(
        self,
        agent: "Agent",
        history: list[Message],
    ) -> EngineTurnResult:
        """Execute chat completion against an OpenAI-compatible endpoint."""
        # Only an official endpoint without api_key and without its environment variable
        # leaves the key as None (#314). api_key="" is an explicit choice to send no
        # credential, and local and custom endpoints never reach this state.
        if self.api_key is None:
            raise ProviderError(
                f"{self.provider.upper()} API key is not configured. Set the "
                f"{self._env_key_name} environment variable or pass api_key "
                "(api_key='' sends no credential)."
            )
        messages = self._format_history_to_messages(agent.get_instructions(), history)
        all_tools = agent.get_all_tools()

        payload: dict[str, Any] = {
            "model": agent.model,
            "messages": messages,
        }
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort

        if all_tools:
            openai_tools = []
            for t in all_tools:
                parameters = _lowercase_schema_types(t.to_openai_parameters())
                openai_tools.append({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": parameters,
                    },
                })
            payload["tools"] = openai_tools
            payload["tool_choice"] = "auto"

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            _validate_header_secret(self.api_key, label=f"{self.provider.upper()} API key")
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/chat/completions"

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
                            f"{self.provider.upper()} HTTP client could not be created "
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
                            f"{self.provider.upper()} HTTP client could not be created "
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
                # the credential must not be replayed to whatever host a 3xx names.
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
                        f"{self.provider.upper()} API request was redirected (HTTP {resp.status_code}). "
                        "Redirects are not followed; set base_url to the final endpoint."
                    )
                if resp.status_code in (429, 500, 502, 503, 504):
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

                        import random
                        base = parsed_delay if parsed_delay is not None else self.base_delay * (2 ** retries)
                        delay = min(self.max_delay, base + random.uniform(0.0, 0.25 * base))
                        logger.warning(
                            f"{self.provider.upper()} returned HTTP {resp.status_code}. Retrying in {delay:.2f}s (attempt {retries + 1}/{self.max_retries})..."
                        )
                        retry_delay = delay
                    else:
                        raise ProviderError(
                            f"{self.provider.upper()} API request failed ({resp.status_code}): "
                            f"{_sanitize_error_body(resp.text, self._secrets())}"
                        )

                if retry_delay is None and resp.status_code >= 400:
                    raise ProviderError(
                        f"{self.provider.upper()} API request failed ({resp.status_code}): "
                        f"{_sanitize_error_body(resp.text, self._secrets())}"
                    )
                if retry_delay is None and resp.status_code < 400:
                    try:
                        data = resp.json()
                    except ValueError as err:
                        failure = ProviderError(
                            f"{self.provider.upper()} returned a malformed response: "
                            f"{self._redact(_describe(err))}"
                        )
            except asyncio.TimeoutError:
                failure = ProviderError(
                    f"{self.provider.upper()} API request timed out after "
                    f"{self.attempt_timeout_seconds}s (TimeoutError)."
                )
            except (httpx.ConnectError, httpx.ConnectTimeout) as net_err:
                reason = self._redact(_describe(net_err))
                if retries < self.max_retries:
                    import random
                    base = self.base_delay * (2 ** retries)
                    delay = min(self.max_delay, base + random.uniform(0.0, 0.25 * base))
                    logger.warning(
                        f"{self.provider.upper()} connect error ({type(net_err).__name__}): {reason}. Retrying in {delay:.2f}s..."
                    )
                    retry_delay = delay
                else:
                    failure = ProviderError(
                        f"{self.provider.upper()} connection error ({type(net_err).__name__}): {reason}"
                    )
            except httpx.RequestError as err:
                failure = ProviderError(
                    f"{self.provider.upper()} connection error ({type(err).__name__}): "
                    f"{self._redact(_describe(err))}"
                )
            except httpx.InvalidURL as err:
                failure = ProviderError(
                    f"{self.provider.upper()} request URL is invalid: {self._redact(_describe(err))}"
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
                f"{self.provider.upper()} returned a malformed response: "
                f"expected a JSON object, got {type(data).__name__}"
            )
        choices = data.get("choices", [])
        if not isinstance(choices, list):
            raise ProviderError(
                f"{self.provider.upper()} returned a malformed response: "
                "'choices' is not a list"
            )
        usage = _extract_usage(data)
        if not choices:
            return EngineTurnResult(text="", raw_response=data, usage=usage)
        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise ProviderError(
                f"{self.provider.upper()} returned a malformed response: "
                "'choices[0]' is not an object"
            )
        choice_msg = first_choice.get("message", {})
        if not isinstance(choice_msg, dict):
            raise ProviderError(
                f"{self.provider.upper()} returned a malformed response: "
                "'message' is not an object"
            )
        text_content = choice_msg.get("content")
        if text_content is not None and not isinstance(text_content, str):
            raise ProviderError(
                f"{self.provider.upper()} returned a malformed response: "
                "'message.content' is not a string or null"
            )
        raw_tool_calls = choice_msg.get("tool_calls") or []
        if not isinstance(raw_tool_calls, list):
            raise ProviderError(
                f"{self.provider.upper()} returned a malformed response: "
                "'tool_calls' is not a list"
            )

        extracted_calls: list[ToolCall] = []
        for tc in raw_tool_calls:
            if not isinstance(tc, dict):
                raise ProviderError(
                    f"{self.provider.upper()} returned a malformed response: "
                    "a tool call is not an object"
                )
            raw_id = tc.get("id")
            if raw_id is None:
                call_id = _synthetic_tool_call_id()
            elif not isinstance(raw_id, str):
                raise ProviderError(
                    f"{self.provider.upper()} returned a malformed response: "
                    "a tool call's id is not a string"
                )
            elif not raw_id.strip():
                call_id = _synthetic_tool_call_id()
            else:
                call_id = raw_id
            func_data = tc.get("function", {})
            if not isinstance(func_data, dict):
                raise ProviderError(
                    f"{self.provider.upper()} returned a malformed response: "
                    "a tool call's 'function' is not an object"
                )
            func_name = func_data.get("name", "")
            if not isinstance(func_name, str):
                raise ProviderError(
                    f"{self.provider.upper()} returned a malformed response: "
                    "a tool call's function name is not a string"
                )
            if not func_name.strip():
                raise ProviderError(
                    f"{self.provider.upper()} returned a malformed response: "
                    "a tool call's function name is empty"
                )
            raw_args = func_data.get("arguments", "{}")

            parsed_args: dict[str, Any] = {}
            if isinstance(raw_args, str):
                try:
                    parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    parsed_args = {"raw_input": raw_args}
            elif isinstance(raw_args, dict):
                parsed_args = raw_args
            else:
                parsed_args = {"raw_input": str(raw_args)}
            if not isinstance(parsed_args, dict):
                parsed_args = {"raw_input": raw_args}

            extracted_calls.append(ToolCall(id=call_id, name=func_name, args=parsed_args))

        self._check_finish_reason(
            first_choice.get("finish_reason"),
            has_text=bool(text_content),
            has_tool_calls=bool(extracted_calls),
        )

        return EngineTurnResult(
            text=text_content,
            tool_calls=extracted_calls,
            raw_response=data,
            usage=usage,
        )

    def _check_finish_reason(
        self, finish_reason: object, *, has_text: bool, has_tool_calls: bool
    ) -> None:
        """Raise or warn according to ``finish_reason`` (#310); messages carry no content."""
        name = self.provider.upper()
        if finish_reason is None:
            return
        if not isinstance(finish_reason, str):
            logger.warning(
                "%s returned a non-string finish_reason (%s); using the response as returned.",
                name,
                type(finish_reason).__name__,
            )
            return
        if finish_reason in _NORMAL_FINISH_REASONS:
            return
        if finish_reason in _DISCARDED_FINISH_REASONS:
            raise ProviderError(
                f"{name} did not return a usable response (finish_reason={finish_reason}); "
                "the response was discarded."
            )
        if finish_reason in _TRUNCATED_FINISH_REASONS:
            if has_tool_calls:
                raise ProviderError(
                    f"{name} response was cut off (finish_reason={finish_reason}) while "
                    "requesting tool calls; no tool was run."
                )
            if not has_text:
                raise ProviderError(
                    f"{name} response was cut off (finish_reason={finish_reason}) with no content."
                )
            logger.warning(
                "%s response stopped early (finish_reason=%s); output may be truncated.",
                name,
                finish_reason,
            )
            return
        logger.warning(
            "%s returned an unhandled finish_reason=%r; using the response as returned.",
            name,
            finish_reason[:60],
        )


def _extract_usage(data: dict[str, Any]) -> TurnUsage | None:
    """Extract optional token usage metadata from an OpenAI-compatible response payload."""
    raw_usage = data.get("usage")
    if not isinstance(raw_usage, dict) or not raw_usage:
        return None
    details = raw_usage.get("completion_tokens_details")
    reasoning_tokens = (
        _optional_non_negative_int(details, "reasoning_tokens")
        if isinstance(details, dict)
        else None
    )
    return TurnUsage(
        input_tokens=_optional_non_negative_int(raw_usage, "prompt_tokens"),
        output_tokens=_optional_non_negative_int(raw_usage, "completion_tokens"),
        total_tokens=_optional_non_negative_int(raw_usage, "total_tokens"),
        reasoning_tokens=reasoning_tokens,
        raw=raw_usage,
    )
