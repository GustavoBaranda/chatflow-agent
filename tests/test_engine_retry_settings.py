"""Keyword-only retry settings on OpenAIEngine and AnthropicEngine (#241)."""

from __future__ import annotations

import asyncio
import inspect
import math
from typing import Any, Literal

import httpx
import pytest

from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines import _http_pool as http_pool_module
from chatflow_agent.core.engines.anthropic import AnthropicEngine
from chatflow_agent.core.engines.openai_compatible import OpenAIEngine
from chatflow_agent.core.memory import SessionStore
from chatflow_agent.core.runner import Runner
from chatflow_agent.exceptions import ConfigurationError, ProviderError
from chatflow_agent.types import Message, Role

EngineKind = Literal["openai", "anthropic"]
API_KEY = "sk-retry-settings-test"


def _agent(kind: EngineKind) -> Agent:
    model = "gpt-4o-mini" if kind == "openai" else "claude-3-5-sonnet-latest"
    return Agent(name="Tester", instructions="Reply briefly.", model=model)


def _history() -> list[Message]:
    return [Message(role=Role.USER, content="hello")]


def _ok_json(kind: EngineKind, text: str = "ok") -> dict[str, Any]:
    if kind == "openai":
        return {"choices": [{"message": {"role": "assistant", "content": text}}]}
    return {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn"}


def _status_for(kind: EngineKind) -> int:
    return 500 if kind == "openai" else 529


def _make_engine(
    kind: EngineKind,
    *,
    http_client: httpx.AsyncClient | None = None,
    **kwargs: Any,
) -> OpenAIEngine | AnthropicEngine:
    if kind == "openai":
        return OpenAIEngine(api_key=API_KEY, http_client=http_client, **kwargs)
    return AnthropicEngine(api_key=API_KEY, http_client=http_client, **kwargs)


def _record_sleep(monkeypatch: pytest.MonkeyPatch, delays: list[float]) -> None:
    async def observing_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", observing_sleep)


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
def test_retry_settings_default_to_the_existing_values(kind: EngineKind) -> None:
    engine = _make_engine(kind)
    assert engine.max_retries == 3
    assert engine.base_delay == 1.0
    assert engine.max_delay == 10.0


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
def test_retry_settings_accept_custom_keyword_values(kind: EngineKind) -> None:
    engine = _make_engine(kind, max_retries=0, base_delay=1, max_delay=0)
    assert engine.max_retries == 0
    assert engine.base_delay == 1.0
    assert engine.max_delay == 0.0
    large = _make_engine(kind, max_retries=10**6, base_delay=0.25, max_delay=4.5)
    assert large.max_retries == 10**6
    assert large.base_delay == 0.25
    assert large.max_delay == 4.5


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
def test_retry_settings_are_keyword_only(kind: EngineKind) -> None:
    signature = inspect.signature(OpenAIEngine if kind == "openai" else AnthropicEngine)
    for name in ("max_retries", "base_delay", "max_delay"):
        assert signature.parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
    with pytest.raises(TypeError):
        if kind == "openai":
            OpenAIEngine(API_KEY, "http://127.0.0.1:9/v1", "openai", 60.0, None, 1)  # type: ignore[misc]
        else:
            AnthropicEngine(API_KEY, "http://127.0.0.1:9/v1", "2023-06-01", 60.0, None, 1)  # type: ignore[misc]


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
async def test_existing_positional_calls_keep_the_default_retry_settings(kind: EngineKind) -> None:
    client = httpx.AsyncClient()
    try:
        if kind == "openai":
            engine: OpenAIEngine | AnthropicEngine = OpenAIEngine(
                API_KEY, "http://127.0.0.1:9/v1", "openai", 12.0, client
            )
            assert engine.provider == "openai"
        else:
            engine = AnthropicEngine(
                API_KEY, "http://127.0.0.1:9/v1", "2023-06-01", 12.0, client
            )
            assert engine.anthropic_version == "2023-06-01"
        assert engine.timeout == 12.0
        assert engine._external_client is client
        assert engine.max_retries == 3
        assert engine.base_delay == 1.0
        assert engine.max_delay == 10.0
        assert client.is_closed is False
    finally:
        await client.aclose()


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
@pytest.mark.parametrize(
    "bad_retries",
    [True, False, -1, 1.5, 1.0, "3", None],
)
def test_invalid_max_retries_raise_configuration_error(
    kind: EngineKind, bad_retries: object
) -> None:
    with pytest.raises(ConfigurationError, match="max_retries"):
        _make_engine(kind, max_retries=bad_retries)


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
@pytest.mark.parametrize("name", ["base_delay", "max_delay"])
@pytest.mark.parametrize(
    "bad_delay",
    [True, False, -1, -0.1, math.nan, math.inf, -math.inf, "1.0", None, 10**400],
)
def test_invalid_retry_delays_raise_configuration_error(
    kind: EngineKind, name: str, bad_delay: object
) -> None:
    with pytest.raises(ConfigurationError, match=name):
        _make_engine(kind, **{name: bad_delay})


def _install_handler(
    monkeypatch: pytest.MonkeyPatch,
    handler: Any,
    created: list[httpx.AsyncClient] | None = None,
    events: list[str] | None = None,
) -> None:
    real_client = httpx.AsyncClient

    class RecordingClient(real_client):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            if created is not None:
                created.append(self)

        async def aclose(self) -> None:
            if events is not None:
                events.append("close")
            await super().aclose()

    def factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(handler)
        return RecordingClient(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", factory)


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
@pytest.mark.parametrize("failure", ["status", "connect"])
async def test_max_retries_limits_status_and_connect_retries(
    monkeypatch: pytest.MonkeyPatch, kind: EngineKind, failure: str
) -> None:
    attempts = 0
    delays: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if failure == "connect":
            raise httpx.ConnectError("connection refused")
        return httpx.Response(_status_for(kind), json={"error": "transient"})

    _install_handler(monkeypatch, handler)
    _record_sleep(monkeypatch, delays)
    engine = _make_engine(kind, max_retries=2, base_delay=0.0, max_delay=0.0)

    with pytest.raises(ProviderError):
        await engine.generate_turn_async(_agent(kind), _history())

    assert attempts == 3
    assert delays == [0.0, 0.0]


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
async def test_zero_max_retries_does_not_sleep(
    monkeypatch: pytest.MonkeyPatch, kind: EngineKind
) -> None:
    attempts = 0
    delays: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(_status_for(kind), json={"error": "transient"})

    _install_handler(monkeypatch, handler)
    _record_sleep(monkeypatch, delays)
    engine = _make_engine(kind, max_retries=0, base_delay=1.0, max_delay=10.0)

    with pytest.raises(ProviderError):
        await engine.generate_turn_async(_agent(kind), _history())

    assert attempts == 1
    assert delays == []


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
@pytest.mark.parametrize("failure", ["status", "connect"])
async def test_custom_base_delay_drives_exponential_backoff(
    monkeypatch: pytest.MonkeyPatch, kind: EngineKind, failure: str
) -> None:
    attempts = 0
    delays: list[float] = []
    base_delay = 0.4

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            if failure == "connect":
                raise httpx.ConnectError("connection refused")
            return httpx.Response(_status_for(kind), json={"error": "transient"})
        return httpx.Response(200, json=_ok_json(kind, "recovered"))

    _install_handler(monkeypatch, handler)
    _record_sleep(monkeypatch, delays)
    engine = _make_engine(kind, max_retries=2, base_delay=base_delay, max_delay=10.0)
    result = await engine.generate_turn_async(_agent(kind), _history())

    assert result.text == "recovered"
    assert attempts == 3
    assert base_delay <= delays[0] <= base_delay * 1.25
    assert base_delay * 2 <= delays[1] <= base_delay * 2 * 1.25


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
@pytest.mark.parametrize("failure", ["status", "connect"])
async def test_max_delay_caps_status_and_connect_backoff(
    monkeypatch: pytest.MonkeyPatch, kind: EngineKind, failure: str
) -> None:
    attempts = 0
    delays: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            if failure == "connect":
                raise httpx.ConnectError("connection refused")
            return httpx.Response(
                _status_for(kind),
                json={"error": "transient"},
                headers={"Retry-After": "30"},
            )
        return httpx.Response(200, json=_ok_json(kind, "recovered"))

    _install_handler(monkeypatch, handler)
    _record_sleep(monkeypatch, delays)
    engine = _make_engine(kind, max_retries=1, base_delay=5.0, max_delay=0.3)
    result = await engine.generate_turn_async(_agent(kind), _history())

    assert result.text == "recovered"
    assert attempts == 2
    assert delays == [0.3]


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
@pytest.mark.parametrize("failure", ["status", "connect"])
async def test_custom_retries_still_close_fallback_clients_before_backoff(
    monkeypatch: pytest.MonkeyPatch, kind: EngineKind, failure: str
) -> None:
    attempts = 0
    events: list[str] = []
    created: list[httpx.AsyncClient] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            if failure == "connect":
                raise httpx.ConnectError("connection refused")
            return httpx.Response(_status_for(kind), json={"error": "transient"})
        return httpx.Response(200, json=_ok_json(kind, "recovered"))

    _install_handler(monkeypatch, handler, created, events)

    async def observing_sleep(delay: float) -> None:
        events.append("sleep")
        assert created
        assert all(client.is_closed for client in created)

    monkeypatch.setattr(asyncio, "sleep", observing_sleep)
    engine = _make_engine(kind, max_retries=1, base_delay=0.2, max_delay=1.0)
    result = await engine.generate_turn_async(_agent(kind), _history())

    assert result.text == "recovered"
    assert events == ["close", "sleep", "close"]
    assert all(client.is_closed for client in created)


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
async def test_injected_client_stays_open_with_custom_retries(
    monkeypatch: pytest.MonkeyPatch, kind: EngineKind
) -> None:
    attempts = 0
    delays: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(_status_for(kind), json={"error": "transient"})
        return httpx.Response(200, json=_ok_json(kind, "recovered"))

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    _record_sleep(monkeypatch, delays)
    engine = _make_engine(kind, http_client=client, max_retries=1, base_delay=0.0, max_delay=0.0)
    try:
        result = await engine.generate_turn_async(_agent(kind), _history())
        assert result.text == "recovered"
        assert attempts == 2
        assert delays == [0.0]
        assert client.is_closed is False
    finally:
        await client.aclose()


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
async def test_attempt_timeout_is_not_retried_when_max_retries_is_raised(
    monkeypatch: pytest.MonkeyPatch, kind: EngineKind
) -> None:
    attempts = 0
    delays: list[float] = []
    created: list[httpx.AsyncClient] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        await asyncio.Event().wait()
        return httpx.Response(200, json=_ok_json(kind))

    _install_handler(monkeypatch, handler, created)
    _record_sleep(monkeypatch, delays)
    engine = _make_engine(
        kind,
        max_retries=5,
        base_delay=0.0,
        max_delay=0.0,
        attempt_timeout_seconds=0.05,
    )

    with pytest.raises(ProviderError, match="timed out"):
        await engine.generate_turn_async(_agent(kind), _history())

    assert attempts == 1
    assert delays == []
    assert created and all(client.is_closed for client in created)


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
async def test_cancellation_during_fallback_request_still_closes_the_client(
    monkeypatch: pytest.MonkeyPatch, kind: EngineKind
) -> None:
    started = asyncio.Event()
    created: list[httpx.AsyncClient] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.Event().wait()
        return httpx.Response(200, json=_ok_json(kind))

    _install_handler(monkeypatch, handler, created)
    engine = _make_engine(kind, max_retries=4, base_delay=0.5, max_delay=2.0)
    task = asyncio.create_task(engine.generate_turn_async(_agent(kind), _history()))
    await started.wait()
    assert created and created[0].is_closed is False
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert created[0].is_closed is True


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
async def test_custom_retries_release_the_pool_before_backoff(
    monkeypatch: pytest.MonkeyPatch, kind: EngineKind
) -> None:
    attempts = 0
    events: list[str] = []
    pooled: list[httpx.AsyncClient] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(_status_for(kind), json={"error": "transient"})
        return httpx.Response(200, json=_ok_json(kind, "recovered"))

    def make_pooled() -> httpx.AsyncClient:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        pooled.append(client)
        return client

    monkeypatch.setattr(http_pool_module, "_new_pooled_client", make_pooled)
    original_release = http_pool_module._ClientPool.release

    def tracing_release(self: http_pool_module._ClientPool) -> None:
        events.append("release")
        original_release(self)

    monkeypatch.setattr(http_pool_module._ClientPool, "release", tracing_release)

    async def observing_sleep(delay: float) -> None:
        events.append("sleep")
        assert pooled and pooled[0].is_closed is False
        assert "aclose" not in events

    monkeypatch.setattr(asyncio, "sleep", observing_sleep)
    original_aclose = httpx.AsyncClient.aclose

    async def tracing_aclose(self: httpx.AsyncClient) -> None:
        events.append("aclose")
        await original_aclose(self)

    monkeypatch.setattr(httpx.AsyncClient, "aclose", tracing_aclose)

    engine = _make_engine(kind, max_retries=1, base_delay=0.2, max_delay=1.0)
    runner = Runner(_agent(kind), session_store=SessionStore(), engine=engine)
    async with runner:
        result = await runner.run_async("s1", "retry me")
        assert events == ["release", "sleep", "release"]
        assert pooled[0].is_closed is False

    assert result.content == "recovered"
    assert attempts == 2
    assert events == ["release", "sleep", "release", "aclose"]
    assert pooled[0].is_closed is True
