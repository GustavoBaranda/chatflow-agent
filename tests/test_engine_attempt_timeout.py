"""Tests for optional total per-attempt HTTP timeout on OpenAIEngine and AnthropicEngine (#237)."""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

import httpx
import pytest

from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines.anthropic import AnthropicEngine
from chatflow_agent.core.engines.openai_compatible import OpenAIEngine
from chatflow_agent.exceptions import ConfigurationError, ProviderError
from chatflow_agent.types import Message, Role

EngineKind = Literal["openai", "anthropic"]
SECRET_KEY = "sk-test-secret-do-not-leak"


def _openai_payload(text: str = "trickled ok") -> bytes:
    return json.dumps(
        {"choices": [{"message": {"role": "assistant", "content": text}}]}
    ).encode("utf-8")


def _anthropic_payload(text: str = "trickled ok") -> bytes:
    return json.dumps(
        {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn"}
    ).encode("utf-8")


def _payload_for(kind: EngineKind, text: str = "trickled ok") -> bytes:
    return _openai_payload(text) if kind == "openai" else _anthropic_payload(text)


def _agent_for(kind: EngineKind) -> Agent:
    model = "gpt-4o-mini" if kind == "openai" else "claude-3-5-sonnet-latest"
    return Agent(name="Tester", instructions="Reply briefly.", model=model)


def _history() -> list[Message]:
    return [Message(role=Role.USER, content="hello")]


def _make_engine(
    kind: EngineKind,
    *,
    base_url: str,
    timeout: float = 5.0,
    http_client: httpx.AsyncClient | None = None,
    attempt_timeout_seconds: float | None = None,
) -> OpenAIEngine | AnthropicEngine:
    if kind == "openai":
        return OpenAIEngine(
            api_key=SECRET_KEY,
            base_url=base_url,
            timeout=timeout,
            http_client=http_client,
            attempt_timeout_seconds=attempt_timeout_seconds,
        )
    return AnthropicEngine(
        api_key=SECRET_KEY,
        base_url=base_url,
        timeout=timeout,
        http_client=http_client,
        attempt_timeout_seconds=attempt_timeout_seconds,
    )


class TrickleServer:
    """Async loopback HTTP/1.1 server that trickles body bytes or holds a request open."""

    def __init__(
        self,
        *,
        body: bytes,
        chunk_count: int = 12,
        chunk_interval: float = 0.15,
        hold_event: asyncio.Event | None = None,
        status_sequence: list[int] | None = None,
    ) -> None:
        self.body = body
        self.chunk_count = chunk_count
        self.chunk_interval = chunk_interval
        self.hold_event = hold_event
        self.status_sequence = list(status_sequence) if status_sequence else []
        self.request_count = 0
        self.chunks_sent = 0
        self.body_sent = False
        self.request_received = asyncio.Event()
        self._server: asyncio.AbstractServer | None = None
        self.base_url = ""

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            # Read HTTP request headers + Content-Length body.
            header_bytes = await reader.readuntil(b"\r\n\r\n")
            content_length = 0
            for line in header_bytes.decode("latin-1").split("\r\n")[1:]:
                if line.lower().startswith("content-length:"):
                    content_length = int(line.split(":", 1)[1].strip())
                    break
            if content_length:
                await reader.readexactly(content_length)

            self.request_count += 1
            self.request_received.set()

            if self.status_sequence:
                status = self.status_sequence.pop(0)
                if status != 200:
                    err_body = b'{"error": "transient"}'
                    writer.write(
                        f"HTTP/1.1 {status} Error\r\n"
                        f"Content-Type: application/json\r\n"
                        f"Content-Length: {len(err_body)}\r\n"
                        f"Connection: close\r\n\r\n".encode("ascii")
                        + err_body
                    )
                    await writer.drain()
                    return

            if self.hold_event is not None:
                await self.hold_event.wait()

            padding = b" " * self.chunk_count
            total_length = len(padding) + len(self.body)
            writer.write(
                f"HTTP/1.1 200 OK\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {total_length}\r\n"
                f"Connection: close\r\n\r\n".encode("ascii")
            )
            await writer.drain()

            for _ in range(self.chunk_count):
                await asyncio.sleep(self.chunk_interval)
                writer.write(b" ")
                await writer.drain()
                self.chunks_sent += 1

            writer.write(self.body)
            await writer.drain()
            self.body_sent = True
        except (
            asyncio.CancelledError,
            asyncio.IncompleteReadError,
            ConnectionError,
            BrokenPipeError,
            OSError,
        ):
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except OSError:
                pass

    @asynccontextmanager
    async def run(self) -> AsyncIterator[TrickleServer]:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        sockets = self._server.sockets
        assert sockets
        port = sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"
        try:
            yield self
        finally:
            self._server.close()
            await self._server.wait_closed()


@pytest.fixture
def no_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep loopback requests to 127.0.0.1 direct even if proxy vars exist in the shell."""
    for var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)


def test_attempt_timeout_seconds_is_keyword_only_and_defaults_to_none() -> None:
    openai_params = inspect.signature(OpenAIEngine.__init__).parameters
    assert list(openai_params.keys()) == [
        "self",
        "api_key",
        "base_url",
        "provider",
        "timeout",
        "http_client",
        "attempt_timeout_seconds",
        "max_retries",
        "base_delay",
        "max_delay",
        "reasoning_effort",
    ]
    assert openai_params["attempt_timeout_seconds"].kind is inspect.Parameter.KEYWORD_ONLY
    assert openai_params["attempt_timeout_seconds"].default is None

    anthropic_params = inspect.signature(AnthropicEngine.__init__).parameters
    assert list(anthropic_params.keys()) == [
        "self",
        "api_key",
        "base_url",
        "anthropic_version",
        "timeout",
        "http_client",
        "max_tokens",
        "attempt_timeout_seconds",
        "max_retries",
        "base_delay",
        "max_delay",
    ]
    assert anthropic_params["attempt_timeout_seconds"].kind is inspect.Parameter.KEYWORD_ONLY
    assert anthropic_params["attempt_timeout_seconds"].default is None


def test_attempt_timeout_seconds_rejects_positional_usage_and_preserves_existing_calls() -> None:
    openai_engine = OpenAIEngine("sk-key", "http://127.0.0.1:8000", "openai", 30.0, None)
    assert openai_engine.timeout == 30.0
    assert openai_engine.attempt_timeout_seconds is None

    anthropic_engine = AnthropicEngine("sk-key", "http://127.0.0.1:8000", "2023-06-01", 30.0, None)
    assert anthropic_engine.timeout == 30.0
    assert anthropic_engine.attempt_timeout_seconds is None

    with pytest.raises(TypeError):
        OpenAIEngine("sk-key", "http://127.0.0.1:8000", "openai", 30.0, None, 5.0)  # type: ignore[misc]

    with pytest.raises(TypeError):
        AnthropicEngine("sk-key", "http://127.0.0.1:8000", "2023-06-01", 30.0, None, 4096)  # type: ignore[misc]


@pytest.mark.parametrize(
    "bad_value",
    [True, False, 0, 0.0, -1, -0.5, float("nan"), float("inf"), float("-inf"), "1.0"],
)
@pytest.mark.parametrize("kind", ["openai", "anthropic"])
def test_invalid_attempt_timeout_seconds_raises_configuration_error(
    kind: EngineKind, bad_value: Any
) -> None:
    with pytest.raises(ConfigurationError, match="attempt_timeout_seconds"):
        _make_engine(
            kind,
            base_url="http://127.0.0.1:8000",
            attempt_timeout_seconds=bad_value,
        )


@pytest.mark.parametrize("good_value", [None, 1, 1.5, 0.25])
@pytest.mark.parametrize("kind", ["openai", "anthropic"])
def test_valid_attempt_timeout_seconds_values_are_accepted(
    kind: EngineKind, good_value: float | None
) -> None:
    engine = _make_engine(
        kind,
        base_url="http://127.0.0.1:8000",
        attempt_timeout_seconds=good_value,
    )
    if good_value is None:
        assert engine.attempt_timeout_seconds is None
    else:
        assert engine.attempt_timeout_seconds == float(good_value)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["openai", "anthropic"])
async def test_slow_trickle_cuts_attempt_at_attempt_timeout_seconds_without_retry(
    kind: EngineKind, no_proxy_env: None
) -> None:
    # Server trickles 1 byte every 0.15s for 12 chunks (~1.8s total).
    # httpx timeout=1.0 never fires because each chunk arrives well within 1.0s,
    # while attempt_timeout_seconds=0.35 bounds the whole HTTP attempt.
    # The cut is proven on the server side: the attempt timer and the trickle share
    # one event loop, so the 0.35s deadline expires before the 12 sequential sleeps
    # finish even when CPU load delays the loop. Wall-clock time only gets a lower
    # bound and a loose guard against a hang (#278-class flakiness under load).
    server = TrickleServer(body=_payload_for(kind), chunk_count=12, chunk_interval=0.15)
    async with server.run():
        engine = _make_engine(
            kind,
            base_url=server.base_url,
            timeout=1.0,
            attempt_timeout_seconds=0.35,
        )
        start = time.monotonic()
        with pytest.raises(ProviderError) as exc_info:
            await engine.generate_turn_async(_agent_for(kind), _history())
        elapsed = time.monotonic() - start
        chunks_sent_at_failure = server.chunks_sent
        body_sent_at_failure = server.body_sent

    assert server.request_count == 1
    assert not body_sent_at_failure
    assert chunks_sent_at_failure < server.chunk_count
    assert 0.25 <= elapsed < 30.0
    msg = str(exc_info.value)
    assert "TimeoutError" in msg
    assert "0.35s" in msg
    assert SECRET_KEY not in msg
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["openai", "anthropic"])
async def test_attempt_timeout_none_preserves_httpx_per_operation_behavior(
    kind: EngineKind, no_proxy_env: None
) -> None:
    # 5 chunks * 0.15s = ~0.75s total > httpx timeout=0.5s,
    # yet each read completes within 0.5s so with attempt_timeout_seconds=None it succeeds.
    server = TrickleServer(body=_payload_for(kind), chunk_count=5, chunk_interval=0.15)
    async with server.run():
        engine = _make_engine(
            kind,
            base_url=server.base_url,
            timeout=0.5,
            attempt_timeout_seconds=None,
        )
        start = time.monotonic()
        result = await engine.generate_turn_async(_agent_for(kind), _history())
        elapsed = time.monotonic() - start

    assert result.text == "trickled ok"
    assert server.request_count == 1
    assert elapsed >= 0.55


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["openai", "anthropic"])
async def test_cancellation_during_wait_propagates_and_closes_internal_client(
    kind: EngineKind, no_proxy_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: list[httpx.AsyncClient] = []
    real_async_client = httpx.AsyncClient

    def spy_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        client = real_async_client(*args, **kwargs)
        created.append(client)
        return client

    monkeypatch.setattr(httpx, "AsyncClient", spy_client)

    hold = asyncio.Event()
    server = TrickleServer(body=_payload_for(kind), chunk_count=0, hold_event=hold)
    async with server.run():
        engine = _make_engine(
            kind,
            base_url=server.base_url,
            timeout=10.0,
            attempt_timeout_seconds=5.0,
        )
        task = asyncio.create_task(engine.generate_turn_async(_agent_for(kind), _history()))
        try:
            await asyncio.wait_for(server.request_received.wait(), timeout=5.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            hold.set()

    assert server.request_count == 1
    assert len(created) == 1
    assert created[0].is_closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["openai", "anthropic"])
async def test_internal_client_is_closed_after_attempt_timeout(
    kind: EngineKind, no_proxy_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: list[httpx.AsyncClient] = []
    real_async_client = httpx.AsyncClient

    def spy_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        client = real_async_client(*args, **kwargs)
        created.append(client)
        return client

    monkeypatch.setattr(httpx, "AsyncClient", spy_client)

    server = TrickleServer(body=_payload_for(kind), chunk_count=12, chunk_interval=0.15)
    async with server.run():
        engine = _make_engine(
            kind,
            base_url=server.base_url,
            timeout=1.0,
            attempt_timeout_seconds=0.35,
        )
        with pytest.raises(ProviderError, match="TimeoutError"):
            await engine.generate_turn_async(_agent_for(kind), _history())

    assert server.request_count == 1
    assert len(created) == 1
    assert created[0].is_closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["openai", "anthropic"])
async def test_injected_client_is_used_and_stays_open_after_attempt_timeout(
    kind: EngineKind, no_proxy_env: None
) -> None:
    slow_server = TrickleServer(body=_payload_for(kind), chunk_count=12, chunk_interval=0.15)
    fast_server = TrickleServer(body=_payload_for(kind, "fast ok"), chunk_count=0)

    async with httpx.AsyncClient(timeout=5.0) as client:
        async with slow_server.run():
            engine = _make_engine(
                kind,
                base_url=slow_server.base_url,
                http_client=client,
                attempt_timeout_seconds=0.35,
            )
            with pytest.raises(ProviderError, match="TimeoutError"):
                await engine.generate_turn_async(_agent_for(kind), _history())

        assert slow_server.request_count == 1
        assert client.is_closed is False

        # Injected client remains usable for subsequent calls.
        async with fast_server.run():
            engine_fast = _make_engine(
                kind,
                base_url=fast_server.base_url,
                http_client=client,
                attempt_timeout_seconds=5.0,
            )
            result = await engine_fast.generate_turn_async(_agent_for(kind), _history())
        assert result.text == "fast ok"
        assert fast_server.request_count == 1
        assert client.is_closed is False


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["openai", "anthropic"])
async def test_non_timeout_http_500_still_retries_with_attempt_timeout_set(
    kind: EngineKind, no_proxy_env: None
) -> None:
    server = TrickleServer(
        body=_payload_for(kind, "recovered"),
        chunk_count=0,
        status_sequence=[500, 200],
    )
    async with server.run():
        engine = _make_engine(
            kind,
            base_url=server.base_url,
            timeout=5.0,
            attempt_timeout_seconds=5.0,
        )
        engine.base_delay = 0.01
        result = await engine.generate_turn_async(_agent_for(kind), _history())

    assert result.text == "recovered"
    assert server.request_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["openai", "anthropic"])
async def test_connect_error_still_retries_with_attempt_timeout_set(kind: EngineKind) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectError("transient connect failure", request=request)
        return httpx.Response(200, content=_payload_for(kind, "reconnected"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        engine = _make_engine(
            kind,
            base_url="http://127.0.0.1:9999",
            http_client=client,
            attempt_timeout_seconds=5.0,
        )
        engine.base_delay = 0.01
        result = await engine.generate_turn_async(_agent_for(kind), _history())

    assert result.text == "reconnected"
    assert attempts == 2
