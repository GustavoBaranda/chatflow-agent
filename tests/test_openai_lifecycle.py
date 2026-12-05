"""Lifecycle and connection-pooling tests for OpenAIEngine inside and outside Runner scopes (#219 Stage 2)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest

from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines import _http_pool as http_pool_module
from chatflow_agent.core.engines.openai_compatible import OpenAIEngine
from chatflow_agent.core.memory import SessionStore
from chatflow_agent.core.runner import Runner
from chatflow_agent.exceptions import ProviderError
from chatflow_agent.types import Message, Role

API_KEY = "sk-openai-lifecycle-test"


def _openai_json(text: str = "ok") -> dict[str, Any]:
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def _openai_tool_call_json(name: str, args: dict[str, Any], call_id: str = "call_1") -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                    ],
                }
            }
        ]
    }


def _agent(**kwargs: Any) -> Agent:
    kwargs.setdefault("name", "Bot")
    kwargs.setdefault("instructions", "Reply briefly.")
    kwargs.setdefault("model", "gpt-4o-mini")
    return Agent(**kwargs)


class KeepAliveServer:
    """Async loopback HTTP/1.1 keep-alive server counting TCP connections and requests."""

    def __init__(self, body_factory: Any = None) -> None:
        self.body_factory = body_factory or (lambda n: json.dumps(_openai_json(f"reply-{n}")).encode("utf-8"))
        self.connection_count = 0
        self.request_count = 0
        self._server: asyncio.AbstractServer | None = None
        self.base_url = ""

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self.connection_count += 1
        try:
            while True:
                try:
                    header_bytes = await reader.readuntil(b"\r\n\r\n")
                except (asyncio.IncompleteReadError, ConnectionError, OSError):
                    break
                content_length = 0
                for line in header_bytes.decode("latin-1").split("\r\n")[1:]:
                    if line.lower().startswith("content-length:"):
                        content_length = int(line.split(":", 1)[1].strip())
                        break
                if content_length:
                    await reader.readexactly(content_length)

                self.request_count += 1
                body: bytes = self.body_factory(self.request_count)
                writer.write(
                    f"HTTP/1.1 200 OK\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n"
                    f"Connection: keep-alive\r\n\r\n".encode("ascii")
                    + body
                )
                await writer.drain()
        except (asyncio.CancelledError, ConnectionError, OSError):
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except OSError:
                pass

    @asynccontextmanager
    async def run(self) -> AsyncIterator[KeepAliveServer]:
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


async def test_scope_reuses_one_pooled_client_across_turns_and_tool_iterations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def lookup(order_id: str) -> str:
        """Look up an order."""
        return f"shipped:{order_id}"

    replies = iter([
        _openai_tool_call_json("lookup", {"order_id": "A1"}),
        _openai_json("Shipped."),
        _openai_json("Second."),
    ])
    pooled_clients: list[httpx.AsyncClient] = []
    attempt_clients: list[httpx.AsyncClient] = []
    seen_timeouts: list[Any] = []
    real_async_client = httpx.AsyncClient

    class RecordingPooledClient(httpx.AsyncClient):
        async def post(self, *args: Any, **kwargs: Any) -> httpx.Response:
            seen_timeouts.append(kwargs.get("timeout"))
            return await super().post(*args, **kwargs)

    def make_pooled() -> httpx.AsyncClient:
        client = RecordingPooledClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json=next(replies)))
        )
        pooled_clients.append(client)
        return client

    def spy_attempt(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        client = real_async_client(*args, **kwargs)
        attempt_clients.append(client)
        return client

    monkeypatch.setattr(http_pool_module, "_new_pooled_client", make_pooled)
    monkeypatch.setattr(httpx, "AsyncClient", spy_attempt)

    engine = OpenAIEngine(api_key=API_KEY, timeout=42.0)
    runner = Runner(_agent(tools=[lookup]), session_store=SessionStore(), engine=engine)

    async with runner:
        assert pooled_clients == []  # lazy creation
        first = await runner.run_async("s1", "Where is A1?")
        second = await runner.run_async("s1", "again")

    assert first.content == "Shipped."
    assert first.tool_calls_executed == ["lookup"]
    assert second.content == "Second."
    assert attempt_clients == []
    assert len(pooled_clients) == 1
    assert pooled_clients[0].is_closed is True
    assert seen_timeouts == [42.0, 42.0, 42.0]
    assert runner._client_pools == {}


async def test_loopback_scope_reuses_one_tcp_connection_and_outside_scope_opens_per_attempt(
    no_proxy_env: None,
) -> None:
    server = KeepAliveServer()
    async with server.run():
        engine = OpenAIEngine(api_key=API_KEY, base_url=server.base_url, timeout=5.0)
        runner = Runner(_agent(), session_store=SessionStore(), engine=engine)

        # Inside async with runner: 3 turns reuse 1 keep-alive TCP connection.
        async with runner:
            r1 = await runner.run_async("s1", "one")
            r2 = await runner.run_async("s1", "two")
            r3 = await runner.run_async("s2", "three")

        assert (r1.content, r2.content, r3.content) == ("reply-1", "reply-2", "reply-3")
        assert server.request_count == 3
        assert server.connection_count == 1
        assert runner._client_pools == {}

        # Outside async with runner: each attempt opens and closes its own client.
        r4 = await runner.run_async("s1", "four")
        r5 = await runner.run_async("s1", "five")

        assert (r4.content, r5.content) == ("reply-4", "reply-5")
        assert server.request_count == 5
        assert server.connection_count == 3


def test_sync_run_reuses_one_pooled_client_and_closes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pooled_clients: list[httpx.AsyncClient] = []

    def make_pooled() -> httpx.AsyncClient:
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json=_openai_json("sync-ok")))
        )
        pooled_clients.append(client)
        return client

    monkeypatch.setattr(http_pool_module, "_new_pooled_client", make_pooled)
    runner = Runner(_agent(), session_store=SessionStore(), engine=OpenAIEngine(api_key=API_KEY))

    res = runner.run("s1", "hi")
    assert res.content == "sync-ok"
    assert len(pooled_clients) == 1
    assert pooled_clients[0].is_closed is True
    assert runner._client_pools == {}


async def test_pooled_client_does_not_carry_cookies_between_openai_engines(
    monkeypatch: pytest.MonkeyPatch, no_proxy_env: None
) -> None:
    seen: list[httpx.Request] = []

    async def set_cookie(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200, json=_openai_json("ok"), headers={"Set-Cookie": "gw_session=tenant-a; Path=/"}
        )

    real_factory = http_pool_module._new_pooled_client

    def pooled_with_mock_transport() -> httpx.AsyncClient:
        client = real_factory()
        client._transport = httpx.MockTransport(set_cookie)
        return client

    monkeypatch.setattr(http_pool_module, "_new_pooled_client", pooled_with_mock_transport)
    runner = Runner(_agent(), session_store=SessionStore(), engine=OpenAIEngine(api_key="key-a"))

    async with runner:
        await runner.run_async("s1", "first")
        lent = runner._client_pool_for_running_loop()
        token = http_pool_module._lent_pool.set(lent)
        try:
            await OpenAIEngine(api_key="key-b").generate_turn_async(
                _agent(), [Message(role=Role.USER, content="second")]
            )
        finally:
            http_pool_module._lent_pool.reset(token)

    assert len(seen) == 2
    assert seen[0].headers["authorization"] == "Bearer key-a"
    assert seen[1].headers["authorization"] == "Bearer key-b"
    assert "cookie" not in seen[1].headers


async def test_injected_client_is_used_in_and_out_of_scopes_and_never_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pooled_called = False

    def fail_if_pooled() -> httpx.AsyncClient:
        nonlocal pooled_called
        pooled_called = True
        return httpx.AsyncClient()

    monkeypatch.setattr(http_pool_module, "_new_pooled_client", fail_if_pooled)

    seen_timeouts: list[Any] = []

    class TrackingInjectedClient(httpx.AsyncClient):
        async def post(self, *args: Any, **kwargs: Any) -> httpx.Response:
            seen_timeouts.append(kwargs.get("timeout"))
            return await super().post(*args, **kwargs)

    async with TrackingInjectedClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=_openai_json("injected"))),
        timeout=12.0,
    ) as injected:
        engine = OpenAIEngine(api_key=API_KEY, timeout=99.0, http_client=injected)
        runner = Runner(_agent(), session_store=SessionStore(), engine=engine)

        async with runner:
            r1 = await runner.run_async("s1", "in-scope")
        assert r1.content == "injected"
        assert injected.is_closed is False

        r2 = await runner.run_async("s1", "out-of-scope")
        assert r2.content == "injected"
        assert injected.is_closed is False

    assert pooled_called is False
    # Injected client keeps its own timeout (no per-request timeout kwarg passed).
    assert seen_timeouts == [None, None]


async def test_retry_releases_pool_before_backoff_and_reuses_pool_for_next_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0
    in_use_during_sleep: list[int] = []
    pooled_clients: list[httpx.AsyncClient] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(500, json={"error": "transient"})
        return httpx.Response(200, json=_openai_json("recovered"))

    def make_pooled() -> httpx.AsyncClient:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        pooled_clients.append(client)
        return client

    monkeypatch.setattr(http_pool_module, "_new_pooled_client", make_pooled)

    engine = OpenAIEngine(api_key=API_KEY)
    engine.base_delay = 0.01
    runner = Runner(_agent(), session_store=SessionStore(), engine=engine)

    real_sleep = asyncio.sleep

    async def observing_sleep(delay: float) -> None:
        pool = runner._client_pool_for_running_loop()
        assert pool is not None
        in_use_during_sleep.append(pool._in_use)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", observing_sleep)

    async with runner:
        res = await runner.run_async("s1", "retry me")

    assert res.content == "recovered"
    assert attempts == 2
    assert in_use_during_sleep == [0]
    assert len(pooled_clients) == 1
    assert pooled_clients[0].is_closed is True


async def test_attempt_timeout_and_cancellation_release_pool_and_preserve_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered = asyncio.Event()
    mode = "hang"
    pooled_clients: list[httpx.AsyncClient] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if mode == "hang":
            entered.set()
            await asyncio.Event().wait()
        return httpx.Response(200, json=_openai_json("after-error"))

    def make_pooled() -> httpx.AsyncClient:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        pooled_clients.append(client)
        return client

    monkeypatch.setattr(http_pool_module, "_new_pooled_client", make_pooled)

    engine = OpenAIEngine(api_key=API_KEY, attempt_timeout_seconds=0.05)
    runner = Runner(_agent(), session_store=SessionStore(), engine=engine)

    async with runner:
        # 1. attempt_timeout_seconds expires -> ProviderError, pool released and still usable.
        with pytest.raises(ProviderError, match="TimeoutError"):
            await runner.run_async("s1", "slow")
        pool = runner._client_pool_for_running_loop()
        assert pool is not None
        assert pool._in_use == 0
        assert pooled_clients[0].is_closed is False

        # 2. External cancellation -> CancelledError, pool released and still usable.
        entered.clear()
        engine.attempt_timeout_seconds = 5.0
        task = asyncio.create_task(runner.run_async("s1", "cancel-me"))
        await asyncio.wait_for(entered.wait(), timeout=5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert pool._in_use == 0
        assert pooled_clients[0].is_closed is False

        # 3. Subsequent turn succeeds on the same pooled client.
        mode = "ok"
        res = await runner.run_async("s1", "recover")
        assert res.content == "after-error"

    assert len(pooled_clients) == 1
    assert pooled_clients[0].is_closed is True


async def test_lent_pool_from_another_loop_falls_back_to_per_attempt_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_attempt: list[httpx.AsyncClient] = []
    real_async_client = httpx.AsyncClient

    def spy_attempt(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        client = real_async_client(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json=_openai_json("fallback")))
        )
        created_attempt.append(client)
        return client

    monkeypatch.setattr(httpx, "AsyncClient", spy_attempt)

    # Create a pool whose .loop does not match the running loop.
    other_loop = asyncio.new_event_loop()
    try:
        foreign_pool = http_pool_module._ClientPool()
        foreign_pool.loop = other_loop
        token = http_pool_module._lent_pool.set(foreign_pool)
        try:
            engine = OpenAIEngine(api_key=API_KEY)
            result = await engine.generate_turn_async(
                _agent(), [Message(role=Role.USER, content="hi")]
            )
        finally:
            http_pool_module._lent_pool.reset(token)
    finally:
        other_loop.close()

    assert result.text == "fallback"
    assert len(created_attempt) == 1
    assert created_attempt[0].is_closed is True


async def test_pooled_client_creation_error_raises_redacted_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_factory() -> httpx.AsyncClient:
        raise ValueError("bad proxy http://user:secret@proxy.internal")

    monkeypatch.setattr(http_pool_module, "_new_pooled_client", broken_factory)
    runner = Runner(_agent(), session_store=SessionStore(), engine=OpenAIEngine(api_key=API_KEY))

    async with runner:
        with pytest.raises(ProviderError, match="HTTP client could not be created") as exc_info:
            await runner.run_async("s1", "hi")

    assert "secret" not in str(exc_info.value)
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None
