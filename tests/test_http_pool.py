"""Unit tests for the shared per-event-loop HTTP pool (``core/engines/_http_pool.py``)."""

from __future__ import annotations

import asyncio
import gc
from typing import Any

import httpx
import pytest

from chatflow_agent.core.engines import _http_pool as http_pool_module
from chatflow_agent.core.engines._http_pool import (
    _ClientPool,
    _complete_despite_cancellation,
    _lent_pool,
    _new_pooled_client,
)


async def test_pool_creates_client_lazily_and_reuses_it_across_acquires(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[httpx.AsyncClient] = []

    def factory() -> httpx.AsyncClient:
        client = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200)))
        created.append(client)
        return client

    monkeypatch.setattr(http_pool_module, "_new_pooled_client", factory)
    pool = _ClientPool()
    assert pool.loop is asyncio.get_running_loop()
    assert created == []

    first = pool.acquire()
    second = pool.acquire()
    assert first is not None
    assert second is first
    assert len(created) == 1

    pool.release()
    pool.release()
    await pool.aclose()

    assert created[0].is_closed is True


async def test_pool_aclose_without_acquire_creates_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def factory() -> httpx.AsyncClient:
        nonlocal called
        called = True
        return httpx.AsyncClient()

    monkeypatch.setattr(http_pool_module, "_new_pooled_client", factory)
    pool = _ClientPool()
    await pool.aclose()

    assert called is False
    assert pool.acquire() is None


async def test_pool_stop_lending_blocks_new_acquires_while_aclose_waits_for_in_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[httpx.AsyncClient] = []

    def factory() -> httpx.AsyncClient:
        client = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200)))
        created.append(client)
        return client

    monkeypatch.setattr(http_pool_module, "_new_pooled_client", factory)
    pool = _ClientPool()
    held = pool.acquire()
    assert held is not None

    close_task = asyncio.create_task(pool.aclose())
    await asyncio.sleep(0)

    # Lending stopped immediately, but client stays open until the active holder releases.
    assert pool.acquire() is None
    assert not close_task.done()
    assert created[0].is_closed is False

    pool.release()
    await close_task
    assert created[0].is_closed is True


async def test_pool_aclose_finishes_client_close_under_repeated_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    close_started = asyncio.Event()
    allow_finish = asyncio.Event()
    close_finished = False

    class SlowCloseClient(httpx.AsyncClient):
        async def aclose(self) -> None:
            nonlocal close_finished
            close_started.set()
            await allow_finish.wait()
            await super().aclose()
            close_finished = True

    monkeypatch.setattr(
        http_pool_module,
        "_new_pooled_client",
        lambda: SlowCloseClient(transport=httpx.MockTransport(lambda req: httpx.Response(200))),
    )
    pool = _ClientPool()
    assert pool.acquire() is not None
    pool.release()

    close_task = asyncio.create_task(pool.aclose())
    await close_started.wait()

    # Cancel repeatedly while aclose() is in flight; cleanup must still complete.
    close_task.cancel()
    await asyncio.sleep(0)
    close_task.cancel()
    await asyncio.sleep(0)
    assert close_finished is False

    allow_finish.set()
    with pytest.raises(asyncio.CancelledError):
        await close_task
    assert close_finished is True


async def test_pool_aclose_cancelled_while_waiting_for_in_use_still_closes_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[httpx.AsyncClient] = []

    def factory() -> httpx.AsyncClient:
        client = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200)))
        created.append(client)
        return client

    monkeypatch.setattr(http_pool_module, "_new_pooled_client", factory)
    pool = _ClientPool()
    assert pool.acquire() is not None

    close_task = asyncio.create_task(pool.aclose())
    await asyncio.sleep(0)
    assert not close_task.done()
    assert created[0].is_closed is False

    close_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await close_task

    assert created[0].is_closed is True
    assert pool.acquire() is None


async def test_complete_despite_cancellation_prefers_cancellation_over_cleanup_error() -> None:
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    reports: list[dict[str, Any]] = []
    loop.set_exception_handler(lambda _loop, ctx: reports.append(ctx))

    started = asyncio.Event()
    allow_fail = asyncio.Event()

    async def failing_cleanup() -> None:
        started.set()
        await allow_fail.wait()
        raise RuntimeError("secondary cleanup failure")

    try:
        task = asyncio.create_task(_complete_despite_cancellation(failing_cleanup()))
        await started.wait()

        task.cancel()
        await asyncio.sleep(0)
        allow_fail.set()

        with pytest.raises(asyncio.CancelledError):
            await task

        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous_handler)

    assert reports == []


async def test_complete_despite_cancellation_propagates_non_cancelled_error() -> None:
    async def failing_cleanup() -> None:
        await asyncio.sleep(0)
        raise RuntimeError("cleanup boom")

    with pytest.raises(RuntimeError, match="cleanup boom"):
        await _complete_despite_cancellation(failing_cleanup())


async def test_new_pooled_client_disables_cookies(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, headers={"Set-Cookie": "session=secret; Path=/"})

    client = _new_pooled_client()
    client._transport = httpx.MockTransport(handler)
    try:
        await client.get("https://example.invalid/one")
        await client.get("https://example.invalid/two")
    finally:
        await client.aclose()

    assert len(seen) == 2
    assert "cookie" not in seen[1].headers


async def test_lent_pool_contextvar_isolates_tasks() -> None:
    assert _lent_pool.get() is None
    parent_pool = _ClientPool()
    child_pool = _ClientPool()
    child_mutated = asyncio.Event()
    allow_child_exit = asyncio.Event()

    token = _lent_pool.set(parent_pool)
    try:
        assert _lent_pool.get() is parent_pool

        async def child_mutates() -> _ClientPool | None:
            assert _lent_pool.get() is parent_pool
            _lent_pool.set(child_pool)
            child_mutated.set()
            await allow_child_exit.wait()
            return _lent_pool.get()

        async def sibling_reads() -> _ClientPool | None:
            await child_mutated.wait()
            return _lent_pool.get()

        child_task = asyncio.create_task(child_mutates())
        sibling_task = asyncio.create_task(sibling_reads())

        await child_mutated.wait()
        assert _lent_pool.get() is parent_pool
        sibling_seen = await sibling_task
        allow_child_exit.set()
        child_seen = await child_task

        assert child_seen is child_pool
        assert sibling_seen is parent_pool
        assert _lent_pool.get() is parent_pool
    finally:
        _lent_pool.reset(token)
        await parent_pool.aclose()
        await child_pool.aclose()
    assert _lent_pool.get() is None
