"""Shared per-event-loop HTTP connection pool for Runner engine scopes."""

import asyncio
import contextvars
import http.cookiejar
from collections.abc import Coroutine
from typing import Any

import httpx


def _new_pooled_client() -> httpx.AsyncClient:
    """Create a Runner's pooled client (replaced in tests). Timeouts are set per request.

    The client is shared by engines with different API keys, so it keeps no cookies: one
    set on a response (e.g. by a gateway) must not be sent with another engine's request.
    """
    no_cookies = http.cookiejar.CookieJar(http.cookiejar.DefaultCookiePolicy(allowed_domains=[]))
    # Every pooled request on the loop shares this client, so httpx's default cap of 100
    # connections would make request 101+ queue for a connection within its own timeout.
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=20)
    return httpx.AsyncClient(cookies=no_cookies, limits=limits)


async def _complete_despite_cancellation(cleanup: Coroutine[Any, Any, None]) -> None:
    """Run ``cleanup`` to completion even if the caller is cancelled, once or repeatedly.

    The cleanup runs in its own task, awaited through ``asyncio.shield`` until it is done; a
    cancellation received meanwhile is re-raised afterwards. Otherwise a second cancellation
    arriving during ``AsyncClient.aclose()`` would abandon the remaining open connections.
    """
    task = asyncio.ensure_future(cleanup)
    cancellation: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as err:
            cancellation = err
        except BaseException:
            if cancellation is None:
                raise
            # A cancellation received earlier takes precedence over the cleanup's own error
            # (shield has already marked that error as retrieved).
    if cancellation is not None:
        raise cancellation
    task.result()


class _ClientPool:
    """The client a Runner owns for one event loop while ``async with runner:`` is open.

    It is lent to pooled engine HTTP attempts the Runner makes on that loop, so their
    connections are reused. Closing stops lending at once, waits for the attempts that
    already use the client, then closes it. Only the loop that created the pool may use it.
    """

    def __init__(self) -> None:
        self.loop = asyncio.get_running_loop()
        self._client: httpx.AsyncClient | None = None
        self._in_use = 0
        self._closing = False
        self._idle = asyncio.Event()
        self._idle.set()

    def acquire(self) -> httpx.AsyncClient | None:
        """Lend the client, creating it on first use; None once closing has started."""
        if self._closing:
            return None
        if self._client is None:
            self._client = _new_pooled_client()
        self._in_use += 1
        self._idle.clear()
        return self._client

    def release(self) -> None:
        """Return the client lent by ``acquire``."""
        self._in_use -= 1
        if self._in_use == 0:
            self._idle.set()

    def stop_lending(self) -> None:
        """Make later ``acquire`` calls return None. Synchronous, so it precedes any await."""
        self._closing = True

    async def aclose(self) -> None:
        """Stop lending, wait for attempts using the client, then close it.

        The client is closed even if this wait is cancelled; attempts still using it then
        fail with an httpx error instead of keeping a connection open. Closing itself runs
        to completion through repeated cancellation, which is re-raised afterwards.
        """
        self.stop_lending()
        try:
            await self._idle.wait()
        finally:
            if self._client is not None:
                await _complete_despite_cancellation(self._client.aclose())


# The pool lent by the Runner for the engine call that is running. Set around each call in
# the turn's own task; copies of it seen by other loops (e.g. a thread running asyncio.run)
# are ignored by the loop check in engines that consume it.
_lent_pool: contextvars.ContextVar[_ClientPool | None] = contextvars.ContextVar(
    "chatflow_engine_client_pool", default=None
)
