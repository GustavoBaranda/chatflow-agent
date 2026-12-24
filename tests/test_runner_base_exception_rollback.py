"""SystemExit and KeyboardInterrupt from a tool roll the turn back (#317).

``_execute_turn`` restored the checkpoint only for ``CancelledError`` and ``Exception``.
An async tool raising ``SystemExit`` or ``KeyboardInterrupt`` left the in-memory
``SessionStore`` with the user message and a model tool call that had no result. Any
exception that leaves the turn now restores the session and then propagates unchanged.

asyncio re-raises these two exceptions out of the event loop, so each case runs its own
loop with ``asyncio.run()``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest

from chatflow_agent import Runner
from chatflow_agent.core.agent import Agent
from chatflow_agent.core.memory import BaseSessionStore, SessionStore, SQLiteSessionStore
from chatflow_agent.testing import ScriptedEngine, call_tool, reply

SESSION = "exit-session"


@pytest.fixture(params=["memory-store", "sqlite-memory", "sqlite-file"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[BaseSessionStore]:
    if request.param == "memory-store":
        yield SessionStore()
        return
    db = ":memory:" if request.param == "sqlite-memory" else tmp_path / "exit.db"
    with SQLiteSessionStore(db) as sqlite_store:
        yield sqlite_store


def _agent(error: type[BaseException], sync: bool) -> Agent:
    agent = Agent(name="Bot", instructions="x")
    if sync:

        @agent.tool
        def boom() -> str:
            """Raise the exit exception from a synchronous tool."""
            raise error("tool exit")

    else:

        @agent.tool
        async def boom() -> str:
            """Raise the exit exception from an async tool."""
            raise error("tool exit")

    ScriptedEngine([reply("first"), call_tool("boom"), reply("never")]).attach(agent)
    return agent


def _state(store: BaseSessionStore) -> tuple[list[tuple[str, str | None, bool]], str, dict[str, object]]:
    session = store.get(SESSION)
    assert session is not None
    history = [(m.role.value, m.content, bool(m.tool_calls)) for m in session.history]
    return history, session.active_agent.name, dict(session.metadata)


@pytest.mark.parametrize("sync", [False, True], ids=["async-tool", "sync-tool"])
@pytest.mark.parametrize("error", [SystemExit, KeyboardInterrupt])
def test_exit_from_a_tool_restores_the_session_and_propagates(
    store: BaseSessionStore, error: type[BaseException], sync: bool
) -> None:
    runner = Runner(_agent(error, sync), session_store=store)
    asyncio.run(runner.run_async(SESSION, "hi", metadata={"tier": "gold"}))
    before = _state(store)

    async def turn() -> None:
        await runner.run_async(SESSION, "use the tool", metadata={"tier": "changed"})

    with pytest.raises(error):
        asyncio.run(turn())

    assert _state(store) == before
    assert before[0] == [("user", "hi", False), ("model", "first", False)]
    assert before[2] == {"tier": "gold"}
