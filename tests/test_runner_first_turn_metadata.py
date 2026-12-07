"""Pin metadata kept when a session's first turn does not finish.

``get_or_create()`` stores the metadata of a new session before the turn
checkpoint. A failure, cancellation, or ``turn_timeout`` therefore leaves that
metadata, the starting agent, and an empty history. Metadata merged only after
the checkpoint is restored away. Values here are fictitious.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines import BaseEngine
from chatflow_agent.core.engines.base import EngineTurnResult
from chatflow_agent.core.memory import SessionStore, SQLiteSessionStore
from chatflow_agent.core.runner import Runner, _TurnTimeout
from chatflow_agent.exceptions import ProviderError
from chatflow_agent.types import Handoff, ToolCall

SAFETY = 10.0
INITIAL = {
    "channel": "whatsapp",
    "phone": "15550100000",
    "wamid": "wamid.FICTIONAL.0001",
}
LATER = {
    "wamid": "wamid.FICTIONAL.0002",
    "username": "example_user",
}
HANDOFF_KEY = {"ticket": "T-FICTIONAL-100"}


class FirstTurnEngine(BaseEngine):
    """Fail immediately, or block until the test cancels or the turn times out."""

    def __init__(self, outcome: str) -> None:
        self.outcome = outcome
        self.entered = asyncio.Event()

    async def generate_turn_async(self, agent: Agent, history: list[Any]) -> EngineTurnResult:
        if self.outcome == "fail":
            raise ProviderError("simulated")
        self.entered.set()
        await asyncio.Event().wait()
        return EngineTurnResult(text="unused")


class ReplyThenFailEngine(BaseEngine):
    def __init__(self) -> None:
        self.fail = False

    async def generate_turn_async(self, agent: Agent, history: list[Any]) -> EngineTurnResult:
        if self.fail:
            raise ProviderError("simulated")
        return EngineTurnResult(text="Reply")


class HandoffThenFailEngine(BaseEngine):
    """Apply one handoff, then fail once its metadata is visible on the turn context.

    ``store.get()`` during a SQLite turn reloads the previous commit. The handoff
    metadata lives on the context ``get_or_create()`` returned until ``commit_turn()``.
    """

    def __init__(self, store: Any, session_id: str) -> None:
        self.store = store
        self.session_id = session_id
        self.calls = 0
        self.turn_sessions: list[Any] = []
        self.seen: dict[str, Any] | None = None
        self.seen_agent = ""
        original = store.get_or_create

        def watching(*args: Any, **kwargs: Any) -> Any:
            context = original(*args, **kwargs)
            self.turn_sessions.append(context)
            return context

        store.get_or_create = watching  # type: ignore[method-assign]

    async def generate_turn_async(self, agent: Agent, history: list[Any]) -> EngineTurnResult:
        self.calls += 1
        if self.calls == 1:
            return EngineTurnResult(
                tool_calls=[ToolCall(id="call-1", name="transfer_ticket", args={})]
            )
        session = self.turn_sessions[-1]
        self.seen = dict(session.metadata)
        self.seen_agent = session.active_agent.name
        raise ProviderError("simulated")


@pytest.fixture(params=["memory", "sqlite_memory", "sqlite_file"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Any]:
    if request.param == "memory":
        yield SessionStore()
        return
    if request.param == "sqlite_memory":
        opened: Any = SQLiteSessionStore(":memory:")
    else:
        opened = SQLiteSessionStore(tmp_path / "sessions.db")
    yield opened
    opened.close()


def _runner(store: Any, engine: BaseEngine, agent: Agent | None = None) -> Runner:
    starting = agent or Agent(name="Guide", instructions="Answer with the fictional guide.")
    return Runner(starting_agent=starting, session_store=store, engine=engine)


def _assert_first_turn_retained(store: Any, session_id: str) -> None:
    session = store.get(session_id)
    assert session is not None
    assert session.metadata == INITIAL
    assert session.history == []
    assert session.active_agent.name == "Guide"


async def _stop(task: asyncio.Task[Any]) -> None:
    """Cancel a turn that is still running and always retrieve its outcome."""
    if not task.done():
        task.cancel()
    await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["fail", "cancel", "timeout"])
async def test_unfinished_first_turn_keeps_initial_metadata(store: Any, outcome: str) -> None:
    engine = FirstTurnEngine(outcome)
    runner = _runner(store, engine)

    if outcome == "fail":
        with pytest.raises(ProviderError, match="simulated"):
            await runner.run_async("session-new", "hello", dict(INITIAL))
    elif outcome == "cancel":
        task = asyncio.create_task(runner.run_async("session-new", "hello", dict(INITIAL)))
        try:
            await asyncio.wait_for(engine.entered.wait(), SAFETY)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            await _stop(task)
    else:
        # 1.0 s is the suite's budget for file-store writes before the engine call, so the
        # limit expires while the engine is already blocked on an event.
        task = asyncio.create_task(
            runner.run_async("session-new", "hello", dict(INITIAL), turn_timeout=1.0)
        )
        try:
            try:
                await asyncio.wait_for(engine.entered.wait(), SAFETY)
            except (TimeoutError, asyncio.TimeoutError):
                pytest.fail("the turn limit expired before the engine started")
            with pytest.raises(_TurnTimeout):
                await asyncio.wait_for(task, SAFETY)
        finally:
            await _stop(task)

    _assert_first_turn_retained(store, "session-new")


@pytest.mark.asyncio
async def test_failed_later_turn_restores_metadata_from_before_that_turn(store: Any) -> None:
    engine = ReplyThenFailEngine()
    runner = _runner(store, engine)
    await runner.run_async("session-new", "hello", dict(INITIAL))
    engine.fail = True

    with pytest.raises(ProviderError, match="simulated"):
        await runner.run_async("session-new", "again", dict(LATER))

    session = store.get("session-new")
    assert session is not None
    assert session.metadata == INITIAL
    assert "username" not in session.metadata
    assert session.active_agent.name == "Guide"
    assert [message.content for message in session.history] == ["hello", "Reply"]


@pytest.mark.asyncio
async def test_post_checkpoint_handoff_metadata_rolls_back(store: Any) -> None:
    specialist = Agent(name="Specialist", instructions="Handle the fictional ticket.")
    guide = Agent(
        name="Guide",
        instructions="Answer with the fictional guide.",
        handoffs=[specialist],
    )

    @guide.tool
    def transfer_ticket() -> Handoff:
        return Handoff(target_agent_name="Specialist", context_updates=dict(HANDOFF_KEY))

    engine = HandoffThenFailEngine(store, "session-new")
    runner = _runner(store, engine, guide)
    with pytest.raises(ProviderError, match="simulated"):
        await runner.run_async("session-new", "hello", dict(INITIAL))

    assert engine.seen == {**INITIAL, **HANDOFF_KEY}
    assert engine.seen_agent == "Specialist"
    _assert_first_turn_retained(store, "session-new")


@pytest.mark.asyncio
async def test_disk_store_keeps_initial_metadata_after_reopen(tmp_path: Path) -> None:
    path = tmp_path / "sessions.db"
    store = SQLiteSessionStore(path)
    try:
        engine = FirstTurnEngine("fail")
        runner = _runner(store, engine)
        with pytest.raises(ProviderError, match="simulated"):
            await runner.run_async("session-new", "hello", dict(INITIAL))
    finally:
        store.close()

    with sqlite3.connect(path) as conn:
        rows = conn.execute(
            "SELECT active_agent_name, metadata_json FROM chatflow_sessions"
        ).fetchall()
        message_count = conn.execute("SELECT COUNT(*) FROM chatflow_messages").fetchone()
    assert len(rows) == 1
    assert rows[0][0] == "Guide"
    assert json.loads(rows[0][1]) == INITIAL
    assert message_count == (0,)

    reopened = SQLiteSessionStore(path)
    try:
        _assert_first_turn_retained(reopened, "session-new")
        later = ReplyThenFailEngine()
        follow_up = _runner(reopened, later)
        await follow_up.run_async("session-new", "hello", dict(INITIAL))
        later.fail = True
        with pytest.raises(ProviderError, match="simulated"):
            await follow_up.run_async("session-new", "again", dict(LATER))
    finally:
        reopened.close()

    with sqlite3.connect(path) as conn:
        persisted = conn.execute("SELECT metadata_json FROM chatflow_sessions").fetchall()
        messages = conn.execute(
            "SELECT content FROM chatflow_messages ORDER BY id"
        ).fetchall()
    assert [json.loads(row[0]) for row in persisted] == [INITIAL]
    assert [row[0] for row in messages] == ["hello", "Reply"]
