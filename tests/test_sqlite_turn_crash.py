"""A file-backed SQLite turn is durable only when it finishes."""

from __future__ import annotations

import asyncio
import json
import shutil
import sqlite3
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest

from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines.base import BaseEngine, EngineTurnResult
from chatflow_agent.core.memory import SessionStore, SQLiteSessionContext, SQLiteSessionStore
from chatflow_agent.core.runner import Runner
from chatflow_agent.exceptions import JsonCodecError, SessionDeletedError
from chatflow_agent.testing import ScriptedEngine, call_tool, reply
from chatflow_agent.types import Handoff, Message, Role, ToolCall


class _ScriptEngine(BaseEngine):
    def __init__(self, results: list[EngineTurnResult]) -> None:
        self._results = list(results)

    async def generate_turn_async(
        self, agent: Agent, history: list[Message]
    ) -> EngineTurnResult:
        return self._results.pop(0)


def _snapshot(src: Path, dest: Path) -> None:
    """Durable copy of ``src``, including commits that still live in the WAL.

    The sqlite3 backup API reads the committed snapshot. ``-wal`` and ``-shm`` are
    copied beside it when they exist so a raw clone is not missing those frames.
    Assertions read ``dest``, the backup.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw_dir = dest.with_name(dest.stem + "-files")
    raw_dir.mkdir(exist_ok=True)
    for suffix in ("", "-wal", "-shm"):
        side = Path(str(src) + suffix)
        if side.exists():
            shutil.copy2(side, raw_dir / side.name)
    source = sqlite3.connect(src)
    try:
        target = sqlite3.connect(dest)
        try:
            source.backup(target)
        finally:
            target.close()
    finally:
        source.close()


def _message_stamps(
    db: Path, session_id: str = "s"
) -> list[tuple[int, str, str | None]]:
    """``id``, ``created_at`` and content, in insert order."""
    conn = sqlite3.connect(db)
    try:
        rows = conn.execute(
            """
            SELECT id, created_at, content FROM chatflow_messages
            WHERE session_id = ? ORDER BY id
            """,
            (session_id,),
        ).fetchall()
    finally:
        conn.close()
    return [(int(row[0]), str(row[1]), row[2]) for row in rows]


def _rows(db: Path, session_id: str = "s") -> list[tuple[str, str | None]]:
    conn = sqlite3.connect(db)
    try:
        return conn.execute(
            "SELECT role, content FROM chatflow_messages WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
    finally:
        conn.close()


def _session_row(db: Path, session_id: str = "s") -> tuple[str, str] | None:
    conn = sqlite3.connect(db)
    try:
        row = conn.execute(
            "SELECT active_agent_name, metadata_json FROM chatflow_sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    return (str(row[0]), str(row[1]))


def _dumps(history: list[Message]) -> list[dict[str, Any]]:
    return [message.model_dump(mode="json") for message in history]


def _watch(
    store: SQLiteSessionStore, into: list[SQLiteSessionContext]
) -> None:
    original = store.get_or_create

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        context = original(*args, **kwargs)
        assert isinstance(context, SQLiteSessionContext)
        into.append(context)
        return context

    store.get_or_create = wrapped  # type: ignore[method-assign]


def _orphan_messages(db: Path) -> int:
    conn = sqlite3.connect(db)
    try:
        row = conn.execute(
            """
            SELECT COUNT(*) FROM chatflow_messages
            WHERE session_id NOT IN (SELECT session_id FROM chatflow_sessions)
            """
        ).fetchone()
    finally:
        conn.close()
    assert row is not None
    return int(row[0])


@pytest.mark.asyncio
async def test_crash_mid_batch_leaves_the_previous_turn(tmp_path: Path) -> None:
    db = tmp_path / "batch.db"
    snap = tmp_path / "batch-snap.db"
    seen = {"snap": False}

    def lookup() -> str:
        """First tool in the batch."""
        if not seen["snap"]:
            _snapshot(db, snap)
            seen["snap"] = True
        return "looked-up"

    def extra() -> str:
        """Second tool in the same batch."""
        return "extra"

    agent = Agent(name="Bot", instructions="Use tools.", tools=[lookup, extra])
    with SQLiteSessionStore(db) as store:
        captured: list[SQLiteSessionContext] = []
        _watch(store, captured)
        runner = Runner(
            agent,
            session_store=store,
            engine=_ScriptEngine(
                [
                    EngineTurnResult(text="earlier"),
                    EngineTurnResult(
                        tool_calls=[
                            ToolCall(id="c1", name="lookup", args={}),
                            ToolCall(id="c2", name="extra", args={}),
                        ]
                    ),
                    EngineTurnResult(text="both done"),
                ]
            ),
        )
        await runner.run_async("s", "earlier-user")
        await runner.run_async("s", "now")
        memory = _dumps(captured[-1].history)

    assert seen["snap"]
    assert _rows(snap) == [("user", "earlier-user"), ("model", "earlier")]
    assert _session_row(snap) == ("Bot", "{}")
    assert _rows(db) == [
        ("user", "earlier-user"),
        ("model", "earlier"),
        ("user", "now"),
        ("model", None),
        ("tool", None),
        ("model", "both done"),
    ]
    with SQLiteSessionStore(db) as reopened:
        loaded = reopened.get("s")
        assert loaded is not None
        assert _dumps(loaded.history) == memory
        assert loaded.history[3].tool_calls is not None
        assert [call.name for call in loaded.history[3].tool_calls] == ["lookup", "extra"]
        assert loaded.history[4].tool_results is not None
        assert [result.content for result in loaded.history[4].tool_results] == [
            "looked-up",
            "extra",
        ]


@pytest.mark.asyncio
async def test_crash_on_later_iteration_omits_the_whole_turn(tmp_path: Path) -> None:
    db = tmp_path / "iter.db"
    snap = tmp_path / "iter-snap.db"

    def first() -> str:
        """First iteration."""
        return "one"

    def second() -> str:
        """Second iteration. The first iteration is still uncommitted."""
        _snapshot(db, snap)
        return "two"

    agent = Agent(name="Bot", instructions="Tools.", tools=[first, second])
    with SQLiteSessionStore(db) as store:
        await Runner(
            agent,
            session_store=store,
            engine=_ScriptEngine([EngineTurnResult(text="before")]),
        ).run_async("s", "before-user")
        await Runner(
            agent,
            session_store=store,
            engine=_ScriptEngine(
                [
                    EngineTurnResult(tool_calls=[ToolCall(id="c1", name="first", args={})]),
                    EngineTurnResult(tool_calls=[ToolCall(id="c2", name="second", args={})]),
                    EngineTurnResult(text="after both"),
                ]
            ),
        ).run_async("s", "during")

    assert _rows(snap) == [("user", "before-user"), ("model", "before")]
    assert [row[0] for row in _rows(db)] == [
        "user",
        "model",
        "user",
        "model",
        "tool",
        "model",
        "tool",
        "model",
    ]


@pytest.mark.asyncio
async def test_handoff_is_not_durable_until_the_turn_commits(tmp_path: Path) -> None:
    db = tmp_path / "handoff.db"
    snap = tmp_path / "handoff-snap.db"

    def transfer() -> Handoff:
        """Send the caller to billing."""
        return Handoff(target_agent_name="Billing", context_updates={"routed": True})

    def probe() -> str:
        """Runs after the handoff has switched the in-memory agent."""
        _snapshot(db, snap)
        assert captured[-1].active_agent.name == "Billing"
        assert captured[-1].metadata.get("routed") is True
        return "probed"

    # Billing runs the probe in its own response: calls after a handoff in the same
    # response are skipped (#313).
    billing = Agent(name="Billing", instructions="Bills.", tools=[probe])
    triage = Agent(
        name="Triage",
        instructions="Route.",
        handoffs=[billing],
        tools=[transfer],
    )
    with SQLiteSessionStore(db) as store:
        captured: list[SQLiteSessionContext] = []
        _watch(store, captured)
        runner = Runner(
            triage,
            session_store=store,
            engine=_ScriptEngine(
                [
                    EngineTurnResult(text="ready"),
                    EngineTurnResult(tool_calls=[ToolCall(id="h1", name="transfer", args={})]),
                    EngineTurnResult(tool_calls=[ToolCall(id="p1", name="probe", args={})]),
                    EngineTurnResult(text="billing has it"),
                ]
            ),
        )
        await runner.run_async("s", "hello", metadata={"channel": "wa"})
        await runner.run_async("s", "route me")
        turn = captured[-1]

    snap_session = _session_row(snap)
    assert snap_session is not None
    assert snap_session[0] == "Triage"
    assert json.loads(snap_session[1]) == {"channel": "wa"}
    assert _rows(snap) == [("user", "hello"), ("model", "ready")]
    final_session = _session_row(db)
    assert final_session is not None
    assert final_session[0] == "Billing"
    assert json.loads(final_session[1]) == {"channel": "wa", "routed": True}
    assert turn.active_agent.name == "Billing"
    with SQLiteSessionStore(db) as reopened:
        loaded = reopened.get("s")
        assert loaded is not None
        assert loaded.active_agent.name == "Billing"
        assert loaded.metadata == {"channel": "wa", "routed": True}
        assert _dumps(loaded.history) == _dumps(turn.history)


@pytest.mark.asyncio
async def test_max_turns_and_clear_history_match_memory_after_reopen(tmp_path: Path) -> None:
    db = tmp_path / "window.db"
    snap = tmp_path / "window-snap.db"

    def remember() -> str:
        """Snapshot before this turn's prune is committed."""
        _snapshot(db, snap)
        return "remembered"

    agent = Agent(name="Bot", instructions="Window.", tools=[remember])
    with SQLiteSessionStore(db, default_max_turns=2) as store:
        captured: list[SQLiteSessionContext] = []
        _watch(store, captured)
        seeded = store.get_or_create("s", default_agent=agent)
        seeded.add_message(Message(role=Role.SYSTEM, content="sys"))
        runner = Runner(
            agent,
            session_store=store,
            engine=_ScriptEngine(
                [
                    EngineTurnResult(text="m1"),
                    EngineTurnResult(text="m2"),
                    EngineTurnResult(tool_calls=[ToolCall(id="c1", name="remember", args={})]),
                    EngineTurnResult(text="m3"),
                ]
            ),
        )
        await runner.run_async("s", "u1")
        await runner.run_async("s", "u2")
        await runner.run_async("s", "u3")
        memory = _dumps(captured[-1].history)

    assert ("user", "u1") in _rows(snap)
    assert ("user", "u3") not in _rows(snap)
    with SQLiteSessionStore(db) as reopened:
        loaded = reopened.get("s")
        assert loaded is not None
        assert loaded.history[0].role == Role.SYSTEM
        assert loaded.history[0].content == "sys"
        assert all(message.content != "u1" for message in loaded.history)
        assert _dumps(loaded.history) == memory


@pytest.mark.asyncio
async def test_clear_history_during_the_turn_matches_memory(tmp_path: Path) -> None:
    db = tmp_path / "clear.db"
    snap = tmp_path / "clear-snap.db"
    captured: list[SQLiteSessionContext] = []

    def wipe() -> str:
        """Clear the running turn's own context, then keep a system line."""
        _snapshot(db, snap)
        context = captured[-1]
        assert context._journal_active
        context.clear_history()
        context.add_message(Message(role=Role.SYSTEM, content="sys-after"))
        return "wiped"

    agent = Agent(name="Bot", instructions="Clear.", tools=[wipe])
    with SQLiteSessionStore(db) as store:
        _watch(store, captured)
        runner = Runner(
            agent,
            session_store=store,
            engine=_ScriptEngine(
                [
                    EngineTurnResult(text="kept"),
                    EngineTurnResult(tool_calls=[ToolCall(id="c1", name="wipe", args={})]),
                    EngineTurnResult(text="after clear"),
                ]
            ),
        )
        await runner.run_async("s", "before")
        await runner.run_async("s", "during")
        turn = captured[-1]
        assert turn._journal_active is False
        memory = _dumps(turn.history)

    assert _rows(snap) == [("user", "before"), ("model", "kept")]
    with SQLiteSessionStore(db) as reopened:
        loaded = reopened.get("s")
        assert loaded is not None
        assert _dumps(loaded.history) == memory
        assert loaded.history[0].role == Role.SYSTEM
        assert loaded.history[0].content == "sys-after"
        assert all(message.content != "before" for message in loaded.history)
        assert all(message.content != "during" for message in loaded.history)


@pytest.mark.asyncio
async def test_delete_during_the_turn_leaves_no_orphan_rows(tmp_path: Path) -> None:
    db = tmp_path / "deleted.db"
    captured: list[SQLiteSessionContext] = []

    def drop(store: SQLiteSessionStore) -> str:
        store.delete("s")
        return "gone"

    store = SQLiteSessionStore(db)
    try:
        _watch(store, captured)

        def drop_session() -> str:
            """Delete the session while its turn is still buffered."""
            return drop(store)

        agent = Agent(name="Bot", instructions="Delete.", tools=[drop_session])
        runner = Runner(
            agent,
            session_store=store,
            engine=_ScriptEngine(
                [
                    EngineTurnResult(text="old"),
                    EngineTurnResult(tool_calls=[ToolCall(id="c1", name="drop_session", args={})]),
                    EngineTurnResult(text="should not commit"),
                ]
            ),
        )
        await runner.run_async("s", "old-user")
        with pytest.raises(SessionDeletedError):
            await runner.run_async("s", "new-user")
        assert captured[-1]._journal_active is False
        assert [message.content for message in captured[-1].history] == ["old-user", "old"]
    finally:
        store.close()

    assert _session_row(db) is None
    assert _rows(db) == []
    assert _orphan_messages(db) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("db_kind", ["disk", "memory"])
@pytest.mark.parametrize("failure", ["set", "nan", "locked"])
async def test_failed_runner_commit_preserves_existing_and_foreign_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, db_kind: str, failure: str
) -> None:
    db = tmp_path / "commit.db" if db_kind == "disk" else ":memory:"
    with SQLiteSessionStore(db) as store, (
        SQLiteSessionStore(db) if db_kind == "disk" else nullcontext(store)
    ) as other:
        captured: list[SQLiteSessionContext] = []
        _watch(store, captured)

        def stamps() -> list[sqlite3.Row]:
            with store._connection() as conn:
                return conn.execute(
                    "SELECT id, created_at, content FROM chatflow_messages ORDER BY id"
                ).fetchall()

        before: list[sqlite3.Row] = []

        def transfer() -> Handoff:
            """Write from another context while the runner buffers the handoff."""
            writer = other.get("s")
            assert writer is not None
            writer.add_message(Message(role=Role.SYSTEM, content="foreign"))
            before.extend(stamps())
            value = {"set": {"vip"}, "nan": float("nan"), "locked": True}[failure]
            return Handoff(target_agent_name="Billing", context_updates={"tags": value})

        billing = Agent(name="Billing", instructions="Bills.")
        agent = Agent(name="Bot", instructions="Route.", tools=[transfer], handoffs=[billing])
        ScriptedEngine([reply("ok"), call_tool("transfer"), reply("done")]).attach(agent, billing)
        runner = Runner(agent, session_store=store)
        await runner.run_async("s", "first", metadata={"keep": True})

        if failure == "locked":

            def locked(self: SQLiteSessionContext) -> None:
                raise sqlite3.OperationalError("database is locked")

            monkeypatch.setattr(SQLiteSessionContext, "_commit_deferred_turn", locked)

        with pytest.raises(sqlite3.OperationalError if failure == "locked" else JsonCodecError):
            await runner.run_async("s", "second")

        assert [row["content"] for row in before] == ["first", "ok", "foreign"]
        assert stamps() == before
        turn = captured[-1]
        assert not turn._journal_active
        assert [message.content for message in turn.history] == ["first", "ok"]
        assert turn.active_agent is agent
        assert turn.metadata == {"keep": True}


def test_commit_turn_failure_restores_memory_and_clears_the_journal(tmp_path: Path) -> None:
    db = tmp_path / "fail.db"
    store = SQLiteSessionStore(db)
    try:
        context = store.get_or_create("s", default_agent=Agent(name="Bot", instructions="x"))
        context.add_message(Message(role=Role.USER, content="kept"))
        context.add_message(Message(role=Role.MODEL, content="answer"))
        context._start_turn_from_loaded_state()
        context.add_message(Message(role=Role.USER, content="partial"))
        context.update_metadata({"vip": True})

        def fail_after_delete() -> None:
            with context._db() as conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    UPDATE chatflow_sessions
                    SET metadata_json = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE session_id = ?
                    """,
                    ('{"torn": true}', context.session_id),
                )
                conn.execute(
                    "DELETE FROM chatflow_messages WHERE session_id = ?",
                    (context.session_id,),
                )
                raise sqlite3.OperationalError("disk I/O error")

        context._commit_deferred_turn = fail_after_delete  # type: ignore[method-assign]
        with pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
            context.commit_turn()

        assert context._journal_active is False
        assert [message.content for message in context.history] == ["kept", "answer"]
        assert "vip" not in context.metadata
    finally:
        store.close()

    assert _rows(db) == [("user", "kept"), ("model", "answer")]
    assert _session_row(db) == ("Bot", "{}")


def test_commit_turn_cancelled_error_clears_the_journal(tmp_path: Path) -> None:
    db = tmp_path / "cancel.db"
    store = SQLiteSessionStore(db)
    try:
        context = store.get_or_create("s", default_agent=Agent(name="Bot", instructions="x"))
        context.add_message(Message(role=Role.USER, content="kept"))
        context._start_turn_from_loaded_state()
        context.add_message(Message(role=Role.USER, content="partial"))

        def fail_cancelled() -> None:
            with context._db() as conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "DELETE FROM chatflow_messages WHERE session_id = ?",
                    (context.session_id,),
                )
                raise asyncio.CancelledError()

        context._commit_deferred_turn = fail_cancelled  # type: ignore[method-assign]
        with pytest.raises(asyncio.CancelledError):
            context.commit_turn()

        assert context._journal_active is False
        assert [message.content for message in context.history] == ["kept"]
    finally:
        store.close()

    assert _rows(db) == [("user", "kept")]


@pytest.mark.asyncio
async def test_successful_turn_keeps_prior_message_ids_and_created_at(tmp_path: Path) -> None:
    """A finished turn appends its rows and prunes by max_turns without rewriting older ones."""
    db = tmp_path / "stable-ids.db"
    agent = Agent(name="Bot", instructions="Stay.")
    with SQLiteSessionStore(db, default_max_turns=2) as store:
        seeded = store.get_or_create("s", default_agent=agent)
        seeded.add_message(Message(role=Role.SYSTEM, content="sys"))
        seeded.add_message(Message(role=Role.USER, content="u1"))
        seeded.add_message(Message(role=Role.MODEL, content="m1"))
        seeded.add_message(Message(role=Role.USER, content="u2"))
        seeded.add_message(Message(role=Role.MODEL, content="m2"))
        before = _message_stamps(db)
        runner = Runner(
            agent,
            session_store=store,
            engine=_ScriptEngine([EngineTurnResult(text="m3")]),
        )
        await runner.run_async("s", "u3")

    after = _message_stamps(db)
    survived = [row for row in before if row[2] in {"sys", "u2", "m2"}]
    assert [row for row in after if row[2] in {"sys", "u2", "m2"}] == survived
    assert [row[2] for row in after] == ["sys", "u2", "m2", "u3", "m3"]
    assert all(row[2] not in {"u1", "m1"} for row in after)
    assert after[-2][0] > survived[-1][0]


def test_add_message_outside_a_turn_still_commits_immediately(tmp_path: Path) -> None:
    db = tmp_path / "direct.db"
    store = SQLiteSessionStore(db)
    context = store.get_or_create("s", default_agent=Agent(name="Bot", instructions="x"))
    assert context._journal_active is False
    context.add_message(Message(role=Role.USER, content="durable"))
    store.close()
    assert _rows(db) == [("user", "durable")]


@pytest.mark.asyncio
async def test_memory_store_still_rolls_back_a_failed_turn() -> None:
    store = SessionStore()
    seen: list[list[Role]] = []

    def peek() -> str:
        """The in-memory history already contains this turn."""
        session = store.get("s")
        assert session is not None
        seen.append([message.role for message in session.history])
        return "seen"

    class _FailAfterTool(_ScriptEngine):
        async def generate_turn_async(
            self, agent: Agent, history: list[Message]
        ) -> EngineTurnResult:
            if history[-1].role == Role.TOOL:
                raise RuntimeError("turn failed")
            return await super().generate_turn_async(agent, history)

    agent = Agent(name="Bot", instructions="x", tools=[peek])
    runner = Runner(
        agent,
        session_store=store,
        engine=_FailAfterTool(
            [EngineTurnResult(tool_calls=[ToolCall(id="c1", name="peek", args={})])]
        ),
    )
    with pytest.raises(RuntimeError, match="turn failed"):
        await runner.run_async("s", "hi")

    assert seen == [[Role.USER, Role.MODEL]]
    session = store.get("s")
    assert session is not None
    assert session.history == []
