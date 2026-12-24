"""SessionStore refuses a second event loop instead of sharing an asyncio.Lock.

Python 3.13 can hang forever when two loops wait on one Lock. These tests fail
the second loop immediately, and every thread is daemonized and joined with a
bound so a regression cannot leave a live thread behind.
"""

import asyncio
import threading
from pathlib import Path

import pytest

from chatflow_agent import CrossLoopTurnError
from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines import BaseEngine
from chatflow_agent.core.engines.base import EngineTurnResult
from chatflow_agent.core.memory import SessionStore, SQLiteSessionStore
from chatflow_agent.core.runner import (
    Runner,
    _dispatch_limits,
    _DispatchLimits,
    _SessionWaitTimeout,
)
from chatflow_agent.exceptions import ReentrantTurnError
from chatflow_agent.types import Message, Role, ToolCall

SAFETY = 5.0


class HoldEngine(BaseEngine):
    """Replies ``re:<text>``. Texts armed with ``hold`` wait on a threading.Event."""

    def __init__(self) -> None:
        self.hold: dict[str, threading.Event] = {}
        self.started: dict[str, threading.Event] = {}
        self.calls: list[str] = []

    def arm(self, text: str) -> threading.Event:
        self.started[text] = threading.Event()
        gate = threading.Event()
        self.hold[text] = gate
        return gate

    async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
        text = next(message.content for message in reversed(history) if message.role == Role.USER) or ""
        self.calls.append(text)
        started = self.started.get(text)
        if started is not None:
            started.set()
        gate = self.hold.get(text)
        if gate is not None:
            await asyncio.to_thread(gate.wait)
        return EngineTurnResult(text=f"re:{text}")


def _runner(store: SessionStore | SQLiteSessionStore, engine: BaseEngine, tools: list[object] | None = None) -> Runner:
    agent = Agent(name="Bot", instructions="Test", tools=tools or [])
    return Runner(agent, session_store=store, engine=engine)


def _join(thread: threading.Thread) -> None:
    thread.join(SAFETY)
    assert not thread.is_alive()


def _contents(store: SessionStore | SQLiteSessionStore, session_id: str = "s1") -> list[str | None]:
    session = store.get(session_id)
    assert session is not None
    return [message.content for message in session.history]


def test_cross_loop_turn_error_is_a_runtime_error() -> None:
    assert issubclass(CrossLoopTurnError, RuntimeError)


def test_second_thread_fails_fast_and_both_threads_finish() -> None:
    store = SessionStore()
    engine = HoldEngine()
    gate = engine.arm("A")
    runner = _runner(store, engine)
    done = threading.Event()
    errors: list[BaseException] = []

    def second() -> None:
        try:
            runner.run("s1", "B", turn_timeout=30.0)
        except BaseException as exc:
            errors.append(exc)
        finally:
            done.set()

    other = threading.Thread(target=second, daemon=True)
    holder = threading.Thread(target=lambda: runner.run("s1", "A"), daemon=True)
    try:
        holder.start()
        assert engine.started["A"].wait(SAFETY)
        other.start()
        assert done.wait(SAFETY)
        _join(other)
        assert len(errors) == 1
        assert isinstance(errors[0], CrossLoopTurnError)
        assert "s1" in str(errors[0])
        assert engine.calls == ["A"]
    finally:
        gate.set()
        _join(holder)
        if other.is_alive():
            _join(other)
    assert not holder.is_alive()
    assert not other.is_alive()
    assert _contents(store) == ["A", "re:A"]
    assert store._turn_loops == {}


def test_sequential_runs_from_different_threads_both_succeed() -> None:
    store = SessionStore()
    engine = HoldEngine()
    runner = _runner(store, engine)
    results: list[str] = []

    def once(text: str) -> None:
        results.append(runner.run("s1", text).content)

    first = threading.Thread(target=once, args=("A",), daemon=True)
    second = threading.Thread(target=once, args=("B",), daemon=True)
    first.start()
    _join(first)
    second.start()
    _join(second)
    assert results == ["re:A", "re:B"]
    assert store._turn_loops == {}
    assert _contents(store) == ["A", "re:A", "B", "re:B"]


@pytest.mark.asyncio
async def test_same_loop_tasks_still_serialize() -> None:
    store = SessionStore()
    engine = HoldEngine()
    gate = engine.arm("A")
    runner = _runner(store, engine)
    first = asyncio.create_task(runner.run_async("s1", "A"))
    second: asyncio.Task[object] | None = None
    try:
        assert await asyncio.to_thread(engine.started["A"].wait, SAFETY)
        second = asyncio.create_task(runner.run_async("s1", "B"))
        for _ in range(200):
            claim = store._turn_loops.get("s1")
            if claim is not None and claim[1] == 2:
                break
            await asyncio.sleep(0)
        else:
            raise AssertionError("the second task never claimed the session")
        assert engine.calls == ["A"]
    finally:
        gate.set()
    assert second is not None
    assert (await first).content == "re:A"
    assert (await second).content == "re:B"
    assert engine.calls == ["A", "B"]
    assert store._turn_loops == {}


@pytest.mark.asyncio
async def test_same_loop_queue_timeout_does_not_start_the_turn() -> None:
    store = SessionStore()
    engine = HoldEngine()
    gate = engine.arm("A")
    runner = _runner(store, engine)
    first = asyncio.create_task(runner.run_async("s1", "A"))
    token = None
    try:
        assert await asyncio.to_thread(engine.started["A"].wait, SAFETY)
        loop = asyncio.get_running_loop()
        token = _dispatch_limits.set(_DispatchLimits(loop.time() + 0.05, 30.0))
        with pytest.raises(_SessionWaitTimeout):
            await runner.run_async("s1", "queued")
    finally:
        if token is not None:
            _dispatch_limits.reset(token)
        gate.set()
    assert (await first).content == "re:A"
    assert engine.calls == ["A"]


@pytest.mark.asyncio
async def test_tool_reentry_is_still_reentrant_turn_error() -> None:
    store = SessionStore()
    seen: list[str] = []
    holder: dict[str, Runner] = {}

    async def again() -> str:
        try:
            await holder["runner"].run_async("s1", "nested")
        except ReentrantTurnError:
            seen.append("async-reentrant")
        except CrossLoopTurnError:
            seen.append("async-cross")
        else:
            seen.append("async-ran")
        return "ok"

    def again_sync() -> str:
        try:
            holder["runner"].run("s1", "nested-sync")
        except ReentrantTurnError:
            seen.append("sync-reentrant")
        except CrossLoopTurnError:
            seen.append("sync-cross")
        else:
            seen.append("sync-ran")
        return "ok"

    class ToolEngine(BaseEngine):
        async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
            last = history[-1]
            if last.role == Role.USER and last.content == "go-async":
                return EngineTurnResult(tool_calls=[ToolCall(id="c1", name="again", args={})])
            if last.role == Role.USER and last.content == "go-sync":
                return EngineTurnResult(tool_calls=[ToolCall(id="c2", name="again_sync", args={})])
            return EngineTurnResult(text="done")

    runner = _runner(store, ToolEngine(), tools=[again, again_sync])
    holder["runner"] = runner
    assert (await runner.run_async("s1", "go-async")).content == "done"
    assert (await runner.run_async("s1", "go-sync")).content == "done"
    assert seen == ["async-reentrant", "sync-reentrant"]


def test_reset_from_another_thread_fails_fast() -> None:
    store = SessionStore()
    engine = HoldEngine()
    gate = engine.arm("A")
    runner = _runner(store, engine)
    outcome: list[object] = []
    done = threading.Event()

    def reset() -> None:
        try:
            outcome.append(runner.reset_session("s1"))
        except BaseException as exc:
            outcome.append(exc)
        finally:
            done.set()

    holder = threading.Thread(target=lambda: runner.run("s1", "A"), daemon=True)
    other = threading.Thread(target=reset, daemon=True)
    try:
        holder.start()
        assert engine.started["A"].wait(SAFETY)
        other.start()
        assert done.wait(SAFETY)
        _join(other)
        assert len(outcome) == 1
        assert isinstance(outcome[0], CrossLoopTurnError)
        assert "s1" in str(outcome[0])
    finally:
        gate.set()
        _join(holder)
        if other.is_alive():
            _join(other)
    assert not holder.is_alive()
    assert not other.is_alive()
    assert _contents(store) == ["A", "re:A"]


def test_sqlite_threads_still_overlap(tmp_path: Path) -> None:
    store = SQLiteSessionStore(tmp_path / "loops.db")
    engine = HoldEngine()
    gate = engine.arm("A")
    runner = _runner(store, engine)
    results: dict[str, object] = {}
    finished = threading.Event()

    def run(text: str) -> None:
        try:
            results[text] = runner.run("s1", text).content
        except BaseException as exc:
            results[text] = exc
        finally:
            if text == "B":
                finished.set()

    holder = threading.Thread(target=run, args=("A",), daemon=True)
    other = threading.Thread(target=run, args=("B",), daemon=True)
    try:
        holder.start()
        assert engine.started["A"].wait(SAFETY)
        other.start()
        assert finished.wait(SAFETY)
        _join(other)
        assert results["B"] == "re:B"
        assert not isinstance(results["B"], CrossLoopTurnError)
    finally:
        gate.set()
        _join(holder)
        if other.is_alive():
            _join(other)
        store.close()
    assert not holder.is_alive()
    assert not other.is_alive()
    assert results["A"] == "re:A"


async def _contend(
    runner: Runner, store: SessionStore, engine: HoldEngine, first: str, second: str
) -> asyncio.Lock:
    """Two tasks on this loop share one lock. Return that lock, seen while the second waits.

    The lock object is returned, not its id(): the session drops its lock after the turn,
    and once freed its address, and so its id(), can be reused by the next loop's lock.
    """
    gate = engine.arm(first)
    leading = asyncio.create_task(runner.run_async("s1", first))
    assert await asyncio.to_thread(engine.started[first].wait, SAFETY)
    following = asyncio.create_task(runner.run_async("s1", second))
    loop = asyncio.get_running_loop()
    seen: asyncio.Lock | None = None
    for _ in range(200):
        session = store.get("s1")
        lock = None if session is None else session._lock
        waiters = None if lock is None else getattr(lock, "_waiters", None)
        if (
            lock is not None
            and lock.locked()
            and getattr(lock, "_loop", None) is loop
            and waiters
        ):
            seen = lock
            break
        await asyncio.sleep(0)
    else:
        gate.set()
        await asyncio.gather(leading, following)
        raise AssertionError("the second task never waited on a lock bound to this loop")
    assert second not in engine.calls
    gate.set()
    assert (await leading).content == f"re:{first}"
    assert (await following).content == f"re:{second}"
    session = store.get("s1")
    assert session is not None
    assert session._lock is None
    assert store._turn_loops == {}
    assert seen is not None
    return seen


def test_sequential_loops_each_contend_on_a_fresh_lock() -> None:
    store = SessionStore()
    engine = HoldEngine()
    runner = _runner(store, engine)
    locks: list[asyncio.Lock] = []
    errors: list[BaseException] = []

    def run_pair(labels: tuple[str, str]) -> None:
        async def main() -> None:
            locks.append(await _contend(runner, store, engine, labels[0], labels[1]))

        try:
            asyncio.run(main())
        except BaseException as exc:
            errors.append(exc)

    first = threading.Thread(target=run_pair, args=(("A1", "A2"),), daemon=True)
    second = threading.Thread(target=run_pair, args=(("B1", "B2"),), daemon=True)
    try:
        first.start()
        _join(first)
        assert errors == []
        second.start()
        _join(second)
    finally:
        for gate in engine.hold.values():
            gate.set()
        if first.is_alive():
            _join(first)
        if second.is_alive():
            _join(second)
    assert errors == []
    assert not first.is_alive()
    assert not second.is_alive()
    # Both locks stay referenced here, so identity cannot be confused by address reuse.
    assert locks[0] is not locks[1]
    assert engine.calls == ["A1", "A2", "B1", "B2"]
    assert _contents(store) == ["A1", "re:A1", "A2", "re:A2", "B1", "re:B1", "B2", "re:B2"]
    assert store._turn_loops == {}
