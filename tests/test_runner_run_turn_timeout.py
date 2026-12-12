"""``Runner.run(..., *, turn_timeout=None)`` forwards the limit to ``run_async()``."""

from __future__ import annotations

import asyncio
import gc
import inspect
import sys
import threading
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import chatflow_agent.core.runner as runner_module
from chatflow_agent.core._sync_work import _registry, _tasks
from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines import BaseEngine
from chatflow_agent.core.engines.base import EngineTurnResult
from chatflow_agent.core.memory import SessionStore, SQLiteSessionStore
from chatflow_agent.core.runner import Runner, _TurnTimeout
from chatflow_agent.core.tools import Tool
from chatflow_agent.types import AgentResponse, Message, Role, ToolCall

SAFETY = 10.0
METADATA = {"channel": "cli", "user": "example_user"}


class ReplyEngine(BaseEngine):
    async def generate_turn_async(self, agent: Agent, history: list[Any]) -> EngineTurnResult:
        return EngineTurnResult(text="Reply")


class BlockingEngine(BaseEngine):
    def __init__(self) -> None:
        self.entered = threading.Event()

    async def generate_turn_async(self, agent: Agent, history: list[Any]) -> EngineTurnResult:
        self.entered.set()
        await asyncio.Event().wait()
        return EngineTurnResult(text="unused")


def _runner(engine: BaseEngine | None = None) -> tuple[Runner, SessionStore]:
    store = SessionStore()
    runner = Runner(
        starting_agent=Agent(name="Guide", instructions="Answer briefly."),
        session_store=store,
        engine=engine or ReplyEngine(),
    )
    return runner, store


def test_run_turn_timeout_is_keyword_only_and_defaults_to_none() -> None:
    params = list(inspect.signature(Runner.run).parameters.values())
    names = [param.name for param in params]
    assert names == ["self", "session_id", "user_message", "metadata", "turn_timeout"]
    assert params[1].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert params[2].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert params[3].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert params[3].default is None
    assert params[4].kind is inspect.Parameter.KEYWORD_ONLY
    assert params[4].default is None
    assert params[4].annotation == float | None


def test_run_rejects_turn_timeout_as_a_positional_argument() -> None:
    runner, _store = _runner()
    with pytest.raises(TypeError):
        runner.run("s", "hello", None, 1.0)  # type: ignore[misc]


def test_run_without_turn_timeout_keeps_the_previous_call_shape() -> None:
    runner, store = _runner()
    first = runner.run("s", "hello")
    second = runner.run("s", "again", METADATA)
    assert first.content == "Reply"
    assert second.content == "Reply"
    session = store.get("s")
    assert session is not None
    assert session.metadata == METADATA
    assert session.active_agent.name == "Guide"
    assert [message.content for message in session.history] == ["hello", "Reply", "again", "Reply"]


def test_run_accepts_explicit_none_and_a_positive_timeout() -> None:
    runner, store = _runner()
    omitted = runner.run("s", "hello")
    explicit = runner.run("s", "again", turn_timeout=None)
    bounded = runner.run("s", "third", turn_timeout=5.0)
    assert omitted.content == explicit.content == bounded.content == "Reply"
    session = store.get("s")
    assert session is not None
    assert len(session.history) == 6


def test_run_forwards_turn_timeout_to_run_async(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[float | None] = []

    async def record(
        self: Runner,
        session_id: str,
        user_message: str,
        metadata: dict[str, Any] | None = None,
        *,
        turn_timeout: float | None = None,
    ) -> AgentResponse:
        seen.append(turn_timeout)
        return AgentResponse(content=user_message, active_agent_name="Guide")

    monkeypatch.setattr(Runner, "run_async", record)
    runner, _store = _runner()
    assert runner.run("s", "plain").content == "plain"
    assert runner.run("s", "none", turn_timeout=None).content == "none"
    assert runner.run("s", "bounded", metadata=METADATA, turn_timeout=1.5).content == "bounded"
    assert seen == [None, None, 1.5]


@pytest.mark.parametrize(
    "value",
    [True, False, 0, -1, -0.5, float("nan"), float("inf"), float("-inf")],
)
def test_run_rejects_invalid_turn_timeout_before_creating_a_session(value: float) -> None:
    runner, store = _runner()
    with pytest.raises(ValueError, match="turn_timeout"):
        runner.run("s", "hello", turn_timeout=value)
    assert store.get("s") is None


def test_run_timeout_rolls_back_the_session_and_keeps_initial_metadata() -> None:
    engine = BlockingEngine()
    runner, store = _runner(engine)
    outcome: list[BaseException] = []

    def invoke() -> None:
        try:
            runner.run("s", "hello", METADATA, turn_timeout=1.0)
        except BaseException as exc:
            outcome.append(exc)

    worker = threading.Thread(target=invoke, daemon=True)
    worker.start()
    try:
        assert engine.entered.wait(SAFETY), "the turn limit expired before the engine started"
        worker.join(SAFETY)
    finally:
        worker.join(SAFETY)
    assert not worker.is_alive()
    assert len(outcome) == 1
    assert isinstance(outcome[0], _TurnTimeout)
    session = store.get("s")
    assert session is not None
    assert session.metadata == METADATA
    assert session.history == []
    assert session.active_agent.name == "Guide"


@pytest.mark.asyncio
async def test_run_inside_a_running_loop_still_raises_before_the_turn() -> None:
    runner, store = _runner()
    with pytest.raises(RuntimeError, match="running event loop"):
        runner.run("s", "hello", turn_timeout=1.0)
    assert store.get("s") is None


@pytest.fixture(params=["task-cancelling", "py310-fallback"])
def teardown_strategy(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Exercise both internal execution paths of ``Runner.run()``."""
    if request.param == "py310-fallback":
        monkeypatch.setattr(runner_module, "_TEARDOWN_OBSERVABLE", False)
    elif sys.version_info < (3, 11):
        pytest.skip("Task.cancelling() needs Python 3.11+")
    return str(request.param)


@pytest.fixture(params=["memory", "sqlite_memory", "sqlite_file"])
def any_store(
    request: pytest.FixtureRequest, tmp_path: Path
) -> Iterator[SessionStore | SQLiteSessionStore]:
    if request.param == "sqlite_file":
        store: SessionStore | SQLiteSessionStore = SQLiteSessionStore(tmp_path / "sessions.db")
    elif request.param == "sqlite_memory":
        store = SQLiteSessionStore(":memory:")
    else:
        store = SessionStore()
    try:
        yield store
    finally:
        if isinstance(store, SQLiteSessionStore):
            store.close()


class ScriptedEngine(BaseEngine):
    """Reply normally unless a message asks to block until cancelled."""

    def __init__(self) -> None:
        self.blocked = threading.Event()

    async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
        last = history[-1]
        if last.content == "slow":
            self.blocked.set()
            await asyncio.Event().wait()
        return EngineTurnResult(text=f"reply:{last.content}")


class SyncToolEngine(BaseEngine):
    """Invoke a named synchronous tool for 'slow', or reply directly otherwise."""

    def __init__(self, tool_name: str) -> None:
        self.tool_name = tool_name
        self.messages: list[str] = []

    async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
        last = history[-1]
        if last.role == Role.USER:
            text = last.content or ""
            self.messages.append(text)
            if text == "slow":
                return EngineTurnResult(
                    tool_calls=[ToolCall(id="call-1", name=self.tool_name, args={"label": text})]
                )
            return EngineTurnResult(text=f"reply:{text}")
        return EngineTurnResult(text="tool-done")


def test_run_both_internal_paths_forward_timeout_and_clean_up_tasks_and_pool(
    teardown_strategy: str,
) -> None:
    stray_cancelled = threading.Event()
    reports: list[dict[str, Any]] = []
    # asyncio keeps only weak references to tasks. Blocked on an Event that only it
    # holds, an unreferenced stray task is garbage the cycle collector may free before
    # the loop teardown, which would then never cancel it.
    strays: list[asyncio.Task[None]] = []

    class StrayTaskEngine(BaseEngine):
        async def generate_turn_async(
            self, agent: Agent, history: list[Message]
        ) -> EngineTurnResult:
            loop = asyncio.get_running_loop()
            loop.set_exception_handler(lambda _loop, ctx: reports.append(ctx))

            async def stray() -> None:
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    stray_cancelled.set()
                    raise RuntimeError("stray cleanup failure") from None

            strays.append(asyncio.create_task(stray()))
            await asyncio.sleep(0)  # the stray task takes its first step
            # A collection at this point used to free the stray task at random under the
            # full suite; forcing one makes the outcome deterministic.
            gc.collect()
            await asyncio.Event().wait()
            return EngineTurnResult(text="unused")

    runner, store = _runner(StrayTaskEngine())
    with pytest.raises(_TurnTimeout):
        runner.run("s", "hello", METADATA, turn_timeout=0.2)

    assert stray_cancelled.is_set()
    assert runner._client_pools == {}
    assert any(
        isinstance(report.get("exception"), RuntimeError)
        and str(report["exception"]) == "stray cleanup failure"
        for report in reports
    )
    session = store.get("s")
    assert session is not None
    assert session.history == []
    assert session.metadata == METADATA


def test_run_timeout_rolls_back_and_session_remains_reusable_across_stores(
    any_store: SessionStore | SQLiteSessionStore,
) -> None:
    engine = ScriptedEngine()
    agent = Agent(name="Guide", instructions="Answer briefly.")
    runner = Runner(starting_agent=agent, session_store=any_store, engine=engine)

    first = runner.run("s", "first", {"turn": 1})
    assert first.content == "reply:first"

    with pytest.raises(_TurnTimeout):
        runner.run("s", "slow", {"turn": 2, "extra": "discarded"}, turn_timeout=0.5)

    assert engine.blocked.is_set()
    assert runner._client_pools == {}

    session = any_store.get("s")
    assert session is not None
    assert [m.content for m in session.history] == ["first", "reply:first"]
    assert session.metadata == {"turn": 1}
    assert session.active_agent.name == "Guide"

    after = runner.run("s", "second", {"turn": 3})
    assert after.content == "reply:second"
    reloaded = any_store.get("s")
    assert reloaded is not None
    assert [m.content for m in reloaded.history] == [
        "first",
        "reply:first",
        "second",
        "reply:second",
    ]
    assert reloaded.metadata == {"turn": 3}

    if isinstance(any_store, SQLiteSessionStore) and any_store.db_path != ":memory:":
        db_path = any_store.db_path
        any_store.close()
        with SQLiteSessionStore(db_path) as reopened:
            reopened.set_agent_resolver(lambda _name: agent)
            persisted = reopened.get("s")
            assert persisted is not None
            assert [m.content for m in persisted.history] == [
                "first",
                "reply:first",
                "second",
                "reply:second",
            ]
            assert persisted.metadata == {"turn": 3}


@pytest.mark.parametrize("raise_in_tool", [False, True])
def test_run_timeout_with_pending_sync_tool_waits_for_executor_and_rolls_back(
    any_store: SessionStore | SQLiteSessionStore,
    raise_in_tool: bool,
    teardown_strategy: str,
) -> None:
    tool_entered = threading.Event()
    tool_release = threading.Event()
    rollback_observed = threading.Event()
    outcome: list[BaseException] = []

    def blocking_tool(label: str) -> str:
        tool_entered.set()
        tool_release.wait(SAFETY)
        if raise_in_tool:
            raise ValueError(f"late failure:{label}")
        return f"done:{label}"

    agent = Agent(
        name="Guide",
        instructions="Answer briefly.",
        tools=[Tool(blocking_tool, name="blocking_tool")],
    )
    engine = SyncToolEngine("blocking_tool")
    runner = Runner(starting_agent=agent, session_store=any_store, engine=engine)

    original_roll_back = runner._roll_back

    async def observed_roll_back(*args: Any, **kwargs: Any) -> None:
        await original_roll_back(*args, **kwargs)
        rollback_observed.set()

    runner._roll_back = observed_roll_back  # type: ignore[method-assign]

    assert runner.run("s", "before").content == "reply:before"

    def invoke() -> None:
        try:
            runner.run("s", "slow", {"attempt": "timed_out"}, turn_timeout=0.5)
        except BaseException as exc:
            outcome.append(exc)

    worker = threading.Thread(target=invoke, daemon=True)
    worker.start()
    try:
        assert tool_entered.wait(SAFETY), "sync tool never started"
        assert rollback_observed.wait(SAFETY), "turn did not time out and roll back"
        # Closing the private event loop waits on shutdown_default_executor() while the
        # synchronous tool thread is still running, so Runner.run() has not returned yet.
        assert worker.is_alive()
    finally:
        tool_release.set()
        worker.join(SAFETY)

    assert not worker.is_alive()
    assert len(outcome) == 1
    assert isinstance(outcome[0], _TurnTimeout)
    assert runner._client_pools == {}
    assert (id(any_store), "s") not in _registry._entries
    assert not _tasks

    session = any_store.get("s")
    assert session is not None
    assert [m.content for m in session.history] == ["before", "reply:before"]
    assert session.metadata == {}

    # A subsequent synchronous call reuses the session cleanly.
    assert runner.run("s", "after", turn_timeout=5.0).content == "reply:after"
    session = any_store.get("s")
    assert session is not None
    assert [m.content for m in session.history] == [
        "before",
        "reply:before",
        "after",
        "reply:after",
    ]


def test_subsequent_run_waits_for_residual_sync_work_without_charging_its_timeout(
    any_store: SessionStore | SQLiteSessionStore,
) -> None:
    tool_entered = threading.Event()
    tool_release = threading.Event()
    async_timed_out = threading.Event()
    release_async_loop = threading.Event()
    second_started = threading.Event()
    second_result: list[AgentResponse | BaseException] = []

    def blocking_tool(label: str) -> str:
        tool_entered.set()
        tool_release.wait(SAFETY)
        return f"done:{label}"

    class TrackingSyncToolEngine(SyncToolEngine):
        async def generate_turn_async(
            self, agent: Agent, history: list[Message]
        ) -> EngineTurnResult:
            last = history[-1]
            if last.role == Role.USER and last.content == "after":
                second_started.set()
            return await super().generate_turn_async(agent, history)

    agent = Agent(
        name="Guide",
        instructions="Answer briefly.",
        tools=[Tool(blocking_tool, name="blocking_tool")],
    )
    engine = TrackingSyncToolEngine("blocking_tool")
    runner = Runner(starting_agent=agent, session_store=any_store, engine=engine)

    def run_async_turn_and_keep_loop_open() -> None:
        async def body() -> None:
            with pytest.raises(_TurnTimeout):
                await runner.run_async("s", "slow", turn_timeout=0.5)
            async_timed_out.set()
            await asyncio.to_thread(release_async_loop.wait, SAFETY)

        asyncio.run(body())

    def invoke_second_run() -> None:
        try:
            second_result.append(runner.run("s", "after", turn_timeout=5.0))
        except BaseException as exc:
            second_result.append(exc)

    async_thread = threading.Thread(target=run_async_turn_and_keep_loop_open, daemon=True)
    sync_thread = threading.Thread(target=invoke_second_run, daemon=True)
    async_thread.start()
    try:
        assert tool_entered.wait(SAFETY), "sync tool never started"
        assert async_timed_out.wait(SAFETY), "run_async did not time out"

        sync_thread.start()
        # While residual sync work is still running, Runner.run() must remain fenced.
        assert not second_started.wait(0.15)
        assert sync_thread.is_alive()
    finally:
        tool_release.set()
        sync_thread.join(SAFETY)
        release_async_loop.set()
        async_thread.join(SAFETY)

    assert not sync_thread.is_alive()
    assert not async_thread.is_alive()
    assert len(second_result) == 1
    assert isinstance(second_result[0], AgentResponse)
    assert second_result[0].content == "reply:after"
    assert (id(any_store), "s") not in _registry._entries
    assert not _tasks


@pytest.mark.skipif(
    sys.version_info < (3, 12), reason="the default executor join is unbounded before 3.12"
)
def test_run_returning_before_a_sync_tool_ends_keeps_the_session_fenced(
    any_store: SessionStore | SQLiteSessionStore,
    teardown_strategy: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On 3.12+ closing run()'s loop stops waiting for the executor after THREAD_JOIN_TIMEOUT.

    run() then raises TimeoutError while the tool is still running. The next turn of the
    session must wait for the tool instead of starting alongside it.
    """
    # 300 seconds in asyncio; read when run()'s loop closes. Shortened so the bound is reached.
    monkeypatch.setattr(asyncio.constants, "THREAD_JOIN_TIMEOUT", 0.2)
    tool_entered = threading.Event()
    tool_release = threading.Event()
    tool_finished = threading.Event()
    second_started = threading.Event()
    second_result: list[AgentResponse | BaseException] = []

    def blocking_tool(label: str) -> str:
        tool_entered.set()
        try:
            tool_release.wait(SAFETY)
            return f"done:{label}"
        finally:
            tool_finished.set()

    class TrackingSyncToolEngine(SyncToolEngine):
        async def generate_turn_async(
            self, agent: Agent, history: list[Message]
        ) -> EngineTurnResult:
            last = history[-1]
            if last.role == Role.USER and last.content == "after":
                second_started.set()
            return await super().generate_turn_async(agent, history)

    agent = Agent(
        name="Guide",
        instructions="Answer briefly.",
        tools=[Tool(blocking_tool, name="blocking_tool")],
    )
    runner = Runner(
        starting_agent=agent,
        session_store=any_store,
        engine=TrackingSyncToolEngine("blocking_tool"),
    )

    def invoke_second_run() -> None:
        try:
            second_result.append(runner.run("s", "after", turn_timeout=5.0))
        except BaseException as exc:
            second_result.append(exc)

    # Create the session first, so the timed turn does not also pay for creating it.
    assert runner.run("s", "before").content == "reply:before"

    sync_thread = threading.Thread(target=invoke_second_run, daemon=True)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(_TurnTimeout):
                runner.run("s", "slow", turn_timeout=0.5)
        assert tool_entered.is_set(), "the turn timed out before the sync tool started"
        assert not tool_finished.is_set(), "run() returned only after the tool ended"
        assert any(
            issubclass(w.category, RuntimeWarning)
            and "executor did not finishing joining" in str(w.message)
            for w in caught
        ), "closing run()'s loop did not report the unjoined executor thread"

        session = any_store.get("s")
        assert session is not None
        assert [m.content for m in session.history] == ["before", "reply:before"]

        sync_thread.start()
        assert not second_started.wait(0.15), "the next turn started while the tool ran"
        assert sync_thread.is_alive()
    finally:
        tool_release.set()
        assert tool_finished.wait(SAFETY)
        if sync_thread.ident is not None:
            sync_thread.join(SAFETY)

    assert not sync_thread.is_alive()
    assert len(second_result) == 1
    assert isinstance(second_result[0], AgentResponse)
    assert second_result[0].content == "reply:after"
    session = any_store.get("s")
    assert session is not None
    assert [m.content for m in session.history] == [
        "before",
        "reply:before",
        "after",
        "reply:after",
    ]
    assert session.metadata == {}
    assert (id(any_store), "s") not in _registry._entries
