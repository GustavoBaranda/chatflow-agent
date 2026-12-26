"""Runner.run() and the follow-up turns queued with spawn_turn() (#343)."""

from __future__ import annotations

import asyncio
import gc
import logging
import signal
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from chatflow_agent.channels.cli import CLIChannel
from chatflow_agent.core import runner as runner_module
from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines.base import BaseEngine, EngineTurnResult
from chatflow_agent.core.memory import BaseSessionStore, SessionStore, SQLiteSessionStore
from chatflow_agent.core.runner import Runner
from chatflow_agent.types import Message, Role, ToolCall

SESSION = "5491155554444"  # a phone number, as the WhatsApp channel uses
SAFETY = 10.0
LIMIT = 60.0  # a turn_timeout that only expires when a test moves the loop's clock

Step = Callable[[], Awaitable[None]]


@pytest.fixture(params=["memory", "sqlite-file", "sqlite-memory"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[BaseSessionStore]:
    if request.param == "memory":
        yield SessionStore()
        return
    path = ":memory:" if request.param == "sqlite-memory" else tmp_path / "s.db"
    with SQLiteSessionStore(path) as sqlite_store:
        yield sqlite_store


@pytest.fixture(params=["observed-teardown", "py310-fallback"])
def teardown_strategy(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Run with the default teardown and with the one Python 3.10 uses."""
    if request.param == "py310-fallback":
        monkeypatch.setattr(runner_module, "_TEARDOWN_OBSERVABLE", False)
    return str(request.param)


async def pause() -> None:
    """Really wait, as a provider request does."""
    await asyncio.sleep(0.02)


def advance_clock(seconds: float) -> None:
    """Move the running loop's clock forward, so timeouts expire without a real wait."""
    loop = asyncio.get_running_loop()
    now = loop.time
    loop.time = lambda: now() + seconds  # type: ignore[method-assign]


async def exceed_limit() -> None:
    advance_clock(LIMIT + 1)
    await never()


async def never() -> None:
    await asyncio.sleep(SAFETY)
    raise AssertionError("should have been cancelled")


class Engine(BaseEngine):
    """Calls the ``queue`` tool for each user message in ``queueing``; otherwise replies.

    Every reply waits first (``steps[message]`` or a short pause).
    """

    def __init__(self, *queueing: str, steps: dict[str, Step] | None = None) -> None:
        self.queueing = set(queueing)
        self.steps = steps or {}

    async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
        user = next(m.content for m in reversed(history) if m.role == Role.USER)
        assert isinstance(user, str)
        if user in self.queueing and history[-1].role == Role.USER:
            return EngineTurnResult(tool_calls=[ToolCall(id="c1", name="queue", args={})])
        await self.steps.get(user, pause)()
        return EngineTurnResult(text=f"re:{user}")


class App:
    """A runner whose ``queue`` tool spawns the next message of ``follow_ups``, or is ``tool``."""

    def __init__(
        self,
        engine: Engine,
        *follow_ups: str,
        store: BaseSessionStore | None = None,
        tool: Callable[[], Awaitable[str]] | None = None,
    ) -> None:
        self.tasks: list[asyncio.Task[Any]] = []
        pending = list(follow_ups)

        async def queue() -> str:
            """Queue the next follow-up."""
            self.tasks.append(self.runner.spawn_turn(SESSION, pending.pop(0)))
            return "queued"

        agent = Agent(name="Bot", instructions="x", model="m", tools=[tool or queue])
        self.runner = Runner(agent, session_store=store or SessionStore(), engine=engine)

    def texts(self) -> list[str]:
        context = self.runner.session_store.get(SESSION)
        assert context is not None
        return [str(m.content) for m in context.history if m.content and m.role != Role.TOOL]


def follow_up_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    records = [r for r in caplog.records if "spawn_turn()" in r.getMessage()]
    assert all(r.levelno == logging.WARNING for r in records)
    assert SESSION not in "".join(r.getMessage() for r in records)
    return [r.getMessage() for r in records]


# Completed --------------------------------------------------------------------------------


def test_run_completes_a_queued_follow_up(
    store: BaseSessionStore, teardown_strategy: str, caplog: pytest.LogCaptureFixture
) -> None:
    app = App(Engine("hello"), "later", store=store)

    response = app.runner.run(SESSION, "hello")

    assert response.content == "re:hello"
    assert app.tasks[0].result().content == "re:later"
    assert app.texts() == ["hello", "re:hello", "later", "re:later"]
    assert follow_up_warnings(caplog) == []
    assert app.runner._spawned_turns == set()
    assert runner_module._run_follow_ups == {}


def test_run_completes_a_follow_up_queued_by_a_follow_up(caplog: pytest.LogCaptureFixture) -> None:
    app = App(Engine("one", "two"), "two", "three")

    assert app.runner.run(SESSION, "one").content == "re:one"

    assert app.texts() == ["one", "re:one", "two", "re:two", "three", "re:three"]
    assert follow_up_warnings(caplog) == []


def test_run_completes_a_follow_up_queued_on_another_runner() -> None:
    main_turn_done = asyncio.Event()

    async def after_the_main_turn() -> None:
        await main_turn_done.wait()
        await pause()

    async def end_main_turn() -> None:
        main_turn_done.set()

    other = App(Engine(steps={"elsewhere": after_the_main_turn}))
    spawned: list[asyncio.Task[Any]] = []

    async def queue() -> str:
        """Queue a turn on the other runner."""
        spawned.append(other.runner.spawn_turn(SESSION, "elsewhere"))
        return "queued"

    agent = Agent(name="Main", instructions="x", model="m", tools=[queue])
    engine = Engine("hello", steps={"hello": end_main_turn})
    assert Runner(agent, engine=engine).run("main", "hello").content == "re:hello"

    assert spawned[0].result().content == "re:elsewhere"
    assert other.texts() == ["elsewhere", "re:elsewhere"]


def test_cli_channel_completes_a_queued_follow_up() -> None:
    app = App(Engine("hello"), "later")
    channel = CLIChannel(session_id=SESSION)
    channel.attach(app.runner)

    assert channel.send_message("hello").content == "re:hello"
    assert app.texts() == ["hello", "re:hello", "later", "re:later"]


async def no_wait() -> None:
    """Reply without ever suspending, as a scripted engine does."""


def test_run_completes_a_follow_up_queued_by_a_task_the_turn_has_just_created(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def queue() -> str:
        """Start a task that queues the follow-up in its first step."""

        async def spawn() -> None:
            app.tasks.append(app.runner.spawn_turn(SESSION, "later"))

        background.append(asyncio.create_task(spawn()))
        return "started"

    background: list[asyncio.Task[None]] = []
    app = App(Engine("hello", steps={"hello": no_wait}), tool=queue)

    assert app.runner.run(SESSION, "hello").content == "re:hello"
    assert app.tasks[0].result().content == "re:later"
    assert app.texts() == ["hello", "re:hello", "later", "re:later"]
    assert follow_up_warnings(caplog) == []


def test_run_completes_a_chain_in_which_each_turn_starts_the_task_that_queues_the_next(
    teardown_strategy: str, caplog: pytest.LogCaptureFixture
) -> None:
    """No turn ever suspends, so between two of them there may be no follow-up to wait for."""
    messages = ["m1", "m2", "m3", "m4", "m5"]
    pending = messages[1:]

    async def queue() -> str:
        """Start a task that queues the next follow-up in its first step."""

        async def spawn() -> None:
            app.tasks.append(app.runner.spawn_turn(SESSION, pending.pop(0)))

        background.append(asyncio.create_task(spawn()))
        return "started"

    background: list[asyncio.Task[None]] = []
    app = App(Engine(*messages[:-1], steps=dict.fromkeys(messages, no_wait)), tool=queue)

    assert app.runner.run(SESSION, "m1", turn_timeout=LIMIT).content == "re:m1"
    assert [task.result().content for task in app.tasks] == ["re:m2", "re:m3", "re:m4", "re:m5"]
    assert app.texts() == [text for m in messages for text in (m, f"re:{m}")]
    assert follow_up_warnings(caplog) == []


def test_other_background_tasks_are_still_cancelled(caplog: pytest.LogCaptureFixture) -> None:
    background: list[asyncio.Task[None]] = []

    async def queue() -> str:
        """Start a task that is not a turn."""
        background.append(asyncio.create_task(never()))
        return "started"

    runner = Runner(Agent(name="Bot", instructions="x", model="m", tools=[queue]), engine=Engine("hello"))
    assert runner.run(SESSION, "hello").content == "re:hello"

    assert background[0].cancelled()
    assert follow_up_warnings(caplog) == []


def test_a_failed_follow_up_keeps_the_response_and_is_rolled_back(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def fail() -> None:
        raise RuntimeError("provider down")

    app = App(Engine("hello", steps={"later": fail}), "later")

    assert app.runner.run(SESSION, "hello").content == "re:hello"

    assert isinstance(app.tasks[0].exception(), RuntimeError)
    assert app.texts() == ["hello", "re:hello"]
    assert follow_up_warnings(caplog) == []  # it ended with its own error, not cancelled


def test_a_follow_up_the_application_cancels_is_not_reported(caplog: pytest.LogCaptureFixture) -> None:
    async def cancel_it() -> None:
        app.tasks[0].cancel()
        await pause()

    app = App(Engine("hello", steps={"hello": cancel_it}), "later")

    assert app.runner.run(SESSION, "hello").content == "re:hello"
    assert app.tasks[0].cancelled()
    assert follow_up_warnings(caplog) == []


# Not completed: always reported -----------------------------------------------------------


def test_turn_timeout_bounds_the_wait_for_follow_ups(
    store: BaseSessionStore, teardown_strategy: str, caplog: pytest.LogCaptureFixture
) -> None:
    app = App(Engine("hello", steps={"later": exceed_limit}), "later", store=store)

    response = app.runner.run(SESSION, "hello", turn_timeout=LIMIT)

    assert response.content == "re:hello"
    assert app.tasks[0].cancelled()
    assert app.texts() == ["hello", "re:hello"]  # the follow-up was rolled back
    [message] = follow_up_warnings(caplog)
    assert message.startswith("Runner.run() did not complete 1 turn(s)")
    assert "turn_timeout" in message


def test_one_turn_timeout_covers_a_whole_chain_of_follow_ups(caplog: pytest.LogCaptureFixture) -> None:
    """Each follow-up takes less than the limit, but together they exceed it."""

    async def most_of_half_the_limit() -> None:
        advance_clock(LIMIT * 0.4)

    async def rest_of_the_limit() -> None:
        advance_clock(LIMIT * 0.4)
        await never()

    steps: dict[str, Step] = {
        "two": most_of_half_the_limit,
        "three": most_of_half_the_limit,
        "four": rest_of_the_limit,
    }
    app = App(Engine("one", "two", "three", steps=steps), "two", "three", "four")

    assert app.runner.run(SESSION, "one", turn_timeout=LIMIT).content == "re:one"

    assert [task.cancelled() for task in app.tasks] == [False, False, True]
    assert app.texts() == ["one", "re:one", "two", "re:two", "three", "re:three"]
    [message] = follow_up_warnings(caplog)
    assert message.startswith("Runner.run() did not complete 1 turn(s)")
    assert "turn_timeout" in message


def test_follow_ups_finish_within_turn_timeout(caplog: pytest.LogCaptureFixture) -> None:
    app = App(Engine("hello"), "later")

    assert app.runner.run(SESSION, "hello", turn_timeout=LIMIT).content == "re:hello"
    assert app.texts() == ["hello", "re:hello", "later", "re:later"]
    assert follow_up_warnings(caplog) == []


def test_a_turn_that_times_out_does_not_run_its_follow_ups(
    store: BaseSessionStore, teardown_strategy: str, caplog: pytest.LogCaptureFixture
) -> None:
    app = App(Engine("hello", steps={"hello": exceed_limit}), "later", store=store)

    with pytest.raises(asyncio.TimeoutError):
        app.runner.run(SESSION, "hello", turn_timeout=LIMIT)

    assert app.tasks[0].cancelled()
    assert app.texts() == []
    [message] = follow_up_warnings(caplog)
    assert "failed" in message


def test_a_failed_turn_does_not_run_its_follow_ups(caplog: pytest.LogCaptureFixture) -> None:
    async def fail() -> None:
        raise RuntimeError("provider down")

    app = App(Engine("hello", steps={"hello": fail}), "later")

    with pytest.raises(RuntimeError, match="provider down"):
        app.runner.run(SESSION, "hello")

    assert app.tasks[0].cancelled()
    assert app.texts() == []
    [message] = follow_up_warnings(caplog)
    assert "failed" in message


@pytest.mark.parametrize("interrupted", ["hello", "later"], ids=["during-turn", "during-follow-up"])
@pytest.mark.parametrize("interrupt", ["ctrl-c", KeyboardInterrupt, SystemExit])
def test_an_interrupt_reports_the_unfinished_follow_ups(
    store: BaseSessionStore,
    teardown_strategy: str,
    caplog: pytest.LogCaptureFixture,
    interrupted: str,
    interrupt: type[BaseException] | str,
) -> None:
    """The follow-up is still queued or running when the interrupt arrives."""
    expected = KeyboardInterrupt if isinstance(interrupt, str) else interrupt

    async def raise_interrupt() -> None:
        # From a loop callback, as a Ctrl-C handled while the loop waits.
        def interrupt_loop() -> None:
            if isinstance(interrupt, str):
                signal.raise_signal(signal.SIGINT)
            else:
                raise interrupt

        asyncio.get_running_loop().call_soon(interrupt_loop)
        await never()

    app = App(Engine("hello", steps={interrupted: raise_interrupt}), "later", store=store)

    with pytest.raises(expected):
        app.runner.run(SESSION, "hello")

    assert app.tasks[0].cancelled()
    assert app.texts() == ([] if interrupted == "hello" else ["hello", "re:hello"])
    [message] = follow_up_warnings(caplog)
    assert "interrupted" in message
    assert runner_module._run_follow_ups == {}


def test_an_interrupt_does_not_report_a_follow_up_the_application_cancelled(
    teardown_strategy: str, caplog: pytest.LogCaptureFixture
) -> None:
    async def cancel_it_then_interrupt() -> None:
        def interrupt_loop() -> None:
            raise KeyboardInterrupt

        app.tasks[0].cancel()
        await asyncio.wait([app.tasks[0]])
        asyncio.get_running_loop().call_soon(interrupt_loop)
        await never()

    app = App(Engine("hello", steps={"hello": cancel_it_then_interrupt}), "later")

    with pytest.raises(KeyboardInterrupt):
        app.runner.run(SESSION, "hello")
    assert app.tasks[0].cancelled()
    assert follow_up_warnings(caplog) == []


def test_a_follow_up_queued_while_run_is_closing_is_reported_as_such(
    teardown_strategy: str, caplog: pytest.LogCaptureFixture
) -> None:
    async def queue() -> str:
        """Start a task that queues a follow-up when it is cancelled."""

        async def spawn_in_cleanup() -> None:
            try:
                await never()
            finally:
                app.tasks.append(app.runner.spawn_turn(SESSION, "later"))

        background.append(asyncio.create_task(spawn_in_cleanup()))
        return "started"

    background: list[asyncio.Task[None]] = []
    app = App(Engine("hello"), tool=queue)

    assert app.runner.run(SESSION, "hello").content == "re:hello"

    assert app.tasks[0].cancelled()
    assert app.texts() == ["hello", "re:hello"]
    [message] = follow_up_warnings(caplog)
    assert "closing" in message
    assert "turn_timeout" not in message


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_a_follow_up_that_raises_the_interrupt_itself_is_reported(
    store: BaseSessionStore,
    teardown_strategy: str,
    caplog: pytest.LogCaptureFixture,
    interrupt: type[BaseException],
) -> None:
    """It is rolled back like the others, but ends with that exception instead of cancelled."""
    raised = interrupt("from the follow-up")

    async def queue() -> str:
        """Queue two follow-ups: the second waits for the first."""
        app.tasks.extend(app.runner.spawn_turn(SESSION, text) for text in ("later", "last"))
        return "queued"

    async def raise_it() -> None:
        raise raised

    app = App(Engine("hello", steps={"later": raise_it}), store=store, tool=queue)

    with pytest.raises(interrupt) as caught:
        app.runner.run(SESSION, "hello")

    assert caught.value is raised
    assert app.tasks[0].exception() is raised
    assert app.tasks[1].cancelled()
    assert app.texts() == ["hello", "re:hello"]
    [message] = follow_up_warnings(caplog)
    assert message.startswith("Runner.run() did not complete 2 turn(s)")
    assert "1 ended by a KeyboardInterrupt or SystemExit raised in the turn itself" in message
    assert "1 cancelled because run() was interrupted" in message
    assert runner_module._run_follow_ups == {}


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_a_timed_out_follow_up_that_then_raises_an_interrupt_is_counted_once(
    teardown_strategy: str, caplog: pytest.LogCaptureFixture, interrupt: type[BaseException]
) -> None:
    async def time_out_then_raise() -> None:
        try:
            await exceed_limit()
        finally:
            raise interrupt

    app = App(Engine("hello", steps={"later": time_out_then_raise}), "later")

    with pytest.raises(interrupt):
        app.runner.run(SESSION, "hello", turn_timeout=LIMIT)

    assert app.texts() == ["hello", "re:hello"]
    [message] = follow_up_warnings(caplog)
    assert message.startswith("Runner.run() did not complete 1 turn(s)")
    assert "1 unfinished when the wait for them reached turn_timeout" in message
    assert "raised in the turn itself" not in message


@pytest.mark.parametrize("cleanup_passes", [0, 1, 50])
@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_a_follow_up_queued_in_a_cleanup_after_an_interrupt_is_cancelled_and_reported(
    store: BaseSessionStore,
    teardown_strategy: str,
    caplog: pytest.LogCaptureFixture,
    interrupt: type[BaseException],
    cleanup_passes: int,
) -> None:
    """The interrupt escapes the loop, so asyncio cancels every task then running, but not a
    turn that one of them queues afterwards: nothing else would cancel or finish it."""

    async def queue() -> str:
        """Start a task that queues a follow-up at the end of a cleanup of some loop passes."""

        async def clean_up() -> None:
            try:
                await never()
            finally:
                for _ in range(cleanup_passes):
                    await asyncio.sleep(0)
                app.tasks.append(app.runner.spawn_turn(SESSION, "later"))

        background.append(asyncio.create_task(clean_up()))
        return "started"

    async def interrupt_the_loop() -> None:
        def raise_interrupt() -> None:
            raise interrupt

        asyncio.get_running_loop().call_soon(raise_interrupt)
        await never()

    background: list[asyncio.Task[None]] = []
    app = App(Engine("hello", steps={"hello": interrupt_the_loop}), store=store, tool=queue)

    with pytest.raises(interrupt):
        app.runner.run(SESSION, "hello")
    gc.collect()  # asyncio reports a task destroyed while pending

    assert [task.cancelled() for task in app.tasks] == [True]
    assert app.texts() == []
    [message] = follow_up_warnings(caplog)
    assert message.startswith("Runner.run() did not complete 1 turn(s)")
    assert "closing" in message
    assert [r.getMessage() for r in caplog.records if r.name == "asyncio" and r.levelno >= logging.ERROR] == []
    assert app.runner._spawned_turns == set()
    assert runner_module._run_follow_ups == {}


def test_a_scope_that_fails_to_close_does_not_make_the_turn_look_failed(
    teardown_strategy: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def fail_to_close(pool: object) -> None:
        raise RuntimeError("close failed")

    monkeypatch.setattr(runner_module._ClientPool, "aclose", fail_to_close)
    app = App(Engine("hello", steps={"later": exceed_limit}), "later")

    with pytest.raises(RuntimeError, match="close failed"):
        app.runner.run(SESSION, "hello", turn_timeout=LIMIT)

    assert app.texts() == ["hello", "re:hello"]
    [message] = follow_up_warnings(caplog)
    assert "turn_timeout" in message
    assert "failed" not in message


def test_each_unfinished_follow_up_is_reported_with_its_own_reason(
    teardown_strategy: str, caplog: pytest.LogCaptureFixture
) -> None:
    async def queue() -> str:
        """Queue a follow-up, and start a task that queues two more when it is cancelled."""

        async def spawn_in_cleanup() -> None:
            try:
                await asyncio.Event().wait()  # not a timer: "later" moves the clock
            finally:
                for text in ("cleanup 1", "cleanup 2"):
                    app.tasks.append(app.runner.spawn_turn(SESSION, text))

        background.append(asyncio.create_task(spawn_in_cleanup()))
        app.tasks.append(app.runner.spawn_turn(SESSION, "later"))
        return "started"

    background: list[asyncio.Task[None]] = []
    app = App(Engine("hello", steps={"later": exceed_limit, "cleanup 1": never}), tool=queue)

    assert app.runner.run(SESSION, "hello", turn_timeout=LIMIT).content == "re:hello"

    assert [task.cancelled() for task in app.tasks] == [True, True, True]
    assert app.texts() == ["hello", "re:hello"]
    [message] = follow_up_warnings(caplog)
    assert message.startswith("Runner.run() did not complete 3 turn(s)")
    assert "1 unfinished when the wait for them reached turn_timeout" in message
    assert "2 queued while run() was closing its event loop" in message


def test_a_late_follow_up_ends_before_the_scope_closes(
    teardown_strategy: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Otherwise it could still be sending a request with the pooled client."""
    ended_when_closing: list[bool] = []
    close_pool = runner_module._ClientPool.aclose

    async def record_and_close(pool: Any) -> None:
        ended_when_closing.extend(task.done() for task in app.tasks)
        await close_pool(pool)

    async def queue() -> str:
        """Start a task that queues a follow-up when it is cancelled."""

        async def spawn_in_cleanup() -> None:
            try:
                await never()
            finally:
                app.tasks.append(app.runner.spawn_turn(SESSION, "later"))

        background.append(asyncio.create_task(spawn_in_cleanup()))
        return "started"

    monkeypatch.setattr(runner_module._ClientPool, "aclose", record_and_close)
    background: list[asyncio.Task[None]] = []
    app = App(Engine("hello"), tool=queue)

    assert app.runner.run(SESSION, "hello").content == "re:hello"

    assert ended_when_closing == [True]
    assert len(follow_up_warnings(caplog)) == 1


def test_a_cleanup_can_still_await_the_follow_up_it_queues(
    teardown_strategy: str, caplog: pytest.LogCaptureFixture
) -> None:
    """run() waits for that cleanup, so the follow-up it awaits completes too."""

    async def queue() -> str:
        """Start a task that runs one more turn when it is cancelled."""

        async def run_a_last_turn() -> None:
            try:
                await never()
            finally:
                app.tasks.append(app.runner.spawn_turn(SESSION, "goodbye"))
                await app.tasks[0]

        background.append(asyncio.create_task(run_a_last_turn()))
        return "started"

    background: list[asyncio.Task[None]] = []
    app = App(Engine("hello"), tool=queue)

    assert app.runner.run(SESSION, "hello").content == "re:hello"

    assert app.texts() == ["hello", "re:hello", "goodbye", "re:goodbye"]
    assert follow_up_warnings(caplog) == []


# run_async() ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_async_still_returns_before_the_follow_up_ends(caplog: pytest.LogCaptureFixture) -> None:
    release = asyncio.Event()

    async def wait_for_release() -> None:
        await release.wait()

    app = App(Engine("hello", steps={"later": wait_for_release}), "later")

    assert (await app.runner.run_async(SESSION, "hello")).content == "re:hello"
    assert not app.tasks[0].done()
    release.set()
    assert (await asyncio.wait_for(app.tasks[0], SAFETY)).content == "re:later"
    assert follow_up_warnings(caplog) == []
