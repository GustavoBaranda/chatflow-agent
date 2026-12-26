"""Runner.run() and the follow-up turns queued with spawn_turn() (#343)."""

from __future__ import annotations

import asyncio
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
SHORT = 0.2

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
    """A runner whose ``queue`` tool spawns the next message of ``follow_ups``."""

    def __init__(self, engine: Engine, *follow_ups: str, store: BaseSessionStore | None = None) -> None:
        self.tasks: list[asyncio.Task[Any]] = []
        pending = list(follow_ups)

        async def queue() -> str:
            """Queue the next follow-up."""
            self.tasks.append(self.runner.spawn_turn(SESSION, pending.pop(0)))
            return "queued"

        agent = Agent(name="Bot", instructions="x", model="m", tools=[queue])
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
    app = App(Engine("hello", steps={"later": never}), "later", store=store)

    response = app.runner.run(SESSION, "hello", turn_timeout=SHORT)

    assert response.content == "re:hello"
    assert app.tasks[0].cancelled()
    assert app.texts() == ["hello", "re:hello"]  # the follow-up was rolled back
    [message] = follow_up_warnings(caplog)
    assert message.startswith("Runner.run() did not complete 1 turn(s)")
    assert "turn_timeout" in message


def test_follow_ups_finish_within_turn_timeout(caplog: pytest.LogCaptureFixture) -> None:
    app = App(Engine("hello"), "later")

    assert app.runner.run(SESSION, "hello", turn_timeout=SAFETY).content == "re:hello"
    assert app.texts() == ["hello", "re:hello", "later", "re:later"]
    assert follow_up_warnings(caplog) == []


def test_a_turn_that_times_out_does_not_run_its_follow_ups(
    store: BaseSessionStore, teardown_strategy: str, caplog: pytest.LogCaptureFixture
) -> None:
    app = App(Engine("hello", steps={"hello": never}), "later", store=store)

    with pytest.raises(asyncio.TimeoutError):
        app.runner.run(SESSION, "hello", turn_timeout=SHORT)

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
