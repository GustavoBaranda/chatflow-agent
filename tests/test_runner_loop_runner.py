"""_LoopRunner, which drives the event loop of Runner.run() on Python 3.10.

It is tested directly, so that these tests cover it on every Python version."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest

from chatflow_agent.core.runner import _LoopRunner


@pytest.fixture(autouse=True)
def current_loop() -> Iterator[asyncio.AbstractEventLoop]:
    """A loop that is already this thread's current one. It is not _LoopRunner's to close."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    yield loop
    assert not loop.is_closed()
    asyncio.set_event_loop(None)
    loop.close()


def assert_no_current_loop() -> None:
    """As asyncio.run leaves it."""
    with pytest.raises(RuntimeError, match="no current event loop"):
        asyncio.get_event_loop()


def test_its_loop_is_the_current_one_only_while_it_is_open(current_loop: asyncio.AbstractEventLoop) -> None:
    async def main() -> asyncio.AbstractEventLoop:
        return asyncio.get_running_loop()

    with _LoopRunner() as loop_runner:
        loop = loop_runner.get_loop()
        assert loop is not current_loop
        assert asyncio.get_event_loop() is loop  # before anything runs, so this is not the running loop
        assert loop_runner.run(main()) is loop
        assert not loop.is_closed()

    assert loop.is_closed()
    assert_no_current_loop()


@pytest.mark.parametrize("error", [None, RuntimeError("boom"), KeyboardInterrupt(), SystemExit(3)], ids=repr)
def test_everything_the_program_left_open_is_closed_however_it_ends(error: BaseException | None) -> None:
    log: list[str] = []
    worker: list[threading.Thread] = []
    started, release = threading.Event(), threading.Event()

    def work() -> None:
        worker.append(threading.current_thread())
        started.set()
        release.wait(10)
        time.sleep(0.05)  # only an exit that waits for the executor sees the next line
        log.append("worker finished")

    async def numbers() -> AsyncIterator[int]:
        try:
            yield 1
            yield 2
        finally:
            await asyncio.sleep(0)  # needs a loop that still runs
            log.append("generator closed")
            release.set()

    async def clean_up_when_cancelled() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            log.append("task cleaned up")

    generator = numbers()

    async def main() -> str:
        tasks.append(asyncio.create_task(clean_up_when_cancelled()))
        assert await generator.__anext__() == 1
        asyncio.get_running_loop().run_in_executor(None, work)
        assert started.wait(10)
        await asyncio.sleep(0)
        if error is not None:
            raise error
        return "done"

    tasks: list[asyncio.Task[None]] = []
    results: list[str] = []
    caught: list[BaseException] = []
    try:
        with _LoopRunner() as loop_runner:
            loop = loop_runner.get_loop()
            results.append(loop_runner.run(main()))
    except BaseException as err:
        caught.append(err)

    assert results == (["done"] if error is None else [])
    assert len(caught) == (0 if error is None else 1)
    assert error is None or caught[0] is error
    assert log == ["task cleaned up", "generator closed", "worker finished"]
    assert tasks[0].cancelled()
    assert not worker[0].is_alive()
    assert loop.is_closed()
    assert_no_current_loop()


def test_a_task_that_fails_while_it_is_cancelled_is_reported_once() -> None:
    failure = ValueError("failed while cancelled")
    reports: list[dict[str, Any]] = []

    async def fail_when_cancelled() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            raise failure

    async def main() -> str:
        asyncio.get_running_loop().set_exception_handler(lambda loop, context: reports.append(context))
        tasks.append(asyncio.create_task(fail_when_cancelled()))
        await asyncio.sleep(0)
        return "done"

    tasks: list[asyncio.Task[None]] = []
    with _LoopRunner() as loop_runner:
        assert loop_runner.run(main()) == "done"

    [report] = reports
    assert report["exception"] is failure
    assert report["task"] is tasks[0]


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt(), SystemExit(3)], ids=repr)
def test_an_interrupt_raised_during_the_teardown_propagates_and_the_loop_is_closed(interrupt: BaseException) -> None:
    async def interrupt_when_cancelled() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            raise interrupt

    async def main() -> None:
        tasks.append(asyncio.create_task(interrupt_when_cancelled()))
        await asyncio.sleep(0)

    tasks: list[asyncio.Task[None]] = []
    with pytest.raises(type(interrupt)) as caught:
        with _LoopRunner() as loop_runner:
            loop = loop_runner.get_loop()
            loop_runner.run(main())

    assert caught.value is interrupt
    assert loop.is_closed()
    assert_no_current_loop()


@pytest.mark.parametrize("error", [RuntimeError("refused"), KeyboardInterrupt()], ids=repr)
@pytest.mark.parametrize("fails", ["before-setting-it", "after-setting-it", "always"])
def test_a_loop_that_cannot_be_made_current_is_closed(
    monkeypatch: pytest.MonkeyPatch, fails: str, error: BaseException
) -> None:
    created: list[asyncio.AbstractEventLoop] = []
    new_event_loop, set_event_loop = asyncio.new_event_loop, asyncio.set_event_loop

    def record_new_loop() -> asyncio.AbstractEventLoop:
        created.append(new_event_loop())
        return created[-1]

    def fail_to_set(loop: asyncio.AbstractEventLoop | None) -> None:
        if loop is None:
            if fails == "always":
                raise OSError("a second error, which must not replace the first")
            set_event_loop(None)
            return
        if fails == "after-setting-it":
            set_event_loop(loop)
        raise error

    entered = False
    with monkeypatch.context() as patch:
        patch.setattr(asyncio, "new_event_loop", record_new_loop)
        patch.setattr(asyncio, "set_event_loop", fail_to_set)
        with pytest.raises(type(error)) as caught:
            with _LoopRunner():
                entered = True

    assert caught.value is error
    assert not entered
    [loop] = created
    assert loop.is_closed()
    if fails != "always":
        assert_no_current_loop()
