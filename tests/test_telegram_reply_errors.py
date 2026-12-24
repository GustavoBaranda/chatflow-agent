"""How TelegramChannel reacts when sending a successful turn's reply fails (#311).

``TimedOut`` and a plain ``NetworkError`` leave delivery uncertain: the chunk may have
reached the chat, so no fallback is sent and the chunk is not retried. ``BadRequest``
is a clear rejection, so the fallback is sent when nothing was delivered yet.
``Forbidden`` usually means the user blocked the bot, where a fallback would fail too,
so it is only logged. Turns that fail or time out keep sending ``fallback_message``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram.error import BadRequest, Forbidden, NetworkError, TimedOut

from chatflow_agent.channels.telegram import TelegramChannel
from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines import BaseEngine
from chatflow_agent.core.engines.base import EngineTurnResult
from chatflow_agent.core.runner import Runner
from chatflow_agent.types import Message

TOKEN = "123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11"
FALLBACK = "FALLBACK_TG"
SECRET_TEXT = "user-secret-message"
CHUNK_1 = "Part 1: " + "A" * 3000
CHUNK_2 = "Part 2: " + "B" * 3000
LONG_REPLY = f"{CHUNK_1}\n\n{CHUNK_2}"


class _Engine(BaseEngine):
    def __init__(self, reply: str = "short reply", error: BaseException | None = None) -> None:
        self.reply = reply
        self.error = error

    async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
        if self.error is not None:
            raise self.error
        return EngineTurnResult(text=self.reply)


def _channel(engine: BaseEngine, **kwargs: Any) -> TelegramChannel:
    channel = TelegramChannel(token=TOKEN, fallback_message=FALLBACK, **kwargs)
    channel.attach(Runner(Agent(name="Bot", instructions="x"), engine=engine))
    return channel


def _update() -> tuple[Any, Any]:
    update = MagicMock()
    update.effective_chat = MagicMock(id=4242, type="private")
    update.effective_user = MagicMock(id=5242, username="user")
    update.message = AsyncMock(text=SECRET_TEXT)
    context = MagicMock()
    context.bot = AsyncMock()
    return update, context


def _scripted(fail_on: str, error: Callable[[], BaseException]) -> tuple[list[str], Any]:
    """reply_text that raises ``error`` once for the chunk starting with ``fail_on``."""
    attempts: list[str] = []

    async def reply_text(text: str) -> None:
        attempts.append(text)
        if text.startswith(fail_on) and attempts.count(text) == 1:
            raise error()

    return attempts, AsyncMock(side_effect=reply_text)


def _assert_logs_only_name_the_error(caplog: pytest.LogCaptureFixture) -> None:
    for record in caplog.records:
        message = record.getMessage()
        assert SECRET_TEXT not in message
        assert TOKEN not in message
        assert "telegram said no" not in message


UNCERTAIN: dict[str, Callable[[], BaseException]] = {
    "TimedOut": lambda: TimedOut("telegram said no"),
    "NetworkError": lambda: NetworkError("telegram said no"),
}


# Uncertain delivery: no fallback, no retry ----------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("error_name", sorted(UNCERTAIN))
@pytest.mark.parametrize(
    ("reply", "fail_on", "expected"),
    [("short reply", "short", ["short reply"]), (LONG_REPLY, "Part 2", [CHUNK_1, CHUNK_2])],
    ids=["first-chunk", "later-chunk"],
)
async def test_uncertain_delivery_sends_no_fallback_and_does_not_retry(
    caplog: pytest.LogCaptureFixture,
    error_name: str,
    reply: str,
    fail_on: str,
    expected: list[str],
) -> None:
    channel = _channel(_Engine(reply))
    update, context = _update()
    attempts, update.message.reply_text = _scripted(fail_on, UNCERTAIN[error_name])

    with caplog.at_level(logging.DEBUG, logger="chatflow_agent.telegram"):
        await channel._handle_message(update, context)

    assert attempts == expected, "no fallback, no retry, and no later chunk"
    assert FALLBACK not in attempts
    assert any(error_name in r.getMessage() for r in caplog.records)
    _assert_logs_only_name_the_error(caplog)


# Clear rejections --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bad_request_on_the_first_chunk_sends_the_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    channel = _channel(_Engine("short reply"))
    update, context = _update()
    attempts, update.message.reply_text = _scripted("short", lambda: BadRequest("telegram said no"))

    with caplog.at_level(logging.DEBUG, logger="chatflow_agent.telegram"):
        await channel._handle_message(update, context)

    assert attempts == ["short reply", FALLBACK]
    assert any("BadRequest" in r.getMessage() for r in caplog.records)
    _assert_logs_only_name_the_error(caplog)


@pytest.mark.asyncio
async def test_bad_request_on_a_later_chunk_stops_without_a_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Part of the reply already reached the chat, as with any other later-chunk error."""
    channel = _channel(_Engine(LONG_REPLY))
    update, context = _update()
    attempts, update.message.reply_text = _scripted("Part 2", lambda: BadRequest("telegram said no"))

    with caplog.at_level(logging.DEBUG, logger="chatflow_agent.telegram"):
        await channel._handle_message(update, context)

    assert attempts == [CHUNK_1, CHUNK_2]
    assert any("BadRequest" in r.getMessage() for r in caplog.records)
    _assert_logs_only_name_the_error(caplog)


@pytest.mark.asyncio
async def test_bad_request_fallback_failure_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    channel = _channel(_Engine("short reply"))
    update, context = _update()
    update.message.reply_text = AsyncMock(side_effect=BadRequest("telegram said no"))

    with caplog.at_level(logging.DEBUG, logger="chatflow_agent.telegram"):
        await channel._handle_message(update, context)

    assert [c.args[0] for c in update.message.reply_text.call_args_list] == ["short reply", FALLBACK]
    assert any("Failed to send Telegram fallback message" in r.getMessage() for r in caplog.records)
    _assert_logs_only_name_the_error(caplog)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "fail_on", "expected"),
    [("short reply", "short", ["short reply"]), (LONG_REPLY, "Part 2", [CHUNK_1, CHUNK_2])],
    ids=["first-chunk", "later-chunk"],
)
async def test_forbidden_is_logged_without_a_fallback(
    caplog: pytest.LogCaptureFixture, reply: str, fail_on: str, expected: list[str]
) -> None:
    channel = _channel(_Engine(reply))
    update, context = _update()
    attempts, update.message.reply_text = _scripted(fail_on, lambda: Forbidden("telegram said no"))

    with caplog.at_level(logging.DEBUG, logger="chatflow_agent.telegram"):
        await channel._handle_message(update, context)

    assert attempts == expected
    assert FALLBACK not in attempts
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert any("Forbidden" in r.getMessage() for r in errors)
    _assert_logs_only_name_the_error(caplog)


# Unchanged paths ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_other_send_errors_keep_sending_the_fallback() -> None:
    channel = _channel(_Engine("short reply"))
    update, context = _update()
    attempts, update.message.reply_text = _scripted("short", lambda: RuntimeError("boom"))

    await channel._handle_message(update, context)

    assert attempts == ["short reply", FALLBACK]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [TimedOut("engine side"), NetworkError("engine side"), RuntimeError("engine side")],
    ids=["TimedOut", "NetworkError", "RuntimeError"],
)
async def test_a_failed_turn_still_gets_the_fallback(error: BaseException) -> None:
    """A Telegram-like error raised by the turn itself is a turn failure, not a send failure."""
    channel = _channel(_Engine(error=error))
    update, context = _update()
    update.message.reply_text = AsyncMock()

    await channel._handle_message(update, context)

    update.message.reply_text.assert_awaited_once_with(FALLBACK)


@pytest.mark.asyncio
async def test_a_timed_out_turn_still_gets_the_fallback() -> None:
    class SlowEngine(BaseEngine):
        async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
            await asyncio.Event().wait()
            return EngineTurnResult(text="never")

    channel = _channel(SlowEngine(), turn_timeout=0.05)
    update, context = _update()
    update.message.reply_text = AsyncMock()

    await channel._handle_message(update, context)

    update.message.reply_text.assert_awaited_once_with(FALLBACK)


@pytest.mark.asyncio
async def test_successful_delivery_is_unchanged() -> None:
    channel = _channel(_Engine(LONG_REPLY))
    update, context = _update()
    update.message.reply_text = AsyncMock()

    await channel._handle_message(update, context)

    assert [c.args[0] for c in update.message.reply_text.call_args_list] == [CHUNK_1, CHUNK_2]
