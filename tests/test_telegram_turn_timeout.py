"""Optional per-turn timeout on TelegramChannel (#239)."""

from __future__ import annotations

import asyncio
import inspect
import math
import threading
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from chatflow_agent.channels.telegram import TelegramChannel
from chatflow_agent.core._sync_work import _wait_for_sync_work
from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines import BaseEngine
from chatflow_agent.core.engines.base import EngineTurnResult
from chatflow_agent.core.runner import Runner
from chatflow_agent.exceptions import ConfigurationError
from chatflow_agent.types import Message, Role, ToolCall

TOKEN = "123456:FAKE_TELEGRAM_TOKEN"
SAFETY = 5.0


class _ScriptEngine(BaseEngine):
    def __init__(self) -> None:
        self.slow = False
        self.entered = asyncio.Event()

    async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
        last = history[-1]
        text = last.content or ""
        if self.slow and last.role == Role.USER:
            self.entered.set()
            await asyncio.Event().wait()
        if last.role == Role.USER and text == "block":
            return EngineTurnResult(tool_calls=[ToolCall(id="c1", name="hang", args={})])
        return EngineTurnResult(text=f"reply:{text}")


def _update(chat_id: int, text: str) -> tuple[Any, Any]:
    update = MagicMock()
    update.effective_chat = MagicMock(id=chat_id)
    update.effective_user = MagicMock(username="tester")
    update.message = AsyncMock(text=text)
    context = MagicMock()
    context.bot = AsyncMock()
    return update, context


def _channel(engine: BaseEngine, **kwargs: Any) -> tuple[TelegramChannel, Runner]:
    agent = Agent(name="Bot", instructions="Answer.")
    runner = Runner(starting_agent=agent, engine=engine)
    channel = TelegramChannel(
        token=TOKEN,
        fallback_message="FALLBACK_TG",
        **kwargs,
    )
    channel.attach(runner)
    return channel, runner


@pytest.mark.parametrize(
    "bad_value",
    [0, 0.0, -1, -0.01, math.nan, math.inf, -math.inf, True, False, "30"],
)
def test_turn_timeout_rejects_invalid_values(bad_value: Any) -> None:
    with pytest.raises(ConfigurationError, match="turn_timeout"):
        TelegramChannel(token=TOKEN, turn_timeout=bad_value)


def test_turn_timeout_rejects_extreme_integers() -> None:
    with pytest.raises(ConfigurationError, match="turn_timeout"):
        TelegramChannel(token=TOKEN, turn_timeout=10**1000)


def test_turn_timeout_default_is_none_and_keyword_only() -> None:
    channel = TelegramChannel(token=TOKEN)
    assert channel.turn_timeout is None
    param = inspect.signature(TelegramChannel.__init__).parameters["turn_timeout"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is None
    with pytest.raises(TypeError):
        TelegramChannel(TOKEN, "start", "fallback", None, None)  # type: ignore[misc]


@pytest.mark.parametrize("value", [1, 1.5, 30])
def test_turn_timeout_accepts_positive_finite_numbers(value: float) -> None:
    channel = TelegramChannel(token=TOKEN, turn_timeout=value)
    assert channel.turn_timeout == float(value)


@pytest.mark.asyncio
async def test_turn_timeout_none_keeps_the_current_reply() -> None:
    channel, runner = _channel(_ScriptEngine())
    assert channel.turn_timeout is None
    update, context = _update(111, "hello")
    await channel._handle_message(update, context)
    update.message.reply_text.assert_called_once_with("reply:hello")
    session = runner.get_session("111")
    assert session is not None
    assert [message.content for message in session.history] == ["hello", "reply:hello"]


@pytest.mark.asyncio
async def test_slow_engine_timeout_rolls_back_sends_fallback_and_accepts_the_next_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    engine = _ScriptEngine()
    channel, runner = _channel(engine, turn_timeout=0.2)
    kept, kept_context = _update(111, "kept")
    await channel._handle_message(kept, kept_context)
    kept.message.reply_text.assert_called_once_with("reply:kept")

    engine.slow = True
    slow, slow_context = _update(111, "user-secret-phrase")
    with caplog.at_level("ERROR", logger="chatflow_agent.telegram"):
        await asyncio.wait_for(channel._handle_message(slow, slow_context), SAFETY)
    slow.message.reply_text.assert_called_once_with("FALLBACK_TG")
    assert "turn_timeout" in caplog.text
    assert "rolled back" in caplog.text
    assert "user-secret-phrase" not in caplog.text
    assert TOKEN not in caplog.text

    session = runner.get_session("111")
    assert session is not None
    assert [message.content for message in session.history] == ["kept", "reply:kept"]

    engine.slow = False
    nxt, nxt_context = _update(111, "next")
    await asyncio.wait_for(channel._handle_message(nxt, nxt_context), SAFETY)
    nxt.message.reply_text.assert_called_once_with("reply:next")
    assert [message.content for message in session.history] == [
        "kept",
        "reply:kept",
        "next",
        "reply:next",
    ]


@pytest.mark.asyncio
async def test_sync_tool_timeout_does_not_block_another_chat(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """concurrent_updates=False still returns the handler at turn_timeout.

    The hung synchronous tool fences only its own chat. Another chat is answered
    while that tool is still blocked.
    """
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def hang() -> str:
        """Block until the test releases this chat's tool."""
        entered.set()
        release.wait()
        finished.set()
        return "done"

    engine = _ScriptEngine()
    agent = Agent(name="Bot", instructions="Answer.")
    agent.tool(hang)
    runner = Runner(starting_agent=agent, engine=engine)
    channel = TelegramChannel(
        token=TOKEN,
        fallback_message="FALLBACK_TG",
        concurrent_updates=False,
        turn_timeout=0.3,
    )
    channel.attach(runner)

    blocked, blocked_context = _update(111, "block")
    first = asyncio.create_task(channel._handle_message(blocked, blocked_context))
    try:
        assert await asyncio.to_thread(entered.wait, SAFETY)
        with caplog.at_level("ERROR", logger="chatflow_agent.telegram"):
            await asyncio.wait_for(first, SAFETY)
        blocked.message.reply_text.assert_called_once_with("FALLBACK_TG")
        assert "turn_timeout" in caplog.text
        assert TOKEN not in caplog.text
        assert not release.is_set()

        session = runner.get_session("111")
        assert session is not None
        assert session.history == []

        other, other_context = _update(222, "hello")
        await asyncio.wait_for(channel._handle_message(other, other_context), SAFETY)
        other.message.reply_text.assert_called_once_with("reply:hello")
        # The timed-out chat stays fenced until hang() returns. Another chat already replied.
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(_wait_for_sync_work(runner.session_store, "111"), 0.2)
    finally:
        release.set()
        assert await asyncio.to_thread(finished.wait, SAFETY)
        await asyncio.wait_for(_wait_for_sync_work(runner.session_store, "111"), SAFETY)

    again, again_context = _update(111, "again")
    await asyncio.wait_for(channel._handle_message(again, again_context), SAFETY)
    again.message.reply_text.assert_called_once_with("reply:again")
