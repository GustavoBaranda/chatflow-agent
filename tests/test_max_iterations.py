"""Regression tests for turns that run out of tool iterations."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

import chatflow_agent
from chatflow_agent import (
    Agent,
    BaseEngine,
    ChatFlowError,
    CLIChannel,
    ConfigurationError,
    Handoff,
    Message,
    Runner,
    SessionStore,
    SQLiteSessionStore,
    TelegramChannel,
    ToolCall,
    WhatsAppChannel,
)
from chatflow_agent.core.engine import EngineTurnResult


class ScriptedEngine(BaseEngine):
    def __init__(self, *turns: EngineTurnResult) -> None:
        self.turns = list(turns)

    async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
        return self.turns.pop(0)


def tool_turn(name: str = "step") -> EngineTurnResult:
    return EngineTurnResult(tool_calls=[ToolCall(id="call-1", name=name, args={})])


def starter() -> Agent:
    agent = Agent(name="Starter", instructions="Run a scripted turn.")

    @agent.tool
    def step() -> str:
        return "fixture result"

    return agent


@pytest.mark.parametrize("backend", ["memory", "sqlite-file", "sqlite-memory"])
@pytest.mark.parametrize("handoff", [False, True])
async def test_exhaustion_rolls_back_turn(tmp_path: Path, backend: str, handoff: bool) -> None:
    agent = starter()
    specialist = Agent(name="Specialist", instructions="Handle transfers.")
    agent.add_handoff(specialist)

    @agent.tool
    def transfer() -> Handoff:
        return Handoff(target_agent_name="Specialist", context_updates={"handoff": True})

    db_path = tmp_path / "turn.sqlite"
    store = (
        SessionStore()
        if backend == "memory"
        else SQLiteSessionStore(db_path if backend == "sqlite-file" else ":memory:")
    )
    tool_name = "transfer" if handoff else "step"
    engine = ScriptedEngine(
        EngineTurnResult(text="First turn"),
        tool_turn(tool_name),
        EngineTurnResult(text="Next turn"),
    )
    runner = Runner(starting_agent=agent, engine=engine, session_store=store, max_tool_iterations=1)
    try:
        await runner.run_async("s", "seed", metadata={"keep": "original"})
        original = runner.get_session("s")
        assert original is not None
        history = list(original.history)

        with pytest.raises(ChatFlowError, match="iteration limit") as caught:
            await runner.run_async("s", "private fixture", metadata={"keep": "changed"})

        error = caught.value
        assert isinstance(error, chatflow_agent.MaxIterationsError)
        assert "MaxIterationsError" in chatflow_agent.__all__
        assert error.agent_name == ("Specialist" if handoff else "Starter")
        assert error.max_tool_iterations == 1
        assert error.tool_calls_executed == [tool_name]
        assert "private fixture" not in str(error)

        restored = runner.get_session("s")
        assert restored is not None
        assert restored.history == history
        assert restored.active_agent is agent
        assert restored.metadata == {"keep": "original"}
        if backend == "sqlite-file":
            reopened = SQLiteSessionStore(db_path)
            try:
                other = Runner(starting_agent=agent, engine=engine, session_store=reopened)
                durable = other.get_session("s")
                assert durable is not None
                assert durable.history == history
                assert durable.active_agent is agent
                assert durable.metadata == {"keep": "original"}
            finally:
                reopened.close()
        following = await runner.run_async("s", "continue")
        assert following.active_agent_name == "Starter"
        assert following.content == "Next turn"
    finally:
        if isinstance(store, SQLiteSessionStore):
            store.close()


@pytest.mark.parametrize("value", [0, True, -1, 1.5])
def test_invalid_tool_iteration_limit(value: int | float) -> None:
    with pytest.raises(ConfigurationError, match="max_tool_iterations"):
        Runner(starting_agent=starter(), max_tool_iterations=value)


@pytest.mark.parametrize("value", [False, True, -1, 1.5])
def test_invalid_handoff_limit(value: int | float) -> None:
    with pytest.raises(ConfigurationError, match="max_handoffs_per_turn"):
        Runner(starting_agent=starter(), max_handoffs_per_turn=value)


def test_zero_handoff_limit_is_valid() -> None:
    assert Runner(starting_agent=starter(), max_handoffs_per_turn=0).max_handoffs_per_turn == 0


async def test_rollback_error_takes_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = ScriptedEngine(EngineTurnResult(text="Seed reply"), tool_turn())
    runner = Runner(starting_agent=starter(), engine=engine, max_tool_iterations=1)
    await runner.run_async("s", "seed")
    session = runner.get_session("s")
    assert session is not None

    def fail_restore(*args: object, **kwargs: object) -> None:
        raise RuntimeError("fixture rollback failure")

    monkeypatch.setattr(session, "restore_history", fail_restore)
    with pytest.raises(RuntimeError, match="fixture rollback failure"):
        await runner.run_async("s", "exhaust")


async def test_telegram_uses_configured_exhaustion_fallback() -> None:
    runner = Runner(
        starting_agent=starter(), engine=ScriptedEngine(tool_turn()), max_tool_iterations=1
    )
    channel = TelegramChannel(token="fixture", fallback_message="Please retry")
    channel.attach(runner)
    update = MagicMock()
    update.effective_chat = MagicMock(id=10)
    update.effective_user = MagicMock(username="fixture_user")
    update.message = AsyncMock(text="process")
    context = MagicMock(bot=AsyncMock())

    await channel._handle_message(update, context)

    update.message.reply_text.assert_awaited_once_with("Please retry")


async def test_whatsapp_uses_configured_exhaustion_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = Runner(
        starting_agent=starter(), engine=ScriptedEngine(tool_turn()), max_tool_iterations=1
    )
    channel = WhatsAppChannel(
        verify_token="fixture",
        app_secret="fixture",
        access_token="fixture",
        phone_number_id="1",
        fallback_message="Please retry",
    )
    channel.attach(runner)
    send = AsyncMock()
    monkeypatch.setattr(channel, "_send_outbound_whatsapp", send)

    await channel._process_message_background("wamid.fixture", "15550101010", "process")

    send.assert_awaited_once_with(to_phone="15550101010", text="Please retry")


def test_cli_continues_after_iteration_exhaustion(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    engine = ScriptedEngine(tool_turn(), EngineTurnResult(text="Next reply"))
    channel = CLIChannel()
    channel.attach(Runner(starting_agent=starter(), engine=engine, max_tool_iterations=1))
    replies = iter(["first", "second", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(replies))

    channel.run()

    result = capsys.readouterr()
    assert "Error during processing:" in result.err
    assert "iteration limit" in result.err
    assert "Next reply" in result.out
