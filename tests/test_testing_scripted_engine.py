"""Tests for the public ScriptedEngine test double (#274)."""

import inspect
from pathlib import Path

import httpx
import pytest

import chatflow_agent
import chatflow_agent.testing as testing_module
from chatflow_agent import (
    Agent,
    EngineTurnResult,
    Handoff,
    Message,
    ProviderError,
    Role,
    Runner,
    SessionStore,
    SQLiteSessionStore,
    Tool,
)
from chatflow_agent.testing import (
    ScriptedCall,
    ScriptedEngine,
    ScriptExhaustedError,
    call_tool,
    call_tools,
    fail,
    handoff_to,
    reply,
)


def _tool_results(message: Message) -> list[tuple[str, object, bool]]:
    return [(r.name, r.content, r.is_error) for r in message.tool_results or []]


# --- public surface --------------------------------------------------------------


def test_public_imports_and_engine_turn_result_export() -> None:
    assert chatflow_agent.EngineTurnResult is EngineTurnResult
    assert "EngineTurnResult" in chatflow_agent.__all__
    for name in (
        "ScriptedEngine",
        "ScriptExhaustedError",
        "ScriptedCall",
        "reply",
        "call_tool",
        "call_tools",
        "handoff_to",
        "fail",
    ):
        assert name in testing_module.__all__


def test_module_does_not_import_a_test_framework() -> None:
    source = inspect.getsource(testing_module)
    assert "import pytest" not in source
    assert "import unittest" not in source


# --- replies and tool calls --------------------------------------------------------


async def test_reply_and_tool_call_run_the_real_tool_with_deterministic_ids() -> None:
    agent = Agent(name="Orders", instructions="x")
    seen: list[str] = []

    @agent.tool
    def get_order(order_id: str) -> str:
        seen.append(order_id)
        return f"order {order_id} shipped"

    engine = ScriptedEngine(
        [call_tool("get_order", order_id="A-17"), reply("It shipped."), reply("Second turn.")]
    ).attach(agent)
    runner = Runner(starting_agent=agent)

    first = await runner.run_async("s", "where is my order?")
    second = await runner.run_async("s", "thanks")

    assert seen == ["A-17"]
    assert first.content == "It shipped."
    assert first.tool_calls_executed == ["get_order"]
    assert second.content == "Second turn."
    assert engine.remaining == 0
    model_call = engine.calls[1].history[-2]
    assert model_call.tool_calls is not None
    assert [c.id for c in model_call.tool_calls] == ["call_1"]
    assert _tool_results(engine.calls[1].history[-1]) == [
        ("get_order", "order A-17 shipped", False)
    ]


async def test_tool_call_ids_increase_across_turns_and_batches() -> None:
    agent = Agent(name="Bot", instructions="x")

    @agent.tool
    def ping() -> str:
        return "pong"

    engine = ScriptedEngine(
        [
            call_tools(call_tool("ping"), call_tool("ping")),
            call_tool("ping"),
            reply("done"),
        ]
    ).attach(agent)
    runner = Runner(starting_agent=agent)

    await runner.run_async("s", "go")

    ids = [
        call.id
        for message in engine.calls[-1].history
        if message.tool_calls
        for call in message.tool_calls
    ]
    assert ids == ["call_1", "call_2", "call_3"]


async def test_call_tool_name_is_positional_only() -> None:
    agent = Agent(name="Bot", instructions="x")

    @agent.tool
    def label(tool_name: str) -> str:
        return f"label:{tool_name}"

    engine = ScriptedEngine([call_tool("label", tool_name="x"), reply("ok")]).attach(agent)
    await Runner(starting_agent=agent).run_async("s", "go")

    assert _tool_results(engine.calls[1].history[-1]) == [("label", "label:x", False)]


async def test_invalid_scripted_arguments_reach_the_model_as_an_error_result() -> None:
    agent = Agent(name="Bot", instructions="x")
    calls: list[int] = []

    @agent.tool
    def add_one(value: int) -> int:
        calls.append(value)
        return value + 1

    engine = ScriptedEngine([call_tool("add_one", value="not a number"), reply("sorry")]).attach(
        agent
    )
    response = await Runner(starting_agent=agent).run_async("s", "go")

    assert response.content == "sorry"
    assert calls == []
    [(name, content, is_error)] = _tool_results(engine.calls[1].history[-1])
    assert name == "add_one"
    assert is_error is True
    assert "not a number" not in str(content)


async def test_callable_step_receives_agent_and_history() -> None:
    agent = Agent(name="Bot", instructions="x")
    seen: list[tuple[str, str | None]] = []

    def custom(current: Agent, history: list[Message]) -> EngineTurnResult:
        seen.append((current.name, history[-1].content))
        return EngineTurnResult(text="custom reply")

    ScriptedEngine([custom]).attach(agent)
    response = await Runner(starting_agent=agent).run_async("s", "hello")

    assert response.content == "custom reply"
    assert seen == [("Bot", "hello")]


async def test_callable_step_must_return_an_engine_turn_result() -> None:
    agent = Agent(name="Bot", instructions="x")
    ScriptedEngine([lambda current, history: "plain text"]).attach(agent)  # type: ignore[list-item,arg-type,return-value]

    with pytest.raises(TypeError, match="must return an EngineTurnResult"):
        await Runner(starting_agent=agent).run_async("s", "hello")


# --- handoffs ----------------------------------------------------------------------


async def test_handoff_to_resolves_the_tool_and_switches_agent() -> None:
    billing = Agent(name="Billing", instructions="x")
    triage = Agent(name="Triage", instructions="x", handoffs=[billing])
    engine = ScriptedEngine(
        [handoff_to("Billing", reason="refund"), reply("Billing here.")]
    ).attach(triage, billing)
    runner = Runner(starting_agent=triage)

    response = await runner.run_async("s", "refund please")

    assert response.active_agent_name == "Billing"
    assert response.content == "Billing here."
    assert response.handoff is not None
    assert response.handoff.reason == "refund"
    assert [call.agent_name for call in engine.calls] == ["Triage", "Billing"]


async def test_handoff_to_works_when_the_handoff_tool_name_was_disambiguated() -> None:
    billing = Agent(name="Billing", instructions="x")
    plain = Agent(name="Triage", instructions="x", handoffs=[billing])
    [base_name] = [t.name for t in plain.get_all_tools()]

    triage = Agent(name="Triage", instructions="x", handoffs=[billing])

    def user_tool() -> str:
        return "user tool, not a handoff"

    triage.add_tool(Tool(user_tool, name=base_name))
    names = [t.name for t in triage.get_all_tools()]
    assert names == [base_name, f"{base_name}_2"]

    engine = ScriptedEngine([handoff_to("Billing"), reply("Billing here.")]).attach(
        triage, billing
    )
    response = await Runner(starting_agent=triage).run_async("s", "refund please")

    assert response.active_agent_name == "Billing"
    model_call = engine.calls[1].history[-2]
    assert model_call.tool_calls is not None
    assert [c.name for c in model_call.tool_calls] == [f"{base_name}_2"]


async def test_handoff_tool_pairing_by_position_matches_get_all_tools() -> None:
    """Pins the ordering ScriptedEngine relies on: own tools, then one per handoff."""
    peers = [Agent(name=name, instructions="x") for name in ("Billing", "Support", "Sales")]
    triage = Agent(name="Triage", instructions="x", handoffs=peers)

    def support() -> str:
        return "own tool"

    triage.add_tool(Tool(support, name="transfer_to_support"))
    for peer in peers:
        name = testing_module._handoff_tool_name(triage, peer.name)
        [tool] = [t for t in triage.get_all_tools() if t.name == name]
        result = await tool.execute_async()
        assert isinstance(result, Handoff)
        assert result.target_agent_name == peer.name


async def test_handoff_to_an_unknown_agent_fails_clearly_and_rolls_back() -> None:
    billing = Agent(name="Billing", instructions="x")
    triage = Agent(name="Triage", instructions="x", handoffs=[billing])
    ScriptedEngine([reply("hi"), handoff_to("Legal")]).attach(triage, billing)
    runner = Runner(starting_agent=triage)
    await runner.run_async("s", "first")

    with pytest.raises(ValueError, match=r"handoff_to\('Legal'\).*'Triage'.*'Billing'"):
        await runner.run_async("s", "second")

    session = runner.get_session("s")
    assert session is not None
    assert [m.content for m in session.history] == ["first", "hi"]


async def test_call_tools_mixes_tools_and_a_handoff_in_one_turn() -> None:
    billing = Agent(name="Billing", instructions="x")
    triage = Agent(name="Triage", instructions="x", handoffs=[billing])
    ran: list[str] = []

    @triage.tool
    def note(text: str) -> str:
        ran.append(text)
        return "noted"

    ScriptedEngine(
        [call_tools(call_tool("note", text="before"), handoff_to("Billing")), reply("done")]
    ).attach(triage, billing)
    response = await Runner(starting_agent=triage).run_async("s", "go")

    assert ran == ["before"]
    assert response.active_agent_name == "Billing"
    assert response.tool_calls_executed == ["note", "transfer_to_billing"]


# --- failures, recording, exhaustion ----------------------------------------------


@pytest.mark.parametrize("backend", ["memory", "sqlite-file"])
async def test_fail_rolls_the_turn_back(tmp_path: Path, backend: str) -> None:
    store = SessionStore() if backend == "memory" else SQLiteSessionStore(tmp_path / "s.db")
    try:
        agent = Agent(name="Bot", instructions="x")
        ScriptedEngine([reply("first reply"), fail(ProviderError("quota exceeded"))]).attach(
            agent
        )
        runner = Runner(starting_agent=agent, session_store=store)
        await runner.run_async("s", "first", metadata={"k": "before"})

        with pytest.raises(ProviderError, match="quota exceeded"):
            await runner.run_async("s", "second", metadata={"k": "after"})

        stored = store.get("s")
        assert stored is not None
        assert [m.content for m in stored.history] == ["first", "first reply"]
        assert stored.metadata == {"k": "before"}
    finally:
        if isinstance(store, SQLiteSessionStore):
            store.close()


async def test_calls_record_agent_and_an_independent_history_snapshot() -> None:
    agent = Agent(name="Bot", instructions="x")
    engine = ScriptedEngine([reply("one"), reply("two")]).attach(agent)
    runner = Runner(starting_agent=agent)

    await runner.run_async("s", "first")
    await runner.run_async("s", "second")

    assert all(isinstance(call, ScriptedCall) for call in engine.calls)
    assert [call.agent_name for call in engine.calls] == ["Bot", "Bot"]
    assert [m.content for m in engine.calls[0].history] == ["first"]
    assert [m.content for m in engine.calls[1].history] == ["first", "one", "second"]
    session = runner.get_session("s")
    assert session is not None
    session.history[0].content = "changed"
    assert engine.calls[0].history[0].content == "first"
    assert engine.calls[0].history[0].role == Role.USER


async def test_exhausted_script_raises_an_assertion_error_and_rolls_back() -> None:
    agent = Agent(name="Bot", instructions="x")
    engine = ScriptedEngine([reply("only")]).attach(agent)
    runner = Runner(starting_agent=agent)
    await runner.run_async("s", "first")
    assert engine.remaining == 0

    with pytest.raises(ScriptExhaustedError, match=r"'Bot'.*1 step\(s\)") as excinfo:
        await runner.run_async("s", "second")

    assert isinstance(excinfo.value, AssertionError)
    assert excinfo.value.agent_name == "Bot"
    assert excinfo.value.step_count == 1
    assert len(engine.calls) == 2
    session = runner.get_session("s")
    assert session is not None
    assert [m.content for m in session.history] == ["first", "only"]


# --- attachment and precedence ------------------------------------------------------


async def test_attach_wins_over_provider_and_base_url_and_makes_no_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def no_network(self: httpx.AsyncClient, request: httpx.Request, **kwargs: object) -> None:
        raise AssertionError(f"unexpected HTTP request to {request.url}")

    monkeypatch.setattr(httpx.AsyncClient, "send", no_network)
    remote = Agent(
        name="Remote",
        instructions="x",
        model="gpt-4o",
        provider="openai",
        base_url="https://api.openai.com/v1",
        api_key="sk-fixture",
    )
    engine = ScriptedEngine([reply("scripted")])
    assert engine.attach(remote) is engine
    assert remote.engine is engine

    response = await Runner(starting_agent=remote).run_async("s", "hello")

    assert response.content == "scripted"
    assert len(engine.calls) == 1


def test_attach_rejects_non_agents() -> None:
    with pytest.raises(TypeError, match="Agent instances"):
        ScriptedEngine([]).attach("Bot")  # type: ignore[arg-type]


# --- argument validation of the helpers -----------------------------------------


@pytest.mark.parametrize(
    "build",
    [
        lambda: reply(1),  # type: ignore[arg-type]
        lambda: call_tool(""),
        lambda: handoff_to(""),
        lambda: handoff_to("Billing", reason=1),  # type: ignore[arg-type]
        lambda: call_tools(),
        lambda: call_tools(reply("x")),  # type: ignore[arg-type]
        lambda: fail("boom"),  # type: ignore[arg-type]
        lambda: ScriptedEngine(["not a step"]),  # type: ignore[list-item]
    ],
)
def test_helpers_reject_invalid_arguments(build: object) -> None:
    assert callable(build)
    with pytest.raises(TypeError):
        build()
