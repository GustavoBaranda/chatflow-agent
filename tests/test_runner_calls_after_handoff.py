"""Calls after a handoff in the same model response are skipped, not run (#313).

A response can hold a handoff and other calls. The calls before the handoff run as
before. After the first successful handoff, the remaining calls of that response run
neither with the previous agent nor with the new one: each gets an error ``ToolResult``
saying it was skipped because of the transfer, and the new agent decides on its own
turn. With two handoffs, only the first applies.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from chatflow_agent import Runner
from chatflow_agent.core.agent import Agent
from chatflow_agent.core.memory import BaseSessionStore, SessionStore, SQLiteSessionStore
from chatflow_agent.testing import ScriptedEngine, call_tool, call_tools, handoff_to, reply
from chatflow_agent.types import Role, ToolResult

SESSION = "handoff-batch"


@pytest.fixture(params=["memory-store", "sqlite-memory", "sqlite-file"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[BaseSessionStore]:
    if request.param == "memory-store":
        yield SessionStore()
        return
    db = ":memory:" if request.param == "sqlite-memory" else tmp_path / "handoff.db"
    with SQLiteSessionStore(db) as sqlite_store:
        yield sqlite_store


def _agents(ran: list[str]) -> tuple[Agent, Agent, Agent]:
    """A hands off to B and C. A has only_on_a and shared; B has shared."""
    agent_c = Agent(name="C", instructions="Agent C.")
    agent_b = Agent(name="B", instructions="Agent B.")
    agent_a = Agent(name="A", instructions="Agent A.", handoffs=[agent_b, agent_c])

    @agent_a.tool
    def only_on_a() -> str:
        """A tool only A has."""
        ran.append("A.only_on_a")
        return "a"

    @agent_a.tool(name="shared")
    def shared_on_a() -> str:
        """A tool both A and B have."""
        ran.append("A.shared")
        return "a-shared"

    @agent_b.tool(name="shared")
    def shared_on_b() -> str:
        """A tool both A and B have."""
        ran.append("B.shared")
        return "b-shared"

    return agent_a, agent_b, agent_c


def _tool_results(store: BaseSessionStore) -> list[ToolResult]:
    session = store.get(SESSION)
    assert session is not None
    results: list[ToolResult] = []
    for message in session.history:
        if message.role == Role.TOOL:
            results.extend(message.tool_results or [])
    return results


def _call_ids(store: BaseSessionStore) -> list[str]:
    session = store.get(SESSION)
    assert session is not None
    return [call.id for m in session.history if m.role == Role.MODEL for call in (m.tool_calls or [])]


def _assert_skipped(result: ToolResult, target: str) -> None:
    assert result.is_error is True
    assert isinstance(result.content, str)
    assert "skipped" in result.content
    assert f"'{target}'" in result.content


async def _run(store: BaseSessionStore, *steps: Any) -> tuple[Any, list[str], ScriptedEngine]:
    ran: list[str] = []
    agent_a, agent_b, agent_c = _agents(ran)
    engine = ScriptedEngine(steps).attach(agent_a, agent_b, agent_c)
    runner = Runner(agent_a, session_store=store)
    response = await runner.run_async(SESSION, "go")
    return response, ran, engine


@pytest.mark.asyncio
async def test_unknown_tool_returns_an_error_and_the_agent_recovers(store: BaseSessionStore) -> None:
    response, ran, _ = await _run(store, call_tool("missing"), reply("recovered"))

    assert ran == []
    assert response.content == "recovered"
    (result,) = _tool_results(store)
    assert [result.tool_call_id] == _call_ids(store)
    assert result.name == "missing"
    assert result.is_error is True
    assert result.content == "Error: Tool 'missing' not found on agent 'A'."


@pytest.mark.asyncio
async def test_unknown_tool_keeps_its_place_between_valid_calls(store: BaseSessionStore) -> None:
    response, ran, _ = await _run(
        store,
        call_tools(call_tool("only_on_a"), call_tool("missing"), call_tool("shared")),
        reply("done"),
    )

    assert ran == ["A.only_on_a", "A.shared"]
    assert response.content == "done"
    results = _tool_results(store)
    assert [r.tool_call_id for r in results] == _call_ids(store)
    assert [(r.name, r.is_error, r.content) for r in results] == [
        ("only_on_a", False, "a"),
        ("missing", True, "Error: Tool 'missing' not found on agent 'A'."),
        ("shared", False, "a-shared"),
    ]


@pytest.mark.asyncio
async def test_unknown_tool_after_a_handoff_is_skipped_before_lookup(store: BaseSessionStore) -> None:
    response, ran, _ = await _run(
        store, call_tools(handoff_to("B"), call_tool("missing")), reply("B answers")
    )

    assert ran == []
    assert response.active_agent_name == "B"
    assert response.content == "B answers"
    results = _tool_results(store)
    assert [r.tool_call_id for r in results] == _call_ids(store)
    handoff, skipped = results
    assert handoff.is_error is False
    assert skipped.name == "missing"
    _assert_skipped(skipped, "B")
    assert "not found" not in str(skipped.content)
    assert "missing" not in response.tool_calls_executed


@pytest.mark.asyncio
async def test_a_tool_of_the_previous_agent_after_a_handoff_does_not_run(
    store: BaseSessionStore,
) -> None:
    response, ran, engine = await _run(
        store, call_tools(handoff_to("B"), call_tool("only_on_a")), reply("B answers")
    )

    assert ran == [], "A's tool did not run after the transfer"
    assert response.active_agent_name == "B"
    assert response.content == "B answers"
    assert response.handoff is not None and response.handoff.target_agent_name == "B"
    assert [call.agent_name for call in engine.calls] == ["A", "B"], "B decides on its own turn"
    results = _tool_results(store)
    assert results[0].content["status"] == "HANDOFF_SUCCESS"  # type: ignore[index]
    _assert_skipped(results[1], "B")
    assert [r.tool_call_id for r in results] == _call_ids(store), "call/result parity"
    assert "only_on_a" not in response.tool_calls_executed


@pytest.mark.asyncio
async def test_a_tool_the_new_agent_also_has_is_not_run_either(store: BaseSessionStore) -> None:
    response, ran, _ = await _run(
        store, call_tools(handoff_to("B"), call_tool("shared")), reply("B answers")
    )

    assert ran == [], "neither A's nor B's version ran"
    assert response.active_agent_name == "B"
    _assert_skipped(_tool_results(store)[1], "B")


@pytest.mark.asyncio
async def test_with_two_handoffs_only_the_first_applies(store: BaseSessionStore) -> None:
    response, _, engine = await _run(
        store, call_tools(handoff_to("B"), handoff_to("C")), reply("B answers")
    )

    assert response.active_agent_name == "B"
    assert response.handoff is not None and response.handoff.target_agent_name == "B"
    assert [call.agent_name for call in engine.calls] == ["A", "B"]
    results = _tool_results(store)
    assert results[0].content["status"] == "HANDOFF_SUCCESS"  # type: ignore[index]
    _assert_skipped(results[1], "B")
    assert sum(
        isinstance(r.content, dict) and r.content.get("status") == "HANDOFF_SUCCESS" for r in results
    ) == 1
    assert [r.tool_call_id for r in results] == _call_ids(store)


@pytest.mark.asyncio
async def test_calls_before_the_handoff_still_run(store: BaseSessionStore) -> None:
    response, ran, _ = await _run(
        store,
        call_tools(call_tool("only_on_a"), call_tool("shared"), handoff_to("B"), call_tool("shared")),
        reply("B answers"),
    )

    assert ran == ["A.only_on_a", "A.shared"]
    assert response.active_agent_name == "B"
    results = _tool_results(store)
    assert [r.content for r in results[:2]] == ["a", "a-shared"]
    assert results[2].content["status"] == "HANDOFF_SUCCESS"  # type: ignore[index]
    _assert_skipped(results[3], "B")
    assert [r.tool_call_id for r in results] == _call_ids(store)
    assert response.tool_calls_executed[:2] == ["only_on_a", "shared"]


@pytest.mark.asyncio
async def test_the_handoff_limit_still_applies(store: BaseSessionStore) -> None:
    ran: list[str] = []
    agent_a, agent_b, agent_c = _agents(ran)
    ScriptedEngine(
        [call_tools(handoff_to("B"), call_tool("only_on_a")), reply("A answers")]
    ).attach(agent_a, agent_b, agent_c)
    runner = Runner(agent_a, session_store=store, max_handoffs_per_turn=0)

    response = await runner.run_async(SESSION, "go")

    assert response.active_agent_name == "A"
    assert ran == []
    results = _tool_results(store)
    assert results[0].content == "Maximum agent transfers exceeded for a single turn."
    assert results[1].is_error is True
    assert "maximum agent transfers" in str(results[1].content)
