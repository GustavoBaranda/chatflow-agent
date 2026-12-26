"""A tool result that cannot be encoded becomes an error ToolResult (#315).

``to_jsonable()`` turns most unknown values into strings, but a circular reference or a
non-string dict key still fails. That failure used to escape the tool handling: the
whole turn raised ``JsonCodecError`` and rolled back after the tool's side effects had
already happened. It is now reported to the model like any other tool failure.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from chatflow_agent import Runner
from chatflow_agent.core.agent import Agent
from chatflow_agent.core.memory import BaseSessionStore, SessionStore, SQLiteSessionStore
from chatflow_agent.testing import ScriptedEngine, call_tool, reply
from chatflow_agent.types import Role, ToolResult

SESSION = "unencodable"
MARKER = "raw-tool-value-marker"


def _circular() -> Any:
    value: dict[str, Any] = {"marker": MARKER}
    value["self"] = value
    return value


def _bad_key() -> Any:
    return {("tuple", "key"): MARKER}


class _BrokenString:
    def __str__(self) -> str:
        raise RuntimeError("private detail from __str__")


def _too_deep() -> Any:
    # Exercise recursion in asdict during encoding, independent of the C JSON
    # encoder's platform-specific nesting limit.
    @dataclass
    class Result:
        rows: list[Any]

    value: Any = MARKER
    for _ in range(5000):
        value = [value]
    return Result(value)


CASES: dict[str, Callable[[], Any]] = {
    "circular": _circular,
    "non-string-key": _bad_key,
    "broken-str": lambda: {"marker": MARKER, "value": _BrokenString()},
    "too-deep": _too_deep,
}


@pytest.fixture(params=["memory-store", "sqlite-memory", "sqlite-file"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[BaseSessionStore]:
    if request.param == "memory-store":
        yield SessionStore()
        return
    db = ":memory:" if request.param == "sqlite-memory" else tmp_path / "tool.db"
    with SQLiteSessionStore(db) as sqlite_store:
        yield sqlite_store


def _tool_results(store: BaseSessionStore) -> list[ToolResult]:
    session = store.get(SESSION)
    assert session is not None
    return [r for m in session.history if m.role == Role.TOOL for r in (m.tool_results or [])]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", sorted(CASES))
async def test_an_unencodable_result_is_reported_and_the_turn_continues(
    store: BaseSessionStore, caplog: pytest.LogCaptureFixture, case: str
) -> None:
    ran: list[str] = []
    agent = Agent(name="Bot", instructions="x")

    @agent.tool
    def make_value() -> Any:
        """Return a value JSON cannot encode."""
        ran.append("make_value")
        return CASES[case]()

    engine = ScriptedEngine([call_tool("make_value"), reply("I could not read that result.")])
    engine.attach(agent)
    runner = Runner(agent, session_store=store)

    with caplog.at_level(logging.DEBUG):
        response = await runner.run_async(SESSION, "go")

    assert ran == ["make_value"]
    assert response.content == "I could not read that result."
    assert len(engine.calls) == 2, "the model saw the error and took the next step"
    results = _tool_results(store)
    assert len(results) == 1
    result = results[0]
    assert result.is_error is True
    assert isinstance(result.content, str)
    assert "could not be encoded" in result.content
    assert MARKER not in result.content, "the raw value is not sent to the model"
    assert "private detail" not in result.content
    tool_messages = [m for m in engine.calls[1].history if m.role == Role.TOOL]
    assert tool_messages and tool_messages[-1].tool_results == [result]

    errors = [r for r in caplog.records if getattr(r, "event", None) == "turn.tool_error"]
    assert len(errors) == 1
    assert errors[0].error_type == "JsonCodecError"  # type: ignore[attr-defined]
    assert f"[trace_id: {errors[0].turn_id}]" in result.content
    assert MARKER not in caplog.text, "the raw value is not logged"
    assert "private detail" not in caplog.text


@pytest.mark.asyncio
async def test_encodable_results_are_unchanged(store: BaseSessionStore) -> None:
    agent = Agent(name="Bot", instructions="x")

    @agent.tool
    def make_value() -> Any:
        """Return a value with an unknown leaf, which is coerced to a string."""
        return {"when": object.__new__(_Opaque), "n": 1}

    ScriptedEngine([call_tool("make_value"), reply("ok")]).attach(agent)
    runner = Runner(agent, session_store=store)

    response = await runner.run_async(SESSION, "go")

    assert response.content == "ok"
    result = _tool_results(store)[0]
    assert result.is_error is False
    assert result.content == {"when": "opaque", "n": 1}


class _Opaque:
    def __str__(self) -> str:
        return "opaque"
