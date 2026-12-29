"""An optional per-output limit applies before a tool result enters history (#299)."""

from __future__ import annotations

import inspect
import json
import logging
from pathlib import Path

import httpx
import pytest

from chatflow_agent import Agent, Runner
from chatflow_agent.core.engines import AnthropicEngine, GeminiEngine, OpenAIEngine
from chatflow_agent.core.memory import SQLiteSessionStore
from chatflow_agent.exceptions import ConfigurationError
from chatflow_agent.testing import ScriptedEngine, call_tool, call_tools, reply
from chatflow_agent.types import Message


@pytest.mark.parametrize("setting", ["true", "false", "-1", "0", "18", "20.0", '"20"'])
def test_invalid_limits_from_json_config(setting: str) -> None:
    with pytest.raises(ConfigurationError, match="max_tool_output_bytes"):
        Runner(Agent(name="A", instructions="x"), max_tool_output_bytes=json.loads(setting))


def test_limit_is_keyword_only() -> None:
    agent = Agent(name="A", instructions="x")
    assert Runner(agent, None, None, None, 5, 10).max_tool_output_bytes is None
    param = inspect.signature(Runner).parameters["max_tool_output_bytes"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is None


async def _run(value: object, limit: int | None = None) -> list[Message]:
    agent = Agent(name="A", instructions="x")

    @agent.tool
    async def fetch() -> object:
        """Fetch a record."""
        return value

    script = ScriptedEngine([call_tool("fetch"), reply("done")])
    script.attach(agent)
    runner = Runner(agent) if limit is None else Runner(agent, max_tool_output_bytes=limit)
    await runner.run_async("session", "fetch")
    return script.calls[1].history


@pytest.mark.parametrize("value", ["x" * 18, {"key": "123456789"}, "☃" * 3])
@pytest.mark.parametrize("limit", [19, 20, 21])
async def test_limit_counts_json_bytes_including_quotes_and_escapes(
    value: object, limit: int
) -> None:
    assert len(json.dumps(value).encode()) == 20
    history = await _run(value, limit)
    assert history[-1].tool_results
    (result,) = history[-1].tool_results
    assert result.content == ({"truncated": True} if limit == 19 else value)
    assert not result.is_error


async def test_sync_result_warns_only_when_replaced(caplog: pytest.LogCaptureFixture) -> None:
    agent = Agent(name="A", instructions="x")
    private = "private tool result"
    size = len(json.dumps(private).encode())

    @agent.tool
    def lookup() -> str:
        """Look up a record."""
        return private

    with caplog.at_level(logging.WARNING, logger="chatflow_agent.runner"):
        for limit in (size, size - 1):
            script = ScriptedEngine([call_tool("lookup"), reply("done")])
            script.attach(agent)
            await Runner(agent, max_tool_output_bytes=limit).run_async("session", "look up")
            results = script.calls[1].history[-1].tool_results
            assert results and not results[0].is_error
            assert results[0].content == (private if limit == size else {"truncated": True})

    assert private not in caplog.text
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert "lookup" in message
    assert f"{size} bytes" in message
    assert f"limit={size - 1}" in message


async def test_unencodable_result_with_limit_is_still_an_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    value: list[object] = ["private tool result"]
    value.append(value)
    history = await _run(value, 19)
    results = history[-1].tool_results
    assert results and results[0].is_error
    assert "could not be encoded" in results[0].content
    assert "private tool result" not in caplog.text
    assert not any(r.levelno == logging.WARNING for r in caplog.records)


async def test_unlimited_by_default() -> None:
    value = {"rows": ["entry"] * 1000}
    history = await _run(value)
    assert history[-1].tool_results
    assert history[-1].tool_results[0].content == value


async def test_limit_is_per_call_and_survives_reopen(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    agent = Agent(name="A", instructions="x")
    private = "unbounded tool output"

    @agent.tool
    async def fetch(large: bool) -> list[str]:
        """Fetch rows."""
        return [private] * 100 if large else ["ok"]

    script = ScriptedEngine(
        [
            call_tools(call_tool("fetch", large=True), call_tool("fetch", large=False)),
            reply("done"),
            reply("later"),
        ]
    )
    script.attach(agent)
    path = tmp_path / "history.db"
    with SQLiteSessionStore(path) as store, caplog.at_level(logging.DEBUG):
        runner = Runner(agent, store, max_tool_output_bytes=19)
        await runner.run_async("session", "fetch both")
        await runner.run_async("session", "follow up")

    assert private not in caplog.text
    with SQLiteSessionStore(path) as reopened:
        session = reopened.get("session")
        assert session is not None
        for history in (script.calls[1].history, script.calls[2].history, session.history):
            results = [r for message in history for r in message.tool_results or []]
            assert [(r.tool_call_id, r.content) for r in results] == [
                ("call_1", {"truncated": True}),
                ("call_2", ["ok"]),
            ]


@pytest.mark.parametrize("provider", ["gemini", "openai", "anthropic"])
async def test_limited_result_on_the_wire(provider: str) -> None:
    history = await _run({"data": "x" * 1000}, 19)
    agent = Agent(name="A", instructions="x")

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        response: dict[str, object]
        if provider == "gemini":
            payload = body["contents"][-1]["parts"][0]["functionResponse"]["response"]
            response = {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}
        elif provider == "openai":
            payload = json.loads(body["messages"][-1]["content"])
            response = {"choices": [{"message": {"content": "ok"}}]}
        else:
            payload = json.loads(body["messages"][-1]["content"][0]["content"])
            response = {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
        assert payload == {"truncated": True}
        return httpx.Response(200, json=response)

    engines = {"gemini": GeminiEngine, "openai": OpenAIEngine, "anthropic": AnthropicEngine}
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        engine = engines[provider](api_key="test", http_client=client)
        await engine.generate_turn_async(agent=agent, history=history)
