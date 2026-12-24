"""Gemini thought signatures are kept and sent back during tool calls (#306)."""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest

from chatflow_agent import Agent, Handoff, Runner, SessionStore, SQLiteSessionStore
from chatflow_agent.core.engines import AnthropicEngine, GeminiEngine, OpenAIEngine
from chatflow_agent.exceptions import ProviderError
from chatflow_agent.types import Message, Role, ToolCall, ToolResult

API_KEY = "gemini-test-key"
PLACEHOLDER = "skip_thought_signature_validator"


@pytest.fixture(autouse=True)
def default_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GOOGLE_GEMINI_BASE_URL", raising=False)


def _model(*parts: dict[str, Any]) -> dict[str, Any]:
    return {"candidates": [{"content": {"role": "model", "parts": list(parts)}}]}


def _call(name: str, args: dict[str, Any] | None = None, signature: str | None = None) -> dict[str, Any]:
    part: dict[str, Any] = {"functionCall": {"name": name, "args": args or {}}}
    if signature is not None:
        part["thoughtSignature"] = signature
    return part


def _current_turn(contents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Contents after the last user message that carries text (not a functionResponse)."""
    start = 0
    for index, content in enumerate(contents):
        if content.get("role") == "user" and any("text" in part for part in content.get("parts", [])):
            start = index
    return contents[start:]


class StrictGemini:
    """Replays model responses and, like Gemini, rejects a step without its signature."""

    def __init__(self, *responses: dict[str, Any]) -> None:
        self.responses = list(responses)
        self.bodies: list[dict[str, Any]] = []
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        for index, content in enumerate(_current_turn(body["contents"])):
            if content.get("role") != "model":
                continue
            calls = [part for part in content["parts"] if "functionCall" in part]
            if calls and not calls[0].get("thoughtSignature"):
                message = f"Function call `{calls[0]['functionCall']['name']}` in the `{index}.` content block is missing a `thought_signature`."
                return httpx.Response(400, json={"error": {"code": 400, "message": message}})
        return httpx.Response(200, json=self.responses.pop(0))

    def engine(self) -> GeminiEngine:
        return GeminiEngine(
            api_key=API_KEY,
            http_client=httpx.AsyncClient(transport=self.transport),
            max_retries=0,
        )


def _agent(name: str = "Bot", **kwargs: Any) -> Agent:
    return Agent(name=name, instructions="Be helpful.", **kwargs)


def _model_parts(body: dict[str, Any]) -> list[list[dict[str, Any]]]:
    return [content["parts"] for content in body["contents"] if content["role"] == "model"]


@pytest.mark.asyncio
async def test_single_tool_call_sends_its_signature_back() -> None:
    agent = _agent()

    @agent.tool
    def get_weather(city: str) -> str:
        """Weather for a city."""
        return "sunny"

    server = StrictGemini(_model(_call("get_weather", {"city": "Paris"}, "sig-A")), _model({"text": "Sunny."}))
    runner = Runner(starting_agent=agent, session_store=SessionStore(), engine=server.engine())

    response = await runner.run_async("s", "Weather in Paris?")

    assert response.content == "Sunny."
    assert _model_parts(server.bodies[1]) == [
        [{"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}, "thoughtSignature": "sig-A"}]
    ]


@pytest.mark.asyncio
async def test_sequential_calls_send_every_step_signature_back() -> None:
    agent = _agent()

    @agent.tool
    def lookup(key: str) -> str:
        """Look up a key."""
        return f"value-{key}"

    server = StrictGemini(
        _model(_call("lookup", {"key": "A"}, "sig-A")),
        _model(_call("lookup", {"key": "B"}, "sig-B")),
        _model({"text": "Done."}),
    )
    runner = Runner(starting_agent=agent, session_store=SessionStore(), engine=server.engine())

    assert (await runner.run_async("s", "Look up A then B")).content == "Done."
    assert [[part.get("thoughtSignature") for part in parts] for parts in _model_parts(server.bodies[2])] == [
        ["sig-A"],
        ["sig-B"],
    ]


@pytest.mark.asyncio
async def test_parallel_calls_keep_the_signature_only_on_the_first_part() -> None:
    agent = _agent()

    @agent.tool
    def weather(city: str) -> str:
        """Weather."""
        return "sunny"

    @agent.tool
    def clock(city: str) -> str:
        """Time."""
        return "noon"

    server = StrictGemini(
        _model(_call("weather", {"city": "Paris"}, "sig-P"), _call("clock", {"city": "Paris"})),
        _model({"text": "Sunny, noon."}),
    )
    runner = Runner(starting_agent=agent, session_store=SessionStore(), engine=server.engine())

    assert (await runner.run_async("s", "Weather and time?")).content == "Sunny, noon."
    assert _model_parts(server.bodies[1]) == [
        [
            {"functionCall": {"name": "weather", "args": {"city": "Paris"}}, "thoughtSignature": "sig-P"},
            {"functionCall": {"name": "clock", "args": {"city": "Paris"}}},
        ]
    ]


@pytest.mark.asyncio
async def test_handoff_call_signature_is_sent_to_the_next_agent() -> None:
    specialist = _agent("Billing")
    triage = _agent("Triage", handoffs=[specialist])
    handoff_tool = next(t.name for t in triage.get_all_tools())
    server = StrictGemini(_model(_call(handoff_tool, {}, "sig-H")), _model({"text": "Billing here."}))
    runner = Runner(starting_agent=triage, session_store=SessionStore(), engine=server.engine())

    response = await runner.run_async("s", "I need billing")

    assert response.active_agent_name == "Billing"
    assert response.content == "Billing here."
    assert _model_parts(server.bodies[1])[0][0]["thoughtSignature"] == "sig-H"


@pytest.mark.parametrize("backend", ["file", "memory"])
@pytest.mark.asyncio
async def test_signature_survives_sqlite_close_and_reopen(backend: str, tmp_path: Path) -> None:
    def make_agent() -> Agent:
        agent = _agent()

        @agent.tool
        def lookup(key: str) -> str:
            """Look up a key."""
            return "value"

        return agent

    target = tmp_path / "s.db" if backend == "file" else ":memory:"
    first = StrictGemini(_model(_call("lookup", {"key": "A"}, "sig-A")), _model({"text": "First."}))
    store = SQLiteSessionStore(target)
    await Runner(starting_agent=make_agent(), session_store=store, engine=first.engine()).run_async("s", "one")
    if backend == "file":
        store.close()
        store = SQLiteSessionStore(target)
    try:
        session = store.get("s")
        assert session is not None
        stored_calls = [call for m in session.history if m.tool_calls for call in m.tool_calls]
        assert [call.thought_signature for call in stored_calls] == ["sig-A"]

        second = StrictGemini(_model(_call("lookup", {"key": "B"}, "sig-B")), _model({"text": "Second."}))
        await Runner(starting_agent=make_agent(), session_store=store, engine=second.engine()).run_async("s", "two")
        assert [[p.get("thoughtSignature") for p in parts] for parts in _model_parts(second.bodies[1])] == [
            ["sig-A"],
            [None],
            ["sig-B"],
        ]
    finally:
        store.close()


@pytest.mark.asyncio
async def test_session_without_signatures_gets_the_placeholder_on_the_first_call_only(tmp_path: Path) -> None:
    db = tmp_path / "legacy.db"
    agent = _agent()
    with SQLiteSessionStore(db) as store:
        store.get_or_create("s", agent)
    legacy_call = json.dumps(
        {
            "role": "model",
            "content": None,
            "tool_calls": [
                {"id": "c1", "name": "lookup", "args": {"key": "A"}},
                {"id": "c2", "name": "lookup", "args": {"key": "B"}},
            ],
            "tool_results": None,
            "timestamp": "2026-12-01T10:00:00Z",
        }
    )
    legacy_result = json.dumps(
        {
            "role": "tool",
            "content": None,
            "tool_calls": None,
            "tool_results": [
                {"tool_call_id": "c1", "name": "lookup", "content": "a", "is_error": False},
                {"tool_call_id": "c2", "name": "lookup", "content": "b", "is_error": False},
            ],
            "timestamp": "2026-12-01T10:00:01Z",
        }
    )
    with sqlite3.connect(db) as conn:
        for role, payload in [("user", None), ("model", legacy_call), ("tool", legacy_result)]:
            if payload is None:
                payload = json.dumps({"role": "user", "content": "old", "tool_calls": None, "tool_results": None, "timestamp": "2026-12-01T09:59:59Z"})
            conn.execute(
                "INSERT INTO chatflow_messages (session_id, role, content, message_json) VALUES (?, ?, ?, ?)",
                ("s", role, None, payload),
            )

    @agent.tool
    def lookup(key: str) -> str:
        """Look up a key."""
        return "value"

    server = StrictGemini(_model({"text": "Hello again."}))
    with SQLiteSessionStore(db) as store:
        session = store.get("s")
        assert session is not None
        assert all(c.thought_signature is None for m in session.history if m.tool_calls for c in m.tool_calls)
        await Runner(starting_agent=agent, session_store=store, engine=server.engine()).run_async("s", "new")

    assert _model_parts(server.bodies[0]) == [
        [
            {"functionCall": {"name": "lookup", "args": {"key": "A"}, "id": "c1"}, "thoughtSignature": PLACEHOLDER},
            {"functionCall": {"name": "lookup", "args": {"key": "B"}, "id": "c2"}},
        ]
    ]


def test_history_from_another_provider_gets_the_placeholder() -> None:
    engine = GeminiEngine(api_key=API_KEY)
    history = [
        Message(role=Role.USER, content="hi"),
        Message(role=Role.MODEL, tool_calls=[ToolCall(id="call_abc", name="lookup", args={"key": "A"})]),
        Message(role=Role.TOOL, tool_results=[ToolResult(tool_call_id="call_abc", name="lookup", content="a")]),
        Message(role=Role.MODEL, content="ok"),
        Message(role=Role.USER, content="again"),
    ]

    contents = engine._format_history_to_contents(history)

    assert contents[1]["parts"] == [
        {"functionCall": {"name": "lookup", "args": {"key": "A"}, "id": "call_abc"}, "thoughtSignature": PLACEHOLDER}
    ]


def test_message_with_some_signatures_gets_no_placeholder() -> None:
    engine = GeminiEngine(api_key=API_KEY)
    calls = [
        ToolCall(id="c1", name="a", args={}, thought_signature="sig-1"),
        ToolCall(id="c2", name="b", args={}),
    ]
    contents = engine._format_history_to_contents([Message(role=Role.MODEL, tool_calls=calls)])

    assert [part.get("thoughtSignature") for part in contents[0]["parts"]] == ["sig-1", None]


@pytest.mark.parametrize("bad", [123, {"x": 1}, ["sig"]])
@pytest.mark.asyncio
async def test_non_string_signature_is_a_malformed_response(bad: Any) -> None:
    payload = _model({"functionCall": {"name": "lookup", "args": {}}, "thoughtSignature": bad})
    engine = GeminiEngine(
        api_key=API_KEY,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload))),
        max_retries=0,
    )
    with pytest.raises(ProviderError, match="thoughtSignature"):
        await engine.generate_turn_async(_agent(), [Message(role=Role.USER, content="hi")])


def _signed_history() -> list[Message]:
    return [
        Message(role=Role.USER, content="hi"),
        Message(role=Role.MODEL, tool_calls=[ToolCall(id="call_1", name="lookup", args={}, thought_signature="sig-SECRET-9")]),
        Message(role=Role.TOOL, tool_results=[ToolResult(tool_call_id="call_1", name="lookup", content="a")]),
    ]


@pytest.mark.parametrize("engine_kind", ["openai", "anthropic"])
@pytest.mark.asyncio
async def test_other_engines_never_send_the_signature(engine_kind: str) -> None:
    sent: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.content)
        if engine_kind == "openai":
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
        return httpx.Response(200, json={"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    if engine_kind == "openai":
        engine: OpenAIEngine | AnthropicEngine = OpenAIEngine(api_key="k", http_client=client)
        agent = _agent(provider="openai", model="gpt-5.4-mini")
    else:
        engine = AnthropicEngine(api_key="k", http_client=client)
        agent = _agent(provider="anthropic", model="claude-sonnet-4-6")

    await engine.generate_turn_async(agent, _signed_history())

    assert b"sig-SECRET-9" not in sent[0]
    assert b"thought" not in sent[0].lower()


def test_signature_is_not_in_the_tool_call_repr() -> None:
    call = ToolCall(id="c1", name="lookup", args={}, thought_signature="sig-SECRET-9")
    assert "sig-SECRET-9" not in repr(call)
    assert "sig-SECRET-9" not in str(call)


@pytest.mark.asyncio
async def test_signature_is_never_logged(caplog: pytest.LogCaptureFixture) -> None:
    agent = _agent()

    @agent.tool
    def lookup(key: str) -> str:
        """Look up a key."""
        raise RuntimeError("tool failed")

    server = StrictGemini(_model(_call("lookup", {"key": "A"}, "sig-SECRET-9")), _model({"text": "Sorry."}))
    with caplog.at_level(logging.DEBUG):
        await Runner(starting_agent=agent, session_store=SessionStore(), engine=server.engine()).run_async("s", "go")

    assert "sig-SECRET-9" not in caplog.text


def test_handoff_type_is_importable() -> None:
    # Handoff is used by handoff tools; keep the import checked by Ruff and Mypy users.
    assert Handoff(target_agent_name="X").target_agent_name == "X"
