"""Anthropic thinking and redacted_thinking blocks are preserved within a turn (#303)."""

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
from chatflow_agent.core.engines.anthropic import _request_fingerprint
from chatflow_agent.exceptions import ProviderError
from chatflow_agent.types import Message, Role, ToolCall, ToolResult

API_KEY = "sk-ant-thinking-test"
SECRET_THOUGHT = "secret-internal-reasoning-xyz"
SECRET_SIGNATURE = "sig-opaque-anthropic-987"
SECRET_REDACTED = "redacted-opaque-blob-456"


def _thinking(text: str = SECRET_THOUGHT, signature: str = SECRET_SIGNATURE) -> dict[str, Any]:
    return {"type": "thinking", "thinking": text, "signature": signature}


def _redacted(data: str = SECRET_REDACTED) -> dict[str, Any]:
    return {"type": "redacted_thinking", "data": data}


def _text(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _tool_use(call_id: str, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"type": "tool_use", "id": call_id, "name": name, "input": args or {}}


def _response(stop_reason: str, *blocks: dict[str, Any]) -> dict[str, Any]:
    return {"content": list(blocks), "stop_reason": stop_reason}


class RecordingAnthropic:
    """Offline Anthropic Messages API mock that records every request payload."""

    def __init__(self, *responses: dict[str, Any]) -> None:
        self.responses = list(responses)
        self.bodies: list[dict[str, Any]] = []
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        return httpx.Response(200, json=self.responses.pop(0))

    def engine(self, *, max_tokens: int = 4096) -> AnthropicEngine:
        return AnthropicEngine(
            api_key=API_KEY,
            http_client=httpx.AsyncClient(transport=self.transport),
            max_tokens=max_tokens,
            max_retries=0,
        )


def _assistant_contents(body: dict[str, Any]) -> list[list[dict[str, Any]]]:
    return [m["content"] for m in body["messages"] if m["role"] == "assistant"]


def _agent(
    name: str = "Claude",
    *,
    instructions: Any = "Be helpful.",
    model: str = "claude-sonnet-4-6",
    **kwargs: Any,
) -> Agent:
    return Agent(
        name=name,
        instructions=instructions,
        provider="anthropic",
        model=model,
        **kwargs,
    )


@pytest.mark.asyncio
async def test_tool_loop_preserves_thinking_empty_thinking_and_redacted_blocks_verbatim() -> None:
    first_blocks = [
        _thinking(SECRET_THOUGHT, SECRET_SIGNATURE),
        _thinking("", "sig-empty"),
        _redacted(SECRET_REDACTED),
        _text("Checking."),
        _tool_use("toolu_1", "lookup", {"key": "A"}),
    ]
    server = RecordingAnthropic(
        _response("tool_use", *first_blocks),
        _response("end_turn", _thinking("done", "sig-2"), _text("Answer.")),
    )
    agent = _agent(engine=server.engine())

    @agent.tool
    def lookup(key: str) -> str:
        """Look up a key."""
        return f"val-{key}"

    runner = Runner(starting_agent=agent, session_store=SessionStore())

    response = await runner.run_async("s", "Look up A")

    assert response.content == "Answer."
    assert _assistant_contents(server.bodies[1]) == [first_blocks]


@pytest.mark.asyncio
async def test_multi_step_tool_loop_preserves_every_step_in_order() -> None:
    step1 = [_thinking("step-1", "sig-1"), _tool_use("toolu_1", "lookup", {"key": "A"})]
    step2 = [_redacted("red-2"), _text("One more."), _tool_use("toolu_2", "lookup", {"key": "B"})]
    server = RecordingAnthropic(
        _response("tool_use", *step1),
        _response("tool_use", *step2),
        _response("end_turn", _text("Done.")),
    )
    agent = _agent(engine=server.engine())

    @agent.tool
    def lookup(key: str) -> str:
        """Look up a key."""
        return f"val-{key}"

    runner = Runner(starting_agent=agent, session_store=SessionStore())

    assert (await runner.run_async("s", "A then B")).content == "Done."
    assert _assistant_contents(server.bodies[2]) == [step1, step2]


@pytest.mark.asyncio
async def test_next_user_turn_omits_previous_turns_thinking_blocks() -> None:
    store = SessionStore()
    server = RecordingAnthropic(
        _response("tool_use", _thinking(), _tool_use("toolu_1", "lookup", {"key": "A"})),
        _response("end_turn", _thinking("final", "sig-f"), _text("First.")),
        _response("end_turn", _text("Second.")),
    )
    agent = _agent(engine=server.engine())

    @agent.tool
    def lookup(key: str) -> str:
        """Look up a key."""
        return "value"

    runner = Runner(starting_agent=agent, session_store=store)

    await runner.run_async("s", "turn 1")
    await runner.run_async("s", "turn 2")

    sent = json.dumps(server.bodies[2])
    assert SECRET_THOUGHT not in sent
    assert SECRET_SIGNATURE not in sent
    assert "thinking" not in sent


@pytest.mark.asyncio
async def test_fingerprint_mismatch_for_system_tools_or_model_omits_thinking() -> None:
    def make_history(fingerprint: str) -> list[Message]:
        blocks = [_thinking(), _tool_use("toolu_1", "lookup", {"key": "A"})]
        return [
            Message(role=Role.USER, content="hi"),
            Message(
                role=Role.MODEL,
                tool_calls=[ToolCall(id="toolu_1", name="lookup", args={"key": "A"})],
                provider_content={
                    "provider": "anthropic",
                    "fingerprint": fingerprint,
                    "blocks": blocks,
                },
            ),
            Message(
                role=Role.TOOL,
                tool_results=[ToolResult(tool_call_id="toolu_1", name="lookup", content="ok")],
            ),
        ]

    base_fp = _request_fingerprint(model="claude-sonnet-4-6", system="sys-1", tools=None)

    cases: list[tuple[Agent, list[Message]]] = [
        # Different system instructions
        (_agent(instructions="sys-2"), make_history(base_fp)),
        # Role.SYSTEM message appended to history changes merged system prompt
        (_agent(instructions="sys-1"), [*make_history(base_fp), Message(role=Role.SYSTEM, content="extra")]),
        # Different model
        (_agent(instructions="sys-1", model="claude-opus-4-6"), make_history(base_fp)),
    ]

    tool_agent = _agent(instructions="sys-1")

    @tool_agent.tool
    def lookup(key: str) -> str:
        """Look up a key."""
        return "ok"

    # Different tools
    cases.append((tool_agent, make_history(base_fp)))

    for agent, history in cases:
        server = RecordingAnthropic(_response("end_turn", _text("ok")))
        await server.engine().generate_turn_async(agent, history)
        serialized = json.dumps(server.bodies[0]["messages"])
        assert SECRET_THOUGHT not in serialized
        assert SECRET_SIGNATURE not in serialized
        assert _assistant_contents(server.bodies[0]) == [
            [{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"key": "A"}}]
        ]


@pytest.mark.parametrize("backend", ["file", "memory"])
@pytest.mark.asyncio
async def test_provider_content_survives_sqlite_round_trip(backend: str, tmp_path: Path) -> None:
    def make_agent(engine: AnthropicEngine | None = None) -> Agent:
        agent = _agent(engine=engine)

        @agent.tool
        def lookup(key: str) -> str:
            """Look up a key."""
            return "value"

        return agent

    target = tmp_path / "thinking.db" if backend == "file" else ":memory:"
    blocks = [_thinking(), _redacted(), _tool_use("toolu_1", "lookup", {"key": "A"})]
    server = RecordingAnthropic(
        _response("tool_use", *blocks),
        _response("end_turn", _text("Done.")),
    )
    store = SQLiteSessionStore(target)
    await Runner(starting_agent=make_agent(server.engine()), session_store=store).run_async(
        "s", "go"
    )
    if backend == "file":
        store.close()
        store = SQLiteSessionStore(target)
    try:
        session = store.get("s")
        assert session is not None
        model_msg = next(m for m in session.history if m.role == Role.MODEL and m.tool_calls)
        assert model_msg.provider_content is not None
        assert model_msg.provider_content["provider"] == "anthropic"
        assert model_msg.provider_content["blocks"] == blocks
    finally:
        store.close()


@pytest.mark.asyncio
async def test_legacy_sqlite_rows_without_provider_content_load_cleanly(tmp_path: Path) -> None:
    db = tmp_path / "legacy.db"
    agent = _agent()
    with SQLiteSessionStore(db) as store:
        store.get_or_create("s", agent)

    rows = [
        (
            "user",
            json.dumps(
                {
                    "role": "user",
                    "content": "old",
                    "tool_calls": None,
                    "tool_results": None,
                    "timestamp": "2026-12-01T09:59:59Z",
                }
            ),
        ),
        (
            "model",
            json.dumps(
                {
                    "role": "model",
                    "content": "hi",
                    "tool_calls": None,
                    "tool_results": None,
                    "timestamp": "2026-12-01T10:00:00Z",
                }
            ),
        ),
    ]
    with sqlite3.connect(db) as conn:
        for role, payload in rows:
            conn.execute(
                "INSERT INTO chatflow_messages (session_id, role, content, message_json) VALUES (?, ?, ?, ?)",
                ("s", role, None, payload),
            )

    with SQLiteSessionStore(db) as store:
        session = store.get("s")
        assert session is not None
        assert all(m.provider_content is None for m in session.history)
        server = RecordingAnthropic(_response("end_turn", _text("Back.")))
        resp = await Runner(starting_agent=_agent(engine=server.engine()), session_store=store).run_async(
            "s", "hello"
        )
        assert resp.content == "Back."


@pytest.mark.asyncio
async def test_handoff_claude_to_openai_to_claude_keeps_requests_valid() -> None:
    claude_server = RecordingAnthropic()
    openai_bodies: list[bytes] = []

    def openai_handler(request: httpx.Request) -> httpx.Response:
        openai_bodies.append(request.content)
        if len(openai_bodies) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_back_to_claude",
                                        "type": "function",
                                        "function": {"name": "transfer_to_claude", "arguments": "{}"},
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    openai_engine = OpenAIEngine(
        api_key="sk-openai-test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(openai_handler)),
        max_retries=0,
    )
    claude_engine = claude_server.engine()

    claude = _agent("Claude", engine=claude_engine)
    openai_agent = Agent(
        name="OpenAI",
        instructions="Route back.",
        provider="openai",
        model="gpt-5.4-mini",
        handoffs=[claude],
        engine=openai_engine,
    )
    claude.add_handoff(openai_agent)

    claude_server.responses = [
        _response("tool_use", _thinking(), _tool_use("toolu_to_oai", "transfer_to_openai", {})),
        _response("end_turn", _text("Back on Claude.")),
    ]

    store = SessionStore()
    runner = Runner(starting_agent=claude, session_store=store, engine=claude_engine)
    response = await runner.run_async("s", "round trip")

    assert response.active_agent_name == "Claude"
    assert response.content == "Back on Claude."
    # OpenAI never receives Anthropic thinking blocks or signatures.
    assert SECRET_THOUGHT.encode() not in openai_bodies[0]
    assert SECRET_SIGNATURE.encode() not in openai_bodies[0]
    assert b"redacted_thinking" not in openai_bodies[0]
    # Back on Claude, its own earlier thinking block from this same turn is preserved cleanly.
    assert _assistant_contents(claude_server.bodies[1])[0][0] == _thinking()
    assert Handoff(target_agent_name="X").target_agent_name == "X"


@pytest.mark.parametrize("engine_kind", ["openai", "gemini"])
@pytest.mark.asyncio
async def test_other_engines_ignore_provider_content(engine_kind: str) -> None:
    sent: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.content)
        if engine_kind == "openai":
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
        return httpx.Response(
            200, json={"candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}}]}
        )

    history = [
        Message(role=Role.USER, content="hi"),
        Message(
            role=Role.MODEL,
            content="checking",
            tool_calls=[ToolCall(id="call_1", name="lookup", args={})],
            provider_content={
                "provider": "anthropic",
                "fingerprint": "abc",
                "blocks": [_thinking(), _redacted(), _tool_use("call_1", "lookup", {})],
            },
        ),
        Message(
            role=Role.TOOL,
            tool_results=[ToolResult(tool_call_id="call_1", name="lookup", content="ok")],
        ),
    ]

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    if engine_kind == "openai":
        engine: OpenAIEngine | GeminiEngine = OpenAIEngine(api_key="k", http_client=client)
        agent = Agent(name="Bot", instructions="x", provider="openai", model="gpt-5.4-mini")
    else:
        engine = GeminiEngine(api_key="k", http_client=client)
        agent = Agent(name="Bot", instructions="x")

    await engine.generate_turn_async(agent, history)

    assert SECRET_THOUGHT.encode() not in sent[0]
    assert SECRET_SIGNATURE.encode() not in sent[0]
    assert SECRET_REDACTED.encode() not in sent[0]


@pytest.mark.asyncio
async def test_rollback_leaves_no_orphaned_provider_content() -> None:
    store = SessionStore()
    server = RecordingAnthropic(
        _response("tool_use", _thinking(), _tool_use("toolu_1", "lookup", {"key": "A"})),
        _response("refusal", _text("nope")),
    )
    agent = _agent(engine=server.engine())

    @agent.tool
    def lookup(key: str) -> str:
        """Look up a key."""
        return "ok"

    runner = Runner(starting_agent=agent, session_store=store)

    with pytest.raises(ProviderError, match="stop_reason=refusal"):
        await runner.run_async("s", "go")

    session = store.get("s")
    assert session is None or session.history == []


@pytest.mark.asyncio
async def test_max_tokens_with_thinking_only_raises_without_leaking(
    caplog: pytest.LogCaptureFixture,
) -> None:
    server = RecordingAnthropic(_response("max_tokens", _thinking(), _redacted()))
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(ProviderError, match="stop_reason=max_tokens") as raised:
            await server.engine(max_tokens=128).generate_turn_async(
                _agent(), [Message(role=Role.USER, content="hi")]
            )

    assert "no content" in str(raised.value)
    for leaked in (SECRET_THOUGHT, SECRET_SIGNATURE, SECRET_REDACTED):
        assert leaked not in str(raised.value)
        assert leaked not in caplog.text


@pytest.mark.asyncio
async def test_max_tokens_with_thinking_and_text_warns_without_leaking(
    caplog: pytest.LogCaptureFixture,
) -> None:
    server = RecordingAnthropic(_response("max_tokens", _thinking(), _text("partial")))
    with caplog.at_level(logging.DEBUG):
        result = await server.engine(max_tokens=128).generate_turn_async(
            _agent(), [Message(role=Role.USER, content="hi")]
        )

    assert result.text == "partial"
    assert any("max_tokens=128" in r.getMessage() for r in caplog.records)
    assert SECRET_THOUGHT not in caplog.text
    assert SECRET_SIGNATURE not in caplog.text


@pytest.mark.asyncio
async def test_provider_content_is_deep_copied_hidden_from_repr_and_never_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    blocks = [_thinking(), _redacted(), _text("ok")]
    payload = _response("end_turn", *blocks)
    server = RecordingAnthropic(payload)

    with caplog.at_level(logging.DEBUG):
        result = await server.engine().generate_turn_async(
            _agent(), [Message(role=Role.USER, content="hi")]
        )

    assert result.provider_content is not None
    # Mutating the returned provider_content must not mutate the original payload.
    result.provider_content["blocks"][0]["thinking"] = "mutated"
    assert payload["content"][0]["thinking"] == SECRET_THOUGHT

    msg = Message(role=Role.MODEL, content="ok", provider_content=result.provider_content)
    assert SECRET_SIGNATURE not in repr(msg)
    assert SECRET_SIGNATURE not in str(msg)
    assert SECRET_REDACTED not in repr(result)
    assert SECRET_SIGNATURE not in caplog.text
    assert SECRET_REDACTED not in caplog.text


@pytest.mark.parametrize(
    "bad_content",
    [
        {"provider": "other", "fingerprint": "fp", "blocks": [_thinking()]},
        {"provider": "anthropic", "fingerprint": "fp", "blocks": []},
        {"provider": "anthropic", "fingerprint": "fp", "blocks": ["not-a-dict"]},
        {"provider": "anthropic", "fingerprint": "fp", "blocks": [{"thinking": "no-type"}]},
        {
            "provider": "anthropic",
            "fingerprint": "fp",
            "blocks": [_thinking(), _tool_use("wrong_id", "lookup", {})],
        },
    ],
)
def test_corrupted_provider_content_falls_back_to_rebuilding(bad_content: dict[str, Any]) -> None:
    engine = AnthropicEngine(api_key=API_KEY)
    history = [
        Message(role=Role.USER, content="hi"),
        Message(
            role=Role.MODEL,
            content="fallback",
            tool_calls=[ToolCall(id="toolu_1", name="lookup", args={"k": "v"})],
            provider_content=bad_content,
        ),
    ]

    messages = engine._format_history(history, fingerprint="fp")

    assert messages[1]["content"] == [
        {"type": "text", "text": "fallback"},
        {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"k": "v"}},
    ]


def test_format_history_without_fingerprint_omits_thinking_blocks() -> None:
    engine = AnthropicEngine(api_key=API_KEY)
    history = [
        Message(role=Role.USER, content="hi"),
        Message(
            role=Role.MODEL,
            content="hello",
            provider_content={
                "provider": "anthropic",
                "fingerprint": "fp",
                "blocks": [_thinking(), _text("hello")],
            },
        ),
    ]

    messages = engine._format_history(history)

    assert messages[1]["content"] == [{"type": "text", "text": "hello"}]
