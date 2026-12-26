"""Consistent JSON encoding for tool results and metadata across engines/stores (#167)."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel

import chatflow_agent
from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines import AnthropicEngine, BaseEngine, EngineTurnResult, OpenAIEngine
from chatflow_agent.core.json_codec import (
    check_finite_json,
    dumps_json,
    encode_tool_content,
    to_jsonable,
)
from chatflow_agent.core.memory import SessionStore, SQLiteSessionStore
from chatflow_agent.core.runner import Runner
from chatflow_agent.exceptions import JsonCodecError, ProviderError
from chatflow_agent.testing import ScriptedEngine, call_tool, fail, reply
from chatflow_agent.types import Handoff, Message, Role, ToolCall, ToolResult

WHEN = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)


class _Probe(BaseModel):
    label: str


class _Odd:
    def __str__(self) -> str:
        return "odd-object"


class ScriptedTransport(httpx.AsyncBaseTransport):
    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.response


def _client(response: httpx.Response) -> tuple[httpx.AsyncClient, ScriptedTransport]:
    transport = ScriptedTransport(response)
    return httpx.AsyncClient(transport=transport), transport


@pytest.mark.parametrize(
    "value, expected",
    [
        (WHEN, "2026-01-02T03:04:05+00:00"),
        (_Probe(label="x"), {"label": "x"}),
        (_Odd(), "odd-object"),
        ({"when": WHEN}, {"when": "2026-01-02T03:04:05+00:00"}),
    ],
)
def test_to_jsonable_coerces(value, expected):
    assert to_jsonable(value) == expected


def test_encode_tool_content_matches_across_shapes():
    payload = {"when": WHEN, "probe": _Probe(label="ok")}
    encoded = encode_tool_content(payload)
    assert json.loads(encoded) == {
        "when": "2026-01-02T03:04:05+00:00",
        "probe": {"label": "ok"},
    }


@pytest.mark.parametrize("engine_name", ["openai", "anthropic"])
@pytest.mark.asyncio
async def test_engines_encode_datetime_tool_results(engine_name: str):
    history = [
        Message(role=Role.USER, content="hi"),
        Message(
            role=Role.MODEL,
            content=None,
            tool_calls=[ToolCall(id="c1", name="when", args={})],
        ),
        Message(
            role=Role.TOOL,
            tool_results=[
                ToolResult(
                    tool_call_id="c1",
                    name="when",
                    content={"when": WHEN},
                )
            ],
        ),
    ]
    if engine_name == "openai":
        response = httpx.Response(200, json={"choices": [{"message": {"content": "done"}}]})
        client, transport = _client(response)
        engine = OpenAIEngine(api_key="k", http_client=client)
        agent = Agent(name="A", instructions="x", model="gpt-4o-mini")
        try:
            await engine.generate_turn_async(agent=agent, history=history)
            body = json.loads(transport.requests[-1].content.decode())
            tool_msg = next(m for m in body["messages"] if m.get("role") == "tool")
            assert json.loads(tool_msg["content"]) == {"when": "2026-01-02T03:04:05+00:00"}
        finally:
            await client.aclose()
    else:
        response = httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "done"}],
                "stop_reason": "end_turn",
            },
        )
        client, transport = _client(response)
        engine = AnthropicEngine(api_key="k", http_client=client)
        agent = Agent(name="A", instructions="x", model="claude-3-5-haiku-latest")
        try:
            await engine.generate_turn_async(agent=agent, history=history)
            body = json.loads(transport.requests[-1].content.decode())
            tool_block = None
            for msg in body["messages"]:
                content = msg.get("content")
                if not isinstance(content, list):
                    continue
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        tool_block = block
                        break
                if tool_block is not None:
                    break
            assert tool_block is not None
            assert json.loads(tool_block["content"]) == {"when": "2026-01-02T03:04:05+00:00"}
        finally:
            await client.aclose()


@pytest.mark.asyncio
async def test_openai_non_string_tool_call_id_is_provider_error():
    response = httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": 123,
                                "function": {"name": "f", "arguments": "{}"},
                            }
                        ]
                    }
                }
            ]
        },
    )
    client, _transport = _client(response)
    engine = OpenAIEngine(api_key="k", http_client=client)
    agent = Agent(name="A", instructions="x", model="gpt-4o-mini")
    try:
        with pytest.raises(ProviderError, match="tool call's id is not a string"):
            await engine.generate_turn_async(
                agent=agent, history=[Message(role=Role.USER, content="hi")]
            )
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_openai_falsy_invalid_tool_call_id_is_provider_error():
    """Present-but-invalid ids (e.g. False) must not be replaced by call_{idx}."""
    response = httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": False,
                                "function": {"name": "f", "arguments": "{}"},
                            }
                        ]
                    }
                }
            ]
        },
    )
    client, _transport = _client(response)
    engine = OpenAIEngine(api_key="k", http_client=client)
    agent = Agent(name="A", instructions="x", model="gpt-4o-mini")
    try:
        with pytest.raises(ProviderError, match="tool call's id is not a string"):
            await engine.generate_turn_async(
                agent=agent, history=[Message(role=Role.USER, content="hi")]
            )
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_openai_missing_tool_call_id_is_synthesized():
    response = httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {
                        "content": "done",
                        "tool_calls": [
                            {
                                "function": {"name": "f", "arguments": "{}"},
                            }
                        ],
                    }
                }
            ]
        },
    )
    client, _transport = _client(response)
    engine = OpenAIEngine(api_key="k", http_client=client)
    agent = Agent(name="A", instructions="x", model="gpt-4o-mini")
    try:
        result = await engine.generate_turn_async(
            agent=agent, history=[Message(role=Role.USER, content="hi")]
        )
        assert re.fullmatch(r"call_[0-9a-f]{24}", result.tool_calls[0].id)
    finally:
        await client.aclose()


class _EchoEngine(BaseEngine):
    async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
        return EngineTurnResult(text="ok")


@pytest.mark.parametrize("store_kind", ["memory", "sqlite_file", "sqlite_memory"])
@pytest.mark.asyncio
async def test_metadata_datetime_works_across_stores(store_kind: str, tmp_path: Path):
    agent = Agent(name="A", instructions="x")
    if store_kind == "memory":
        store: SessionStore | SQLiteSessionStore = SessionStore()
    elif store_kind == "sqlite_memory":
        store = SQLiteSessionStore(":memory:")
    else:
        store = SQLiteSessionStore(tmp_path / "s.db")

    runner = Runner(starting_agent=agent, session_store=store, engine=_EchoEngine())
    try:
        result = await runner.run_async("s1", "hi", metadata={"at": WHEN})
        assert result.content == "ok"
        session = store.get("s1")
        assert session is not None
        assert session.metadata["at"] in (WHEN, "2026-01-02T03:04:05+00:00")
    finally:
        close = getattr(store, "close", None)
        if close is not None:
            close()


@pytest.mark.parametrize("store_kind", ["memory", "sqlite_file", "sqlite_memory"])
@pytest.mark.asyncio
async def test_tool_returning_datetime_and_object_across_stores(store_kind: str, tmp_path: Path):
    agent = Agent(name="A", instructions="x", model="gpt-4o-mini")

    @agent.tool
    def stamp() -> dict:
        return {"when": WHEN, "odd": _Odd()}

    payloads = [
        {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": "c1",
                                "function": {"name": "stamp", "arguments": "{}"},
                            }
                        ]
                    }
                }
            ]
        },
        {"choices": [{"message": {"content": "done"}}]},
    ]

    class _QueueTransport(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self._payloads = iter(payloads)

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=next(self._payloads))

    client = httpx.AsyncClient(transport=_QueueTransport())
    engine = OpenAIEngine(api_key="k", http_client=client)

    if store_kind == "memory":
        store: SessionStore | SQLiteSessionStore = SessionStore()
    elif store_kind == "sqlite_memory":
        store = SQLiteSessionStore(":memory:")
    else:
        store = SQLiteSessionStore(tmp_path / "t.db")

    runner = Runner(starting_agent=agent, session_store=store, engine=engine)
    try:
        result = await runner.run_async("s1", "hi")
        assert result.content == "done"
        session = store.get("s1")
        assert session is not None
        tool_msgs = [m for m in session.history if m.role == Role.TOOL]
        assert tool_msgs
        content = tool_msgs[0].tool_results[0].content
        assert content["when"] == "2026-01-02T03:04:05+00:00"
        assert content["odd"] == "odd-object"
    finally:
        await client.aclose()
        close = getattr(store, "close", None)
        if close is not None:
            close()


def test_dumps_json_rejects_unserializable_metadata():
    with pytest.raises(JsonCodecError):
        dumps_json({"invalid": object()}, what="Session metadata")


@pytest.mark.parametrize("encode", [dumps_json, check_finite_json])
def test_strict_metadata_wraps_conversion_errors(encode):
    class BrokenDateTime(datetime):
        def isoformat(self) -> str:
            raise RuntimeError("private detail")

    with pytest.raises(JsonCodecError) as exc_info:
        encode({"when": BrokenDateTime(2026, 1, 1)}, what="Session metadata")
    assert exc_info.value.what == "Session metadata"
    assert isinstance(exc_info.value.__cause__, RuntimeError)


def test_to_jsonable_wraps_circular_references():
    cycle: dict = {}
    cycle["self"] = cycle
    with pytest.raises(JsonCodecError):
        to_jsonable(cycle)


def test_to_jsonable_wraps_non_string_mapping_keys():
    with pytest.raises(JsonCodecError):
        to_jsonable({object(): "x"}, coerce=False)


def test_json_codec_error_is_public():
    assert chatflow_agent.JsonCodecError is JsonCodecError
    assert "JsonCodecError" in chatflow_agent.__all__


# --- #218: non-finite numbers in persisted session metadata -------------------------

NON_FINITE = [float("nan"), float("inf"), float("-inf")]
NON_FINITE_IDS = ["nan", "inf", "-inf"]
SHAPES = ["top", "list", "dict", "deep"]
SQLITE_BACKENDS = ["sqlite_file", "sqlite_memory"]


def _shaped(value: float, shape: str) -> object:
    """Place ``value`` at the top level of a metadata value or nested inside it."""
    if shape == "top":
        return value
    if shape == "list":
        return [1, value]
    if shape == "dict":
        return {"inner": value}
    return {"rows": [{"score": value}]}


def _sqlite_store(backend: str, tmp_path: Path) -> SQLiteSessionStore:
    return SQLiteSessionStore(tmp_path / "meta.db" if backend == "sqlite_file" else ":memory:")


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("value", NON_FINITE, ids=NON_FINITE_IDS)
def test_check_finite_json_rejects_non_finite_numbers(value: float, shape: str):
    with pytest.raises(JsonCodecError) as exc_info:
        check_finite_json({"score": _shaped(value, shape)}, what="Session metadata")
    assert exc_info.value.what == "Session metadata"
    assert "finite numbers" in str(exc_info.value)


def test_check_finite_json_accepts_finite_and_structured_values():
    check_finite_json(
        {
            "a": 1.5,
            "b": [0, -2.0, 1e308],
            "c": {"d": None, "e": True},
            "at": WHEN,
            "p": _Probe(label="x"),
        }
    )


def test_dumps_json_still_encodes_non_finite_numbers_for_stored_rows():
    # Rows written by 0.4.x can contain NaN/Infinity; re-encoding them must not fail.
    assert dumps_json({"a": float("nan"), "b": [float("inf"), float("-inf")]}) == (
        '{"a": NaN, "b": [Infinity, -Infinity]}'
    )


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("value", NON_FINITE, ids=NON_FINITE_IDS)
@pytest.mark.parametrize("backend", SQLITE_BACKENDS)
def test_sqlite_get_or_create_rejects_non_finite_metadata(
    backend: str, value: float, shape: str, tmp_path: Path
):
    agent = Agent(name="A", instructions="x")
    with _sqlite_store(backend, tmp_path) as store:
        with pytest.raises(JsonCodecError):
            store.get_or_create("s", agent, metadata={"score": _shaped(value, shape)})
        assert store.get("s") is None
        assert store.list_sessions() == []


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("value", NON_FINITE, ids=NON_FINITE_IDS)
@pytest.mark.parametrize("backend", SQLITE_BACKENDS)
def test_sqlite_update_metadata_rejects_non_finite_without_changing_state(
    backend: str, value: float, shape: str, tmp_path: Path
):
    agent = Agent(name="A", instructions="x")
    with _sqlite_store(backend, tmp_path) as store:
        session = store.get_or_create("s", agent, metadata={"tier": "standard"})
        with pytest.raises(JsonCodecError):
            session.update_metadata({"tier": "vip", "score": _shaped(value, shape)})
        assert session.metadata == {"tier": "standard"}
        reloaded = store.get("s")
        assert reloaded is not None
        assert reloaded.metadata == {"tier": "standard"}


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("value", NON_FINITE, ids=NON_FINITE_IDS)
@pytest.mark.parametrize("backend", SQLITE_BACKENDS)
def test_sqlite_handoff_context_rejects_non_finite_without_changing_state(
    backend: str, value: float, shape: str, tmp_path: Path
):
    triage = Agent(name="Triage", instructions="x")
    billing = Agent(name="Billing", instructions="y")
    with _sqlite_store(backend, tmp_path) as store:
        store.set_agent_resolver({"Triage": triage, "Billing": billing}.get)
        session = store.get_or_create("s", triage, metadata={"tier": "standard"})
        with pytest.raises(JsonCodecError):
            session.set_active_agent(billing, {"score": _shaped(value, shape)})
        assert session.active_agent is triage
        assert session.metadata == {"tier": "standard"}
        reloaded = store.get("s")
        assert reloaded is not None
        assert reloaded.active_agent.name == "Triage"
        assert reloaded.metadata == {"tier": "standard"}


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("value", NON_FINITE, ids=NON_FINITE_IDS)
@pytest.mark.parametrize("backend", SQLITE_BACKENDS)
@pytest.mark.asyncio
async def test_sqlite_turn_metadata_with_non_finite_rolls_back(
    backend: str, value: float, shape: str, tmp_path: Path
):
    agent = Agent(name="A", instructions="x")
    ScriptedEngine([reply("first"), reply("second")]).attach(agent)
    with _sqlite_store(backend, tmp_path) as store:
        runner = Runner(starting_agent=agent, session_store=store)
        await runner.run_async("s", "hi", metadata={"tier": "standard"})
        with pytest.raises(JsonCodecError):
            await runner.run_async("s", "again", metadata={"score": _shaped(value, shape)})
        session = store.get("s")
        assert session is not None
        assert session.metadata == {"tier": "standard"}
        assert [m.content for m in session.history] == ["hi", "first"]


@pytest.mark.parametrize("value", NON_FINITE, ids=NON_FINITE_IDS)
@pytest.mark.parametrize("backend", SQLITE_BACKENDS)
@pytest.mark.asyncio
async def test_sqlite_turn_handoff_context_with_non_finite_rolls_back(
    backend: str, value: float, tmp_path: Path
):
    triage = Agent(name="Triage", instructions="x")
    billing = Agent(name="Billing", instructions="y")
    triage.add_handoff(billing)

    @triage.tool
    def transfer() -> Handoff:
        return Handoff(target_agent_name="Billing", context_updates={"stats": {"score": [value]}})

    ScriptedEngine([reply("first"), call_tool("transfer"), reply("unused")]).attach(triage, billing)
    with _sqlite_store(backend, tmp_path) as store:
        runner = Runner(starting_agent=triage, session_store=store)
        await runner.run_async("s", "hi", metadata={"tier": "standard"})
        with pytest.raises(JsonCodecError):
            await runner.run_async("s", "transfer me")
        session = store.get("s")
        assert session is not None
        assert session.active_agent.name == "Triage"
        assert session.metadata == {"tier": "standard"}
        assert [m.content for m in session.history] == ["hi", "first"]


def _store_raw_metadata(store: SQLiteSessionStore, session_id: str, metadata_json: str) -> None:
    """Write metadata text as an earlier release could have stored it."""
    with store._connection() as conn:
        conn.execute(
            "UPDATE chatflow_sessions SET metadata_json = ? WHERE session_id = ?",
            (metadata_json, session_id),
        )


@pytest.mark.parametrize("backend", SQLITE_BACKENDS)
@pytest.mark.asyncio
async def test_sqlite_legacy_non_finite_metadata_keeps_loading_and_round_trips(
    backend: str, tmp_path: Path
):
    agent = Agent(name="A", instructions="x")
    ScriptedEngine([reply("first"), reply("second"), fail(RuntimeError("boom"))]).attach(agent)
    with _sqlite_store(backend, tmp_path) as store:
        runner = Runner(starting_agent=agent, session_store=store)
        await runner.run_async("s", "hi")
        _store_raw_metadata(store, "s", '{"legacy": NaN, "nested": {"v": [Infinity, -Infinity]}}')

        loaded = store.get("s")
        assert loaded is not None
        assert math.isnan(loaded.metadata["legacy"])
        assert loaded.metadata["nested"] == {"v": [float("inf"), float("-inf")]}

        # A turn that does not rewrite the legacy keys commits and keeps them.
        await runner.run_async("s", "again", metadata={"other": 1})
        # A failing turn restores the legacy values through rollback.
        with pytest.raises(RuntimeError, match="boom"):
            await runner.run_async("s", "fails", metadata={"other": 2})

        after = store.get("s")
        assert after is not None
        assert math.isnan(after.metadata["legacy"])
        assert after.metadata["nested"] == {"v": [float("inf"), float("-inf")]}
        assert after.metadata["other"] == 1

        # Direct writes of other keys also keep the legacy values.
        after.update_metadata({"other": 3})
        # Rewriting a legacy key requires a finite value.
        with pytest.raises(JsonCodecError):
            after.update_metadata({"nested": {"v": [float("nan")]}})
        after.update_metadata({"legacy": 0.0})
        final = store.get("s")
        assert final is not None
        assert final.metadata["legacy"] == 0.0
        assert final.metadata["other"] == 3
        assert final.metadata["nested"] == {"v": [float("inf"), float("-inf")]}


@pytest.mark.asyncio
async def test_in_memory_store_does_not_validate_non_finite_metadata():
    # SessionStore keeps metadata as Python objects and never encodes it as JSON.
    agent = Agent(name="A", instructions="x")
    ScriptedEngine([reply("ok")]).attach(agent)
    store = SessionStore()
    runner = Runner(starting_agent=agent, session_store=store)
    await runner.run_async("s", "hi", metadata={"score": float("nan")})
    session = store.get("s")
    assert session is not None
    assert math.isnan(session.metadata["score"])
