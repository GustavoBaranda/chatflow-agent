"""Offline unit and integration tests for optional provider usage metadata (#264)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from types import MappingProxyType
from typing import Any

import httpx
import pytest

import chatflow_agent
from chatflow_agent import (
    Agent,
    AgentResponse,
    AnthropicEngine,
    BaseEngine,
    EngineTurnResult,
    GeminiEngine,
    Message,
    OpenAIEngine,
    Role,
    Runner,
    SessionStore,
    TurnUsage,
)
from chatflow_agent.core import engines as core_engines
from chatflow_agent.testing import ScriptedEngine, reply


def _mock_client(payload: dict[str, Any]) -> httpx.AsyncClient:
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    return httpx.AsyncClient(transport=httpx.MockTransport(_handler))


def _agent(name: str = "Bot") -> Agent:
    return Agent(name=name, instructions="Be helpful.")


USER_HISTORY = [Message(role=Role.USER, content="Hello")]


# --- Public exports & contract compatibility ---


def test_public_exports_and_identity() -> None:
    assert "TurnUsage" in chatflow_agent.__all__
    assert "EngineTurnResult" in chatflow_agent.__all__
    assert "TurnUsage" in core_engines.__all__
    assert "EngineTurnResult" in core_engines.__all__
    assert chatflow_agent.TurnUsage is core_engines.TurnUsage
    assert chatflow_agent.EngineTurnResult is core_engines.EngineTurnResult


def test_engine_turn_result_backward_compatibility() -> None:
    r0 = EngineTurnResult()
    assert r0.text is None
    assert r0.tool_calls == []
    assert r0.raw_response is None
    assert r0.usage is None

    r3 = EngineTurnResult("hello", [], {"ok": True})
    assert r3.text == "hello"
    assert r3.tool_calls == []
    assert r3.raw_response == {"ok": True}
    assert r3.usage is None

    usage = TurnUsage(input_tokens=5, output_tokens=7, total_tokens=12)
    r_with_usage = EngineTurnResult(text="hi", usage=usage)
    assert r_with_usage.usage == usage

    # usage is keyword-only so positional expansion cannot break callers
    with pytest.raises(TypeError):
        EngineTurnResult("hi", [], None, usage)  # type: ignore[misc]


def test_turn_usage_immutability_and_deep_defensive_copy() -> None:
    original: dict[str, Any] = {
        "prompt_tokens": 10,
        "completion_tokens_details": {"reasoning_tokens": 4, "nested": {"k": "v"}},
        "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 10}],
    }
    usage = TurnUsage(input_tokens=10, reasoning_tokens=4, raw=original)

    # Mutating original dict and nested structures does not affect usage.raw
    original["prompt_tokens"] = 999
    original["completion_tokens_details"]["reasoning_tokens"] = 999
    original["completion_tokens_details"]["nested"]["k"] = "mutated"
    original["promptTokensDetails"][0]["tokenCount"] = 999
    original["promptTokensDetails"].append({"modality": "IMAGE", "tokenCount": 5})

    assert usage.raw is not None
    assert isinstance(usage.raw, MappingProxyType)
    assert usage.raw["prompt_tokens"] == 10
    assert usage.raw["completion_tokens_details"]["reasoning_tokens"] == 4
    assert usage.raw["completion_tokens_details"]["nested"]["k"] == "v"
    assert isinstance(usage.raw["promptTokensDetails"], tuple)
    assert len(usage.raw["promptTokensDetails"]) == 1
    assert usage.raw["promptTokensDetails"][0]["tokenCount"] == 10

    # Dataclass itself and nested mappings/sequences are immutable
    with pytest.raises(FrozenInstanceError):
        usage.input_tokens = 20  # type: ignore[misc]
    with pytest.raises(TypeError):
        usage.raw["prompt_tokens"] = 20  # type: ignore[index]
    with pytest.raises(TypeError):
        usage.raw["completion_tokens_details"]["reasoning_tokens"] = 20
    with pytest.raises(TypeError):
        usage.raw["completion_tokens_details"]["nested"]["k"] = "x"
    with pytest.raises(TypeError):
        usage.raw["promptTokensDetails"][0]["tokenCount"] = 20
    with pytest.raises(AttributeError):
        usage.raw["promptTokensDetails"].append({})


def test_turn_usage_rejects_non_mapping_raw() -> None:
    with pytest.raises(TypeError, match="Mapping or None"):
        TurnUsage(raw=["not", "a", "mapping"])  # type: ignore[arg-type]


# --- GeminiEngine usage extraction ---


async def test_gemini_full_usage_including_reasoning_and_nested_raw() -> None:
    payload: dict[str, Any] = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "Hi"}]}}],
        "usageMetadata": {
            "promptTokenCount": 120,
            "candidatesTokenCount": 45,
            "totalTokenCount": 195,
            "thoughtsTokenCount": 30,
            "cachedContentTokenCount": 50,
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 120}],
        },
    }
    client = _mock_client(payload)
    engine = GeminiEngine(api_key="test-key", http_client=client)
    try:
        result = await engine.generate_turn_async(_agent(), USER_HISTORY)
        assert result.text == "Hi"
        assert result.usage is not None
        assert result.usage.input_tokens == 120
        assert result.usage.output_tokens == 45
        assert result.usage.total_tokens == 195
        assert result.usage.reasoning_tokens == 30
        assert result.usage.raw is not None
        assert result.usage.raw["cachedContentTokenCount"] == 50
        assert result.usage.raw["promptTokensDetails"][0]["modality"] == "TEXT"

        # Mutating raw_response afterwards does not mutate usage.raw
        result.raw_response["usageMetadata"]["promptTokenCount"] = 0
        result.raw_response["usageMetadata"]["promptTokensDetails"][0]["tokenCount"] = 0
        assert result.usage.raw["promptTokenCount"] == 120
        assert result.usage.raw["promptTokensDetails"][0]["tokenCount"] == 120
    finally:
        await client.aclose()


async def test_gemini_without_usage_leaves_usage_none() -> None:
    payload = {"candidates": [{"content": {"role": "model", "parts": [{"text": "No usage"}]}}]}
    client = _mock_client(payload)
    engine = GeminiEngine(api_key="test-key", http_client=client)
    try:
        result = await engine.generate_turn_async(_agent(), USER_HISTORY)
        assert result.text == "No usage"
        assert result.usage is None
    finally:
        await client.aclose()


@pytest.mark.parametrize("bad_usage", [None, {}, [], "bad", 42])
async def test_gemini_empty_or_non_dict_usage_is_none(bad_usage: Any) -> None:
    payload: dict[str, Any] = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}}],
        "usageMetadata": bad_usage,
    }
    client = _mock_client(payload)
    engine = GeminiEngine(api_key="test-key", http_client=client)
    try:
        result = await engine.generate_turn_async(_agent(), USER_HISTORY)
        assert result.text == "ok"
        assert result.usage is None
    finally:
        await client.aclose()


async def test_gemini_partial_and_mixed_valid_invalid_usage_fields() -> None:
    payload = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "Partial"}]}}],
        "usageMetadata": {
            "promptTokenCount": 80,
            "candidatesTokenCount": -5,
            "totalTokenCount": True,
            "thoughtsTokenCount": "15",
        },
    }
    client = _mock_client(payload)
    engine = GeminiEngine(api_key="test-key", http_client=client)
    try:
        result = await engine.generate_turn_async(_agent(), USER_HISTORY)
        assert result.usage is not None
        assert result.usage.input_tokens == 80
        assert result.usage.output_tokens is None
        assert result.usage.total_tokens is None
        assert result.usage.reasoning_tokens is None
        assert result.usage.raw is not None
    finally:
        await client.aclose()


# --- OpenAIEngine (and compatible providers) usage extraction ---


async def test_openai_full_usage_with_reasoning_and_details() -> None:
    payload: dict[str, Any] = {
        "choices": [{"message": {"role": "assistant", "content": "Done"}}],
        "usage": {
            "prompt_tokens": 200,
            "completion_tokens": 60,
            "total_tokens": 260,
            "prompt_tokens_details": {"cached_tokens": 100},
            "completion_tokens_details": {"reasoning_tokens": 25},
        },
    }
    client = _mock_client(payload)
    engine = OpenAIEngine(api_key="sk-test", http_client=client)
    try:
        result = await engine.generate_turn_async(_agent(), USER_HISTORY)
        assert result.text == "Done"
        assert result.usage is not None
        assert result.usage.input_tokens == 200
        assert result.usage.output_tokens == 60
        assert result.usage.total_tokens == 260
        assert result.usage.reasoning_tokens == 25
        assert result.usage.raw is not None
        assert result.usage.raw["prompt_tokens_details"]["cached_tokens"] == 100

        # Defensive copy against post-call mutation of raw_response
        result.raw_response["usage"]["completion_tokens_details"]["reasoning_tokens"] = 999
        assert result.usage.raw["completion_tokens_details"]["reasoning_tokens"] == 25
        with pytest.raises(TypeError):
            result.usage.raw["completion_tokens_details"]["reasoning_tokens"] = 1
    finally:
        await client.aclose()


async def test_openai_without_usage_and_empty_choices_with_usage() -> None:
    no_usage_client = _mock_client({"choices": [{"message": {"role": "assistant", "content": "Hi"}}]})
    empty_choices_client = _mock_client(
        {
            "choices": [],
            "usage": {"prompt_tokens": 12, "completion_tokens": 0, "total_tokens": 12},
        }
    )
    try:
        r1 = await OpenAIEngine(api_key="sk-test", http_client=no_usage_client).generate_turn_async(
            _agent(), USER_HISTORY
        )
        assert r1.text == "Hi"
        assert r1.usage is None

        r2 = await OpenAIEngine(api_key="sk-test", http_client=empty_choices_client).generate_turn_async(
            _agent(), USER_HISTORY
        )
        assert r2.text == ""
        assert r2.usage is not None
        assert r2.usage.input_tokens == 12
        assert r2.usage.output_tokens == 0
        assert r2.usage.total_tokens == 12
        assert r2.usage.reasoning_tokens is None
    finally:
        await no_usage_client.aclose()
        await empty_choices_client.aclose()


async def test_openai_compatible_partial_usage_and_invalid_fields_never_synthesizes_total() -> None:
    payload = {
        "choices": [{"message": {"role": "assistant", "content": "Local"}}],
        "usage": {
            "prompt_tokens": 50,
            "completion_tokens": 10,
            "total_tokens": None,
            "completion_tokens_details": "not-a-dict",
            "prompt_cache_hit_tokens": 30,
        },
    }
    client = _mock_client(payload)
    engine = OpenAIEngine(api_key="ds-test", provider="deepseek", http_client=client)
    try:
        result = await engine.generate_turn_async(_agent(), USER_HISTORY)
        assert result.usage is not None
        assert result.usage.input_tokens == 50
        assert result.usage.output_tokens == 10
        assert result.usage.total_tokens is None  # not synthesized
        assert result.usage.reasoning_tokens is None
        assert result.usage.raw is not None
        assert result.usage.raw["prompt_cache_hit_tokens"] == 30
    finally:
        await client.aclose()


@pytest.mark.parametrize("bad_usage", [None, {}, [], "oops", 0])
async def test_openai_empty_or_non_dict_usage_is_none(bad_usage: Any) -> None:
    payload: dict[str, Any] = {
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        "usage": bad_usage,
    }
    client = _mock_client(payload)
    try:
        result = await OpenAIEngine(api_key="sk-test", http_client=client).generate_turn_async(
            _agent(), USER_HISTORY
        )
        assert result.text == "ok"
        assert result.usage is None
    finally:
        await client.aclose()


async def test_openai_rejects_bool_float_negative_and_string_token_counts() -> None:
    payload = {
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        "usage": {
            "prompt_tokens": False,
            "completion_tokens": 12.5,
            "total_tokens": -1,
            "completion_tokens_details": {"reasoning_tokens": True},
        },
    }
    client = _mock_client(payload)
    try:
        result = await OpenAIEngine(api_key="sk-test", http_client=client).generate_turn_async(
            _agent(), USER_HISTORY
        )
        assert result.usage is not None
        assert result.usage.input_tokens is None
        assert result.usage.output_tokens is None
        assert result.usage.total_tokens is None
        assert result.usage.reasoning_tokens is None
    finally:
        await client.aclose()


# --- AnthropicEngine usage extraction ---


async def test_anthropic_usage_never_calculates_total_tokens_and_preserves_cache_fields() -> None:
    payload: dict[str, Any] = {
        "content": [{"type": "text", "text": "Bonjour"}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 150,
            "output_tokens": 40,
            "cache_creation_input_tokens": 100,
            "cache_read_input_tokens": 50,
            "server_tool_use": {"web_search_requests": 1},
        },
    }
    client = _mock_client(payload)
    engine = AnthropicEngine(api_key="ant-test", http_client=client)
    try:
        result = await engine.generate_turn_async(_agent(), USER_HISTORY)
        assert result.text == "Bonjour"
        assert result.usage is not None
        assert result.usage.input_tokens == 150
        assert result.usage.output_tokens == 40
        assert result.usage.total_tokens is None  # Anthropic does not report total_tokens
        assert result.usage.reasoning_tokens is None
        assert result.usage.raw is not None
        assert result.usage.raw["cache_creation_input_tokens"] == 100
        assert result.usage.raw["cache_read_input_tokens"] == 50
        assert result.usage.raw["server_tool_use"]["web_search_requests"] == 1

        # Nested raw dict is frozen and isolated from raw_response
        result.raw_response["usage"]["server_tool_use"]["web_search_requests"] = 99
        assert result.usage.raw["server_tool_use"]["web_search_requests"] == 1
        with pytest.raises(TypeError):
            result.usage.raw["server_tool_use"]["web_search_requests"] = 2
    finally:
        await client.aclose()


async def test_anthropic_without_usage_and_partial_invalid_usage() -> None:
    c_none = _mock_client({"content": [{"type": "text", "text": "No usage"}]})
    c_mixed = _mock_client(
        {
            "content": [{"type": "text", "text": "Mixed"}],
            "usage": {"input_tokens": 33, "output_tokens": "bad"},
        }
    )
    try:
        r1 = await AnthropicEngine(api_key="ant-test", http_client=c_none).generate_turn_async(
            _agent(), USER_HISTORY
        )
        assert r1.text == "No usage"
        assert r1.usage is None

        r2 = await AnthropicEngine(api_key="ant-test", http_client=c_mixed).generate_turn_async(
            _agent(), USER_HISTORY
        )
        assert r2.usage is not None
        assert r2.usage.input_tokens == 33
        assert r2.usage.output_tokens is None
        assert r2.usage.total_tokens is None
        assert r2.usage.reasoning_tokens is None
    finally:
        await c_none.aclose()
        await c_mixed.aclose()


@pytest.mark.parametrize("bad_usage", [None, {}, [], "bad", 42])
async def test_anthropic_empty_or_non_dict_usage_is_none(bad_usage: Any) -> None:
    payload: dict[str, Any] = {
        "content": [{"type": "text", "text": "ok"}],
        "usage": bad_usage,
    }
    client = _mock_client(payload)
    try:
        result = await AnthropicEngine(api_key="ant-test", http_client=client).generate_turn_async(
            _agent(), USER_HISTORY
        )
        assert result.text == "ok"
        assert result.usage is None
    finally:
        await client.aclose()


async def test_anthropic_rejects_bool_float_negative_and_string_token_counts() -> None:
    payload = {
        "content": [{"type": "text", "text": "ok"}],
        "usage": {
            "input_tokens": True,
            "output_tokens": -10,
            "extra_metric": 12.5,
        },
    }
    client = _mock_client(payload)
    try:
        result = await AnthropicEngine(api_key="ant-test", http_client=client).generate_turn_async(
            _agent(), USER_HISTORY
        )
        assert result.text == "ok"
        assert result.usage is not None
        assert result.usage.input_tokens is None
        assert result.usage.output_tokens is None
        assert result.usage.total_tokens is None
        assert result.usage.reasoning_tokens is None
        assert result.usage.raw is not None
        assert result.usage.raw["extra_metric"] == 12.5
    finally:
        await client.aclose()


# --- Runner integration (sync & async) and custom / ScriptedEngine compatibility ---


async def test_runner_async_and_scripted_engine_preserve_existing_behavior() -> None:
    store = SessionStore()
    engine = ScriptedEngine([reply("Scripted reply")])
    agent = _agent()
    engine.attach(agent)

    response = await Runner(agent, session_store=store).run_async("s-async", "Hello")
    assert isinstance(response, AgentResponse)
    assert response.content == "Scripted reply"
    assert not hasattr(response, "usage")

    ctx = store.get_or_create("s-async", agent)
    assert len(ctx.history) == 2
    assert ctx.history[1].content == "Scripted reply"


def test_runner_sync_works_with_engine_returning_usage() -> None:
    class _UsageEngine(BaseEngine):
        def __init__(self) -> None:
            self.last_result: EngineTurnResult | None = None

        async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
            self.last_result = EngineTurnResult(
                text="Sync OK",
                usage=TurnUsage(input_tokens=11, output_tokens=22, total_tokens=33),
            )
            return self.last_result

    engine = _UsageEngine()
    agent = _agent()
    store = SessionStore()
    response = Runner(agent, session_store=store, engine=engine).run("s-sync", "Ping")

    assert response.content == "Sync OK"
    assert engine.last_result is not None
    assert engine.last_result.usage is not None
    assert engine.last_result.usage.total_tokens == 33
