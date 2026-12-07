"""Empty tool-call names are rejected before a turn can persist them."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines.anthropic import AnthropicEngine
from chatflow_agent.core.engines.gemini import GeminiEngine
from chatflow_agent.core.engines.openai_compatible import OpenAIEngine
from chatflow_agent.core.memory import SessionStore, SQLiteSessionStore
from chatflow_agent.core.runner import Runner
from chatflow_agent.exceptions import ProviderError
from chatflow_agent.types import Role

_BLANK_NAMES = ["", " ", " \t\n "]


def _agent(model: str) -> Agent:
    return Agent(name="Bot", instructions="Be helpful.", model=model)


@asynccontextmanager
async def _http(payloads: list[dict[str, Any]]) -> AsyncIterator[httpx.AsyncClient]:
    queue = list(payloads)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=queue.pop(0))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        yield client


@pytest.mark.asyncio
@pytest.mark.parametrize("name", _BLANK_NAMES)
async def test_gemini_rejects_blank_tool_name(name: str) -> None:
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [{"functionCall": {"name": name, "args": {}, "id": "keep-id"}}]
                }
            }
        ]
    }
    async with _http([payload]) as client:
        engine = GeminiEngine(api_key="test-key", http_client=client, max_retries=0)
        with pytest.raises(ProviderError, match="functionCall.name' is empty"):
            await engine.generate_turn_async(_agent("gemini-2.5-flash"), [])


@pytest.mark.asyncio
async def test_gemini_keeps_a_real_name_and_rewrites_a_blank_id() -> None:
    payload = {
        "candidates": [
            {"content": {"parts": [{"functionCall": {"name": "lookup", "args": {}, "id": "  "}}]}}
        ]
    }
    async with _http([payload]) as client:
        engine = GeminiEngine(api_key="test-key", http_client=client, max_retries=0)
        result = await engine.generate_turn_async(_agent("gemini-2.5-flash"), [])
    assert result.tool_calls[0].name == "lookup"
    assert result.tool_calls[0].id.startswith("cf_gemini_")


@pytest.mark.asyncio
@pytest.mark.parametrize("name", _BLANK_NAMES)
async def test_openai_rejects_blank_tool_name(name: str) -> None:
    payload = {
        "choices": [
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_provider",
                            "type": "function",
                            "function": {"name": name, "arguments": "{}"},
                        }
                    ],
                }
            }
        ]
    }
    async with _http([payload]) as client:
        engine = OpenAIEngine(api_key="sk-test", http_client=client, max_retries=0)
        with pytest.raises(ProviderError, match="function name is empty"):
            await engine.generate_turn_async(_agent("gpt-4o-mini"), [])


@pytest.mark.asyncio
async def test_openai_keeps_a_real_name_and_synthesizes_a_missing_id() -> None:
    payload = {
        "choices": [
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {"type": "function", "function": {"name": "lookup", "arguments": "{}"}}
                    ],
                }
            }
        ]
    }
    async with _http([payload]) as client:
        engine = OpenAIEngine(api_key="sk-test", http_client=client, max_retries=0)
        result = await engine.generate_turn_async(_agent("gpt-4o-mini"), [])
    call = result.tool_calls[0]
    assert call.name == "lookup"
    assert call.id.startswith("call_")
    assert len(call.id) == 29


@pytest.mark.asyncio
@pytest.mark.parametrize("name", _BLANK_NAMES)
async def test_anthropic_rejects_blank_tool_name(name: str) -> None:
    payload = {
        "content": [{"type": "tool_use", "id": "toolu_ok", "name": name, "input": {}}],
        "stop_reason": "tool_use",
    }
    async with _http([payload]) as client:
        engine = AnthropicEngine(
            api_key="sk-ant-test", http_client=client, max_retries=0
        )
        with pytest.raises(ProviderError, match="tool_use.name' is empty"):
            await engine.generate_turn_async(_agent("claude-3-5-sonnet-latest"), [])


@pytest.mark.asyncio
async def test_anthropic_keeps_a_real_name_and_the_provider_id() -> None:
    payload = {
        "content": [{"type": "tool_use", "id": "", "name": "lookup", "input": {}}],
        "stop_reason": "tool_use",
    }
    async with _http([payload]) as client:
        engine = AnthropicEngine(api_key="sk-ant-test", http_client=client, max_retries=0)
        result = await engine.generate_turn_async(_agent("claude-3-5-sonnet-latest"), [])
    assert result.tool_calls[0].name == "lookup"
    assert result.tool_calls[0].id == ""


def _blank_then_text() -> list[dict[str, Any]]:
    return [
        {
            "candidates": [
                {
                    "content": {
                        "parts": [{"functionCall": {"name": "  ", "args": {}, "id": "abc"}}]
                    }
                }
            ]
        },
        {"candidates": [{"content": {"parts": [{"text": "recovered"}]}}]},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
async def test_runner_rolls_back_blank_tool_name_at_one_iteration(
    backend: str, tmp_path: Path
) -> None:
    seen: list[dict[str, Any]] = []
    payloads = _blank_then_text()

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=payloads.pop(0))

    store: SessionStore | SQLiteSessionStore
    db_path: Path | None = None
    if backend == "memory":
        store = SessionStore()
    else:
        db_path = tmp_path / "turns.db"
        store = SQLiteSessionStore(db_path)
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            runner = Runner(
                starting_agent=_agent("gemini-2.5-flash"),
                session_store=store,
                engine=GeminiEngine(api_key="test-key", http_client=client, max_retries=0),
                max_tool_iterations=1,
            )
            with pytest.raises(ProviderError, match="functionCall.name' is empty"):
                await runner.run_async("s1", "hi")

            failed = store.get("s1")
            assert failed is not None
            assert failed.history == []
            if db_path is not None:
                conn = sqlite3.connect(db_path)
                count = conn.execute("SELECT COUNT(*) FROM chatflow_messages").fetchone()
                conn.close()
                assert count is not None
                assert count[0] == 0

            response = await runner.run_async("s1", "again")
            assert response.content == "recovered"
            restored = store.get("s1")
            assert restored is not None
            assert [message.role for message in restored.history] == [Role.USER, Role.MODEL]
            assert all(message.tool_calls is None for message in restored.history)
            second_parts = [
                part for content in seen[1]["contents"] for part in content.get("parts", [])
            ]
            assert second_parts == [{"text": "again"}]
            assert "functionCall" not in json.dumps(seen[1])
    finally:
        if isinstance(store, SQLiteSessionStore):
            store.close()
