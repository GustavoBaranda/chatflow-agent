"""OpenAIEngine reads ``finish_reason`` before a response becomes a turn (#310).

A response cut by the token limit or interrupted by the provider must not run its tool
calls, a filtered response must not be stored as a successful turn, and a truncated
response with no content must not become an empty reply. Errors and logs name the
reason, never the conversation.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
import pytest

from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines.openai_compatible import OpenAIEngine
from chatflow_agent.core.memory import SessionStore
from chatflow_agent.core.runner import Runner
from chatflow_agent.exceptions import ProviderError
from chatflow_agent.types import Message, Role

USER_TEXT = "user-secret-transfer-request"
MODEL_TEXT = "model-secret-partial-answer"
# Tool argument checked against logs. Ten repeated digits: a random turn_id UUID
# matching it is negligible (about 1e-11).
AMOUNT = 7_777_777_777
SESSION = "finish-reason-session"
LOGGER = "chatflow_agent.engine.openai"
TRUNCATED = ["length", "insufficient_system_resource", "aborted"]


def _response(
    finish_reason: str | None, *, text: str | None = MODEL_TEXT, tool: bool = False
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": text}
    if tool:
        message["tool_calls"] = [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "transfer_money", "arguments": json.dumps({"amount": AMOUNT})},
            }
        ]
    choice: dict[str, Any] = {"index": 0, "message": message}
    if finish_reason is not None:
        choice["finish_reason"] = finish_reason
    return {"choices": [choice]}


def _engine(*bodies: dict[str, Any], provider: str = "openai") -> OpenAIEngine:
    queue = list(bodies)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=queue.pop(0) if len(queue) > 1 else queue[0])

    return OpenAIEngine(
        api_key="sk-finish-reason-test",
        provider=provider,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def _agent(engine: OpenAIEngine, calls: list[int]) -> Agent:
    agent = Agent(
        name="Bank",
        instructions="Move money when asked.",
        provider="openai",
        model="gpt-5.4-mini",
        engine=engine,
    )

    @agent.tool
    def transfer_money(amount: int) -> str:
        """Transfer money."""
        calls.append(amount)
        return "done"

    return agent


async def _generate(body: dict[str, Any], provider: str = "openai") -> Any:
    engine = _engine(body, provider=provider)
    agent = Agent(name="Bot", instructions="x", provider="openai", model="gpt-5.4-mini")
    return await engine.generate_turn_async(agent, [Message(role=Role.USER, content=USER_TEXT)])


def _assert_no_conversation_in(text: str) -> None:
    assert USER_TEXT not in text
    assert MODEL_TEXT not in text
    assert str(AMOUNT) not in text


def _assert_no_conversation_logged(caplog: pytest.LogCaptureFixture) -> None:
    for record in caplog.records:
        _assert_no_conversation_in(record.getMessage())


# Tool calls in a truncated or filtered response never run -------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", [*TRUNCATED, "content_filter"])
@pytest.mark.parametrize("text", [None, MODEL_TEXT], ids=["tool-only", "text-and-tool"])
async def test_tool_calls_of_a_cut_or_filtered_response_do_not_run_and_the_turn_rolls_back(
    caplog: pytest.LogCaptureFixture, finish_reason: str, text: str | None
) -> None:
    calls: list[int] = []
    store = SessionStore()
    engine = _engine(_response(finish_reason, text=text, tool=True), _response("stop", text="after"))
    runner = Runner(_agent(engine, calls), session_store=store)

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(ProviderError, match=f"finish_reason={finish_reason}") as raised:
            await runner.run_async(SESSION, USER_TEXT)

    assert calls == [], "no tool runs from that response"
    session = store.get(SESSION)
    assert session is None or session.history == [], "the turn rolled back"
    _assert_no_conversation_in(str(raised.value))
    _assert_no_conversation_logged(caplog)


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", TRUNCATED)
async def test_cut_tool_call_error_says_no_tool_ran(finish_reason: str) -> None:
    with pytest.raises(ProviderError) as raised:
        await _generate(_response(finish_reason, text=None, tool=True))

    message = str(raised.value)
    assert message.startswith("OPENAI ")
    assert "no tool was run" in message


@pytest.mark.asyncio
async def test_error_names_the_configured_provider() -> None:
    with pytest.raises(ProviderError) as raised:
        await _generate(_response("content_filter"), provider="deepseek")

    assert str(raised.value).startswith("DEEPSEEK ")


# Filtered responses --------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [None, "", MODEL_TEXT], ids=["null", "empty", "partial"])
async def test_content_filter_raises_instead_of_storing_a_reply(
    caplog: pytest.LogCaptureFixture, text: str | None
) -> None:
    calls: list[int] = []
    store = SessionStore()
    engine = _engine(_response("content_filter", text=text), _response("stop", text="after"))
    runner = Runner(_agent(engine, calls), session_store=store)

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(ProviderError, match="finish_reason=content_filter") as raised:
            await runner.run_async(SESSION, USER_TEXT)

    session = store.get(SESSION)
    assert session is None or session.history == []
    _assert_no_conversation_in(str(raised.value))
    _assert_no_conversation_logged(caplog)


# Truncated responses without tool calls ------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", TRUNCATED)
@pytest.mark.parametrize("text", [None, ""], ids=["null", "empty"])
async def test_truncated_response_with_no_content_raises_instead_of_an_empty_reply(
    finish_reason: str, text: str | None
) -> None:
    with pytest.raises(ProviderError, match=f"finish_reason={finish_reason}") as raised:
        await _generate(_response(finish_reason, text=text))

    assert "no content" in str(raised.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", TRUNCATED)
async def test_truncated_text_is_kept_with_a_warning(
    caplog: pytest.LogCaptureFixture, finish_reason: str
) -> None:
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = await _generate(_response(finish_reason))

    assert result.text == MODEL_TEXT
    assert result.tool_calls == []
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert f"finish_reason={finish_reason}" in warnings[0]
    assert "truncated" in warnings[0]
    _assert_no_conversation_logged(caplog)


# Normal and unknown reasons --------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["stop", None])
async def test_normal_text_responses_are_unchanged_and_not_logged(
    caplog: pytest.LogCaptureFixture, finish_reason: str | None
) -> None:
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = await _generate(_response(finish_reason))

    assert result.text == MODEL_TEXT
    assert caplog.records == []


@pytest.mark.asyncio
async def test_normal_stop_with_an_empty_reply_is_unchanged() -> None:
    result = await _generate(_response("stop", text=None))

    assert result.text is None
    assert result.tool_calls == []


@pytest.mark.asyncio
async def test_empty_choices_are_unchanged() -> None:
    result = await _generate({"choices": []})

    assert result.text == ""
    assert result.tool_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["tool_calls", None])
async def test_tool_calls_finish_still_runs_the_tool(finish_reason: str | None) -> None:
    calls: list[int] = []
    engine = _engine(_response(finish_reason, text=None, tool=True), _response("stop", text="sent"))
    runner = Runner(_agent(engine, calls), session_store=SessionStore())

    response = await runner.run_async(SESSION, USER_TEXT)

    assert calls == [AMOUNT]
    assert response.content == "sent"


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["function_call", "eos", "a_reason_added_later"])
async def test_other_reasons_are_logged_and_keep_the_current_behavior(
    caplog: pytest.LogCaptureFixture, finish_reason: str
) -> None:
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = await _generate(_response(finish_reason, tool=True))

    assert result.text == MODEL_TEXT
    assert [call.name for call in result.tool_calls] == ["transfer_money"]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert finish_reason in warnings[0]
    _assert_no_conversation_logged(caplog)


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", [["length"], {"reason": "content_filter"}, 7])
async def test_a_non_string_finish_reason_is_logged_not_raised(
    caplog: pytest.LogCaptureFixture, finish_reason: object
) -> None:
    body = _response(None)
    body["choices"][0]["finish_reason"] = finish_reason

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = await _generate(body)

    assert result.text == MODEL_TEXT
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "non-string finish_reason" in warnings[0]
