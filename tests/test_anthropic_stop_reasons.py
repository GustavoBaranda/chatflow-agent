"""AnthropicEngine reads ``stop_reason`` before a response becomes a turn (#310).

A response cut by the token limit or the context window must not run its tool calls,
a refused response must not be stored as a successful turn, and a truncated response
with no content must not become an empty reply. Errors and logs name the reason, never
the conversation.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx
import pytest

from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines.anthropic import AnthropicEngine
from chatflow_agent.core.memory import SessionStore
from chatflow_agent.core.runner import Runner
from chatflow_agent.exceptions import ProviderError
from chatflow_agent.types import Message, Role

USER_TEXT = "user-secret-transfer-request"
MODEL_TEXT = "model-secret-partial-answer"
# Tool argument checked against logs. Ten repeated digits: a random turn_id UUID
# matching it is negligible (about 1e-11), unlike the "500" that flaked in CI.
AMOUNT = 7_777_777_777
SESSION = "stop-reason-session"
LOGGER = "chatflow_agent.engine.anthropic"


def _response(stop_reason: str | None, *blocks: dict[str, Any], **extra: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"content": list(blocks), **extra}
    if stop_reason is not None:
        body["stop_reason"] = stop_reason
    return body


def _text(text: str = MODEL_TEXT) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _tool_use(amount: int = AMOUNT) -> dict[str, Any]:
    return {"type": "tool_use", "id": "toolu_1", "name": "transfer_money", "input": {"amount": amount}}


def _engine(*bodies: dict[str, Any]) -> AnthropicEngine:
    queue = list(bodies)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=queue.pop(0) if len(queue) > 1 else queue[0])

    return AnthropicEngine(
        api_key="sk-ant-stop-reason-test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        max_tokens=64,
    )


def _agent(engine: AnthropicEngine, calls: list[int]) -> Agent:
    agent = Agent(
        name="Bank",
        instructions="Move money when asked.",
        provider="anthropic",
        model="claude-sonnet-4-6",
        engine=engine,
    )

    @agent.tool
    def transfer_money(amount: int) -> str:
        """Transfer money."""
        calls.append(amount)
        return "done"

    return agent


async def _generate(body: dict[str, Any]) -> Any:
    engine = _engine(body)
    agent = Agent(name="Bot", instructions="x", provider="anthropic", model="claude-sonnet-4-6")
    return await engine.generate_turn_async(agent, [Message(role=Role.USER, content=USER_TEXT)])


def _assert_no_conversation_in(text: str) -> None:
    assert USER_TEXT not in text
    assert MODEL_TEXT not in text
    assert str(AMOUNT) not in text


def _assert_no_conversation_logged(caplog: pytest.LogCaptureFixture) -> None:
    for record in caplog.records:
        _assert_no_conversation_in(record.getMessage())


# Tool calls in a truncated or refused response never run -----------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reason", ["max_tokens", "model_context_window_exceeded", "refusal"])
@pytest.mark.parametrize("with_text", [False, True], ids=["tool-only", "text-and-tool"])
async def test_tool_calls_of_a_cut_or_refused_response_do_not_run_and_the_turn_rolls_back(
    caplog: pytest.LogCaptureFixture, stop_reason: str, with_text: bool
) -> None:
    blocks = [_text(), _tool_use()] if with_text else [_tool_use()]
    calls: list[int] = []
    store = SessionStore()
    engine = _engine(_response(stop_reason, *blocks), _response("end_turn", _text("after")))
    runner = Runner(_agent(engine, calls), session_store=store)

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(ProviderError, match=f"stop_reason={stop_reason}") as raised:
            await runner.run_async(SESSION, USER_TEXT)

    assert calls == [], "no tool runs from that response"
    session = store.get(SESSION)
    assert session is None or session.history == [], "the turn rolled back"
    _assert_no_conversation_in(str(raised.value))
    _assert_no_conversation_logged(caplog)


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reason", ["max_tokens", "model_context_window_exceeded"])
async def test_cut_tool_call_error_says_no_tool_ran(stop_reason: str) -> None:
    with pytest.raises(ProviderError) as raised:
        await _generate(_response(stop_reason, _tool_use()))

    message = str(raised.value)
    assert message.startswith("Anthropic ")
    assert "no tool was run" in message


# Refused and discarded responses -------------------------------------------------------


@pytest.mark.asyncio
async def test_refusal_with_partial_text_raises_instead_of_storing_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls: list[int] = []
    store = SessionStore()
    engine = _engine(_response("refusal", _text()), _response("end_turn", _text("after")))
    runner = Runner(_agent(engine, calls), session_store=store)

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(ProviderError, match="stop_reason=refusal") as raised:
            await runner.run_async(SESSION, USER_TEXT)

    session = store.get(SESSION)
    assert session is None or session.history == []
    _assert_no_conversation_in(str(raised.value))
    _assert_no_conversation_logged(caplog)


@pytest.mark.asyncio
async def test_refusal_names_a_safe_category_but_not_the_explanation() -> None:
    body = _response(
        "refusal",
        stop_details={"type": "refusal", "category": "cyber", "explanation": f"because {USER_TEXT}"},
    )

    with pytest.raises(ProviderError) as raised:
        await _generate(body)

    message = str(raised.value)
    assert "stop_reason=refusal" in message
    assert "category=cyber" in message
    assert "because" not in message
    _assert_no_conversation_in(message)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stop_details",
    [None, {"category": None}, {"category": f"not a category {USER_TEXT}"}, {"category": 7}, "cyber"],
)
async def test_refusal_without_a_safe_category_omits_it(stop_details: object) -> None:
    body = _response("refusal")
    if stop_details is not None:
        body["stop_details"] = stop_details

    with pytest.raises(ProviderError) as raised:
        await _generate(body)

    message = str(raised.value)
    assert "stop_reason=refusal" in message
    assert "category" not in message
    _assert_no_conversation_in(message)


@pytest.mark.asyncio
@pytest.mark.parametrize("blocks", [[], [_text()], [_text(), _tool_use()]], ids=["empty", "text", "tool"])
async def test_schema_enforcement_failed_is_discarded(blocks: list[dict[str, Any]]) -> None:
    with pytest.raises(ProviderError, match="stop_reason=schema_enforcement_failed") as raised:
        await _generate(_response("schema_enforcement_failed", *blocks))

    _assert_no_conversation_in(str(raised.value))


# Truncated responses without tool calls ------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reason", ["max_tokens", "model_context_window_exceeded"])
@pytest.mark.parametrize("blocks", [[], [_text("")]], ids=["no-blocks", "empty-text"])
async def test_truncated_response_with_no_content_raises_instead_of_an_empty_reply(
    stop_reason: str, blocks: list[dict[str, Any]]
) -> None:
    with pytest.raises(ProviderError, match=f"stop_reason={stop_reason}") as raised:
        await _generate(_response(stop_reason, *blocks))

    assert "no content" in str(raised.value)


@pytest.mark.asyncio
async def test_text_cut_by_the_context_window_is_kept_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = await _generate(_response("model_context_window_exceeded", _text()))

    assert result.text == MODEL_TEXT
    assert result.tool_calls == []
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("model_context_window_exceeded" in m and "truncated" in m for m in warnings)
    _assert_no_conversation_logged(caplog)


@pytest.mark.asyncio
async def test_text_cut_by_max_tokens_is_kept_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = await _generate(_response("max_tokens", _text()))

    assert result.text == MODEL_TEXT
    assert any("max_tokens=64" in r.getMessage() for r in caplog.records)
    _assert_no_conversation_logged(caplog)


# Normal and unknown reasons --------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reason", ["end_turn", "stop_sequence", None])
async def test_normal_text_responses_are_unchanged_and_not_logged(
    caplog: pytest.LogCaptureFixture, stop_reason: str | None
) -> None:
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = await _generate(_response(stop_reason, _text()))

    assert result.text == MODEL_TEXT
    assert caplog.records == []


@pytest.mark.asyncio
async def test_normal_end_turn_with_an_empty_reply_is_unchanged() -> None:
    result = await _generate(_response("end_turn"))

    assert result.text is None
    assert result.tool_calls == []


@pytest.mark.asyncio
async def test_tool_use_stop_still_runs_the_tool() -> None:
    calls: list[int] = []
    engine = _engine(_response("tool_use", _tool_use()), _response("end_turn", _text("sent")))
    runner = Runner(_agent(engine, calls), session_store=SessionStore())

    response = await runner.run_async(SESSION, USER_TEXT)

    assert calls == [AMOUNT]
    assert response.content == "sent"


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reason", ["pause_turn", "a_reason_added_later"])
async def test_other_reasons_are_logged_and_keep_the_current_behavior(
    caplog: pytest.LogCaptureFixture, stop_reason: str
) -> None:
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = await _generate(_response(stop_reason, _text(), _tool_use()))

    assert result.text == MODEL_TEXT
    assert [call.name for call in result.tool_calls] == ["transfer_money"]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert stop_reason in warnings[0]
    _assert_no_conversation_logged(caplog)


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reason", [["max_tokens"], {"reason": "refusal"}, 7])
async def test_a_non_string_stop_reason_is_logged_not_raised(
    caplog: pytest.LogCaptureFixture, stop_reason: object
) -> None:
    body = _response(None, _text())
    body["stop_reason"] = stop_reason

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = await _generate(body)

    assert result.text == MODEL_TEXT
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "non-string stop_reason" in warnings[0]
