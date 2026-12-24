"""GeminiEngine reads ``candidates[0].finishReason`` before a response becomes a turn (#310).

A response cut by the token limit must not run its function calls, a blocked or
malformed response must not be stored as a successful turn, and a truncated response
with no content must not become an empty reply. Errors and logs name the reason, never
the conversation.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx
import pytest

from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines.gemini import GeminiEngine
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
LOGGER = "chatflow_agent.engine.gemini"

TRUNCATED = ["MAX_TOKENS", "CONTINUATION"]
BLOCKED = [
    "SAFETY",
    "RECITATION",
    "LANGUAGE",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
    "IMAGE_SAFETY",
    "IMAGE_PROHIBITED_CONTENT",
    "IMAGE_RECITATION",
    "ESCALATION",
    "PUP_LIMITED_DISABLED",
]
MALFORMED = [
    "MALFORMED_FUNCTION_CALL",
    "UNEXPECTED_TOOL_CALL",
    "TOO_MANY_TOOL_CALLS",
    "MISSING_THOUGHT_SIGNATURE",
    "MALFORMED_RESPONSE",
]


def _response(
    finish_reason: str | None, *, text: str | None = MODEL_TEXT, tool: bool = False
) -> dict[str, Any]:
    parts: list[dict[str, Any]] = []
    if text is not None:
        parts.append({"text": text})
    if tool:
        parts.append({"functionCall": {"name": "transfer_money", "args": {"amount": AMOUNT}}})
    candidate: dict[str, Any] = {"content": {"role": "model", "parts": parts}}
    if finish_reason is not None:
        candidate["finishReason"] = finish_reason
    return {"candidates": [candidate]}


def _engine(*bodies: dict[str, Any]) -> GeminiEngine:
    queue = list(bodies)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=queue.pop(0) if len(queue) > 1 else queue[0])

    return GeminiEngine(
        api_key="gemini-finish-reason-test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def _agent(engine: GeminiEngine, calls: list[int]) -> Agent:
    agent = Agent(name="Bank", instructions="Move money when asked.", engine=engine)

    @agent.tool
    def transfer_money(amount: int) -> str:
        """Transfer money."""
        calls.append(amount)
        return "done"

    return agent


async def _generate(body: dict[str, Any]) -> Any:
    engine = _engine(body)
    agent = Agent(name="Bot", instructions="x")
    return await engine.generate_turn_async(agent, [Message(role=Role.USER, content=USER_TEXT)])


def _assert_no_conversation_in(text: str) -> None:
    assert USER_TEXT not in text
    assert MODEL_TEXT not in text
    assert str(AMOUNT) not in text


def _assert_no_conversation_logged(caplog: pytest.LogCaptureFixture) -> None:
    for record in caplog.records:
        _assert_no_conversation_in(record.getMessage())


@pytest.fixture(autouse=True)
def _default_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GOOGLE_GEMINI_BASE_URL", raising=False)


# Function calls in a truncated, blocked, or malformed response never run ----------------


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", [*TRUNCATED, "SAFETY", "MALFORMED_FUNCTION_CALL"])
@pytest.mark.parametrize("text", [None, MODEL_TEXT], ids=["call-only", "text-and-call"])
async def test_calls_of_a_cut_blocked_or_malformed_response_do_not_run_and_the_turn_rolls_back(
    caplog: pytest.LogCaptureFixture, finish_reason: str, text: str | None
) -> None:
    calls: list[int] = []
    store = SessionStore()
    engine = _engine(_response(finish_reason, text=text, tool=True), _response("STOP", text="after"))
    runner = Runner(_agent(engine, calls), session_store=store)

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(ProviderError, match=f"finishReason={finish_reason}") as raised:
            await runner.run_async(SESSION, USER_TEXT)

    assert calls == [], "no tool runs from that response"
    session = store.get(SESSION)
    assert session is None or session.history == [], "the turn rolled back"
    _assert_no_conversation_in(str(raised.value))
    _assert_no_conversation_logged(caplog)


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", TRUNCATED)
async def test_cut_call_error_says_no_tool_ran(finish_reason: str) -> None:
    with pytest.raises(ProviderError) as raised:
        await _generate(_response(finish_reason, text=None, tool=True))

    message = str(raised.value)
    assert message.startswith("Gemini ")
    assert "no tool was run" in message


# Blocked and malformed responses -----------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", [*BLOCKED, *MALFORMED])
@pytest.mark.parametrize("text", [None, MODEL_TEXT], ids=["no-text", "partial-text"])
async def test_blocked_or_malformed_responses_raise_instead_of_storing_a_reply(
    finish_reason: str, text: str | None
) -> None:
    with pytest.raises(ProviderError, match=f"finishReason={finish_reason}") as raised:
        await _generate(_response(finish_reason, text=text))

    _assert_no_conversation_in(str(raised.value))


@pytest.mark.asyncio
async def test_safety_without_content_rolls_back_the_turn(caplog: pytest.LogCaptureFixture) -> None:
    calls: list[int] = []
    store = SessionStore()
    body = {"candidates": [{"finishReason": "SAFETY", "safetyRatings": []}]}
    engine = _engine(body, _response("STOP", text="after"))
    runner = Runner(_agent(engine, calls), session_store=store)

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(ProviderError, match="finishReason=SAFETY"):
            await runner.run_async(SESSION, USER_TEXT)

    session = store.get(SESSION)
    assert session is None or session.history == []
    _assert_no_conversation_logged(caplog)


@pytest.mark.asyncio
async def test_finish_message_is_not_included() -> None:
    body = _response("SAFETY", text=None)
    body["candidates"][0]["finishMessage"] = f"blocked because {USER_TEXT}"

    with pytest.raises(ProviderError) as raised:
        await _generate(body)

    assert "blocked because" not in str(raised.value)
    _assert_no_conversation_in(str(raised.value))


# Truncated responses without function calls ------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", TRUNCATED)
@pytest.mark.parametrize("text", [None, ""], ids=["no-parts", "empty-text"])
async def test_truncated_response_with_no_content_raises_instead_of_an_empty_reply(
    finish_reason: str, text: str | None
) -> None:
    with pytest.raises(ProviderError, match=f"finishReason={finish_reason}") as raised:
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
    assert f"finishReason={finish_reason}" in warnings[0]
    assert "truncated" in warnings[0]
    _assert_no_conversation_logged(caplog)


# Normal and unknown reasons --------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["STOP", "FINISH_REASON_UNSPECIFIED", None])
async def test_normal_text_responses_are_unchanged_and_not_logged(
    caplog: pytest.LogCaptureFixture, finish_reason: str | None
) -> None:
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = await _generate(_response(finish_reason))

    assert result.text == MODEL_TEXT
    assert caplog.records == []


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [{}, {"candidates": []}, _response("STOP", text=None)])
async def test_empty_normal_responses_are_unchanged(body: dict[str, Any]) -> None:
    result = await _generate(body)

    assert result.text is None
    assert result.tool_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["STOP", None])
async def test_function_call_with_a_normal_finish_still_runs_the_tool(
    finish_reason: str | None,
) -> None:
    calls: list[int] = []
    engine = _engine(_response(finish_reason, text=None, tool=True), _response("STOP", text="sent"))
    runner = Runner(_agent(engine, calls), session_store=SessionStore())

    response = await runner.run_async(SESSION, USER_TEXT)

    assert calls == [AMOUNT]
    assert response.content == "sent"


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["OTHER", "IMAGE_OTHER", "NO_IMAGE", "A_REASON_ADDED_LATER"])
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
@pytest.mark.parametrize("finish_reason", [["MAX_TOKENS"], {"reason": "SAFETY"}, 7])
async def test_a_non_string_finish_reason_is_logged_not_raised(
    caplog: pytest.LogCaptureFixture, finish_reason: object
) -> None:
    body = _response(None)
    body["candidates"][0]["finishReason"] = finish_reason

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = await _generate(body)

    assert result.text == MODEL_TEXT
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "non-string finishReason" in warnings[0]
