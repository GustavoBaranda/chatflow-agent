"""No library log record carries an unmasked phone-like session ID (#312).

WhatsApp uses the sender's phone number as the session ID. Errors such as
``SessionDeletedError`` put that ID in their message, so a log record that includes the
error text or its traceback must mask it, including chained causes and contexts. The
SQLite store warnings must mask it the same way the runner does.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from chatflow_agent.channels.whatsapp import WhatsAppChannel, _DispatchBackstopTimeout
from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines import BaseEngine
from chatflow_agent.core.engines.base import EngineTurnResult
from chatflow_agent.core.memory import SQLiteSessionStore
from chatflow_agent.core.runner import Runner, _SessionWaitTimeout, _TurnTimeout
from chatflow_agent.exceptions import SessionDeletedError
from chatflow_agent.types import Message, Role

PHONE = "5491155554444"
MASKED = "5491***444"
FORMATTER = logging.Formatter("%(name)s %(levelname)s %(message)s")


def _formatted(caplog: pytest.LogCaptureFixture) -> str:
    """Every captured record as a handler would write it, traceback and chain included."""
    return "\n".join(FORMATTER.format(record) for record in caplog.records)


def _assert_phone_masked(caplog: pytest.LogCaptureFixture) -> str:
    text = _formatted(caplog)
    assert PHONE not in text
    for record in caplog.records:
        assert PHONE not in record.getMessage()
        if record.exc_info:
            assert PHONE not in FORMATTER.formatException(record.exc_info)
    return text


def _last_user_text(history: list[Message]) -> str:
    return next(m.content for m in reversed(history) if m.role == Role.USER) or ""


class _RaisingEngine(BaseEngine):
    def __init__(self, error: BaseException) -> None:
        self.error = error

    async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
        raise self.error


def _deleted() -> SessionDeletedError:
    return SessionDeletedError(f"Session '{PHONE}' was deleted; the message was not stored.")


def _raise_from() -> RuntimeError:
    try:
        raise _deleted()
    except SessionDeletedError as cause:
        error = RuntimeError(f"wrapped while handling {PHONE}")
        error.__cause__ = cause
        return error


def _raise_during() -> RuntimeError:
    try:
        raise _deleted()
    except SessionDeletedError as context:
        error = RuntimeError("failed while handling a deleted session")
        error.__context__ = context
        return error


def _channel(engine: BaseEngine, store: Any = None, **kwargs: Any) -> WhatsAppChannel:
    channel = WhatsAppChannel(verify_token="tok", verify_signature=False, **kwargs)
    channel.attach(Runner(Agent(name="Bot", instructions="x"), session_store=store, engine=engine))
    return channel


# WhatsApp background errors --------------------------------------------------------------

WAMID = "wamid.GA01NTQ5MTE1NTU1NDQ0NA=="
REFERENCE = hashlib.sha256(WAMID.encode()).hexdigest()[:12]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "label"),
    [
        (_SessionWaitTimeout, "Session busy"),
        (_TurnTimeout, "Turn timed out"),
        (_DispatchBackstopTimeout, "Dispatch backstop expired"),
        (asyncio.TimeoutError, "TimeoutError raised while dispatching"),
        (RuntimeError, "Error dispatching"),
    ],
)
async def test_whatsapp_logs_only_a_message_reference(
    error: type[Exception], label: str, caplog: pytest.LogCaptureFixture
) -> None:
    channel = _channel(_RaisingEngine(RuntimeError()))
    dispatch = AsyncMock(side_effect=error(f"failed for {PHONE} on {WAMID}"))
    with patch.object(channel, "dispatch_async", dispatch):
        await channel._process_message_background(wamid=WAMID, sender_phone=PHONE, user_text="hi")

    assert dispatch.await_args.kwargs["metadata"]["wamid"] == WAMID
    text = _assert_phone_masked(caplog)
    assert label in text
    assert f"wamid={REFERENCE} from {MASKED}" in text
    assert WAMID not in text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "label"),
    [
        ('{"error":{"message":"to=' + PHONE + '"}}', "Failed to send outbound"),
        ("to=" + PHONE, "Unable to parse"),
        ('{"error":{"code":131047}}', "Error executing on_24h_window_expired"),
    ],
)
async def test_whatsapp_outbound_errors_mask_the_recipient(
    body: str, label: str, caplog: pytest.LogCaptureFixture
) -> None:
    def failing_hook(phone: str) -> None:
        raise RuntimeError(f"to={phone}")

    channel = _channel(
        _RaisingEngine(RuntimeError()),
        access_token="test_token",
        phone_number_id="123",
        on_24h_window_expired=failing_hook,
    )
    with patch("httpx.AsyncClient") as client:
        client.return_value.__aenter__.return_value.post = AsyncMock(
            return_value=httpx.Response(400, text=body)
        )
        assert not await channel._send_single_outbound_whatsapp(PHONE, "hi")

    text = _assert_phone_masked(caplog)
    assert any(label in line and f"to={MASKED}" in line for line in text.splitlines())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_error",
    [_deleted, _raise_from, _raise_during, lambda: asyncio.TimeoutError(f"timed out for {PHONE}")],
    ids=["message", "cause", "context", "timeout-error"],
)
async def test_whatsapp_dispatch_errors_mask_the_phone_in_message_traceback_and_chain(
    caplog: pytest.LogCaptureFixture, make_error: Any
) -> None:
    channel = _channel(_RaisingEngine(make_error()))

    with caplog.at_level(logging.DEBUG):
        await channel._process_message_background(
            wamid="wamid.mask", sender_phone=PHONE, user_text="hola"
        )

    text = _assert_phone_masked(caplog)
    errors = [r for r in caplog.records if r.name == "chatflow_agent.whatsapp" and r.levelno >= logging.ERROR]
    assert errors, "the dispatch error is still logged"
    assert MASKED in text
    assert "Traceback (most recent call last)" in text, "the traceback is still logged, masked"


@pytest.mark.asyncio
async def test_whatsapp_chain_keeps_both_error_classes(caplog: pytest.LogCaptureFixture) -> None:
    channel = _channel(_RaisingEngine(_raise_from()))

    with caplog.at_level(logging.DEBUG):
        await channel._process_message_background(
            wamid="wamid.mask", sender_phone=PHONE, user_text="hola"
        )

    text = _assert_phone_masked(caplog)
    assert "SessionDeletedError" in text
    assert "RuntimeError" in text


@pytest.mark.asyncio
async def test_whatsapp_unhandled_and_fallback_errors_mask_the_phone(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    channel = _channel(
        _RaisingEngine(RuntimeError("engine down")), access_token="token", phone_number_id="123"
    )

    async def failing_send(to_phone: str, text: str) -> None:
        raise RuntimeError(f"could not send to {to_phone} for {WAMID}")

    monkeypatch.setattr(channel, "_send_outbound_whatsapp", failing_send)

    with caplog.at_level(logging.DEBUG):
        await channel._process_message_background(
            wamid=WAMID, sender_phone=PHONE, user_text="hola"
        )

    text = _assert_phone_masked(caplog)
    assert f"Unhandled error in BG task wamid={REFERENCE} from {MASKED}" in text
    assert WAMID not in text
    assert text.count("could not send to " + MASKED) >= 2, "unhandled error and fallback error"


@pytest.mark.asyncio
async def test_whatsapp_session_deleted_during_a_real_turn(
    caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    store = SQLiteSessionStore(tmp_path / "wa.db")

    class DeletingEngine(BaseEngine):
        async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
            store.delete(PHONE)
            return EngineTurnResult(text="reply")

    channel = _channel(DeletingEngine(), store)
    try:
        with caplog.at_level(logging.DEBUG):
            await channel._process_message_background(
                wamid="wamid.mask", sender_phone=PHONE, user_text="hola"
            )
    finally:
        store.close()

    text = _assert_phone_masked(caplog)
    assert "SessionDeletedError" in text
    assert MASKED in text


# SQLite store warnings ---------------------------------------------------------------


class _GatedEngine(BaseEngine):
    def __init__(self, *, fail: tuple[str, ...] = ()) -> None:
        self.fail = fail
        self.gates: dict[str, asyncio.Event] = {}
        self.entered: dict[str, asyncio.Event] = {}

    def gate(self, label: str) -> None:
        self.gates[label] = asyncio.Event()
        self.entered[label] = asyncio.Event()

    async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
        text = _last_user_text(history)
        if text in self.gates:
            self.entered[text].set()
            await self.gates[text].wait()
        if text in self.fail:
            raise RuntimeError("turn failed")
        return EngineTurnResult(text=f"re:{text}")


@pytest.mark.parametrize("db_kind", ["disk", "memory"])
def test_sqlite_warning_for_a_session_deleted_while_a_turn_waited(
    caplog: pytest.LogCaptureFixture, tmp_path: Path, db_kind: str
) -> None:
    """refresh() is what a queued turn runs once it holds the lock."""
    store = SQLiteSessionStore(tmp_path / "deleted.db" if db_kind == "disk" else ":memory:")
    try:
        session = store.get_or_create(PHONE, Agent(name="Bot", instructions="x"))
        store.delete(PHONE)
        with caplog.at_level(logging.DEBUG):
            session.refresh()
    finally:
        store.close()

    text = _assert_phone_masked(caplog)
    assert "was deleted while a turn was waiting" in text
    assert MASKED in text


@pytest.mark.asyncio
async def test_sqlite_warning_for_a_session_modified_outside_its_lock(
    caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    db = tmp_path / "shared.db"
    failing = _GatedEngine(fail=("B",))
    failing.gate("B")
    store_1 = SQLiteSessionStore(db)
    store_2 = SQLiteSessionStore(db)
    runner_1 = Runner(Agent(name="Bot", instructions="x"), session_store=store_1, engine=_GatedEngine())
    runner_2 = Runner(Agent(name="Bot", instructions="x"), session_store=store_2, engine=failing)
    try:
        turn_b = asyncio.create_task(runner_2.run_async(PHONE, "B"))
        await failing.entered["B"].wait()
        await runner_1.run_async(PHONE, "A")
        with caplog.at_level(logging.DEBUG):
            failing.gates["B"].set()
            with pytest.raises(RuntimeError):
                await turn_b
    finally:
        store_1.close()
        store_2.close()

    text = _assert_phone_masked(caplog)
    assert "modified outside its lock" in text
    assert MASKED in text


def test_non_phone_session_ids_are_not_masked_in_store_warnings() -> None:
    from chatflow_agent.core._redaction import mask_session_id

    assert mask_session_id("customer-42") == "customer-42"
    assert mask_session_id(PHONE) == MASKED
    assert mask_session_id("+" + PHONE) == "+549***444"
