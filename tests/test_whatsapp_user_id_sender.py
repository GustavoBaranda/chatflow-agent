"""Users without a visible phone number get an answer (#369).

Meta omits ``from`` for them and names them with a business-scoped user ID in
``from_user_id``. The reply goes to that ID in ``recipient``, never in ``to``.
"""

from __future__ import annotations

import functools
import hashlib
import hmac
import json
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest
from starlette.testclient import TestClient

from chatflow_agent.channels.whatsapp import WhatsAppChannel
from chatflow_agent.core._redaction import mask_session_id
from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines import BaseEngine
from chatflow_agent.core.engines.base import EngineTurnResult
from chatflow_agent.core.memory import SessionStore, SQLiteSessionStore
from chatflow_agent.core.runner import Runner
from chatflow_agent.exceptions import SessionDeletedError
from chatflow_agent.types import Message, Role

PHONE = "5491100000369"
USER_ID = "US.13491208655302741918"
MASKED = "US.***918"
SECRET = "fixture-secret"


class _Engine(BaseEngine):
    """Echoes the last user message, or raises ``error``."""

    def __init__(self) -> None:
        self.turns: list[str] = []
        self.error: Exception | None = None

    async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
        text = next(m.content for m in reversed(history) if m.role == Role.USER) or ""
        self.turns.append(text)
        if self.error:
            raise self.error
        return EngineTurnResult(text=f"reply to {text}")


class _Bot:
    """A channel whose webhook is signed and whose outbound requests reach a mock of Meta."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.engine = _Engine()
        self.store = SessionStore()
        self.outbound: list[dict[str, Any]] = []
        self.meta_response = httpx.Response(200, json={})
        self.expired: list[str] = []
        self.channel = WhatsAppChannel(
            verify_token="fixture-token",
            access_token="fixture-access",
            phone_number_id="100000000000001",
            app_secret=SECRET,
            on_24h_window_expired=self.expired.append,
        )
        self.channel.attach(
            Runner(
                Agent(name="Bot", instructions="Test"),
                session_store=self.store,
                engine=self.engine,
            )
        )
        self.client = TestClient(self.channel.app)
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            functools.partial(httpx.AsyncClient, transport=httpx.MockTransport(self._meta)),
        )

    def _meta(self, request: httpx.Request) -> httpx.Response:
        self.outbound.append(json.loads(request.content))
        return self.meta_response

    def post(self, *messages: dict[str, Any]) -> httpx.Response:
        raw = json.dumps({"entry": [{"changes": [{"value": {"messages": messages}}]}]}).encode()
        signature = hmac.new(SECRET.encode(), raw, hashlib.sha256).hexdigest()
        response = self.client.post(
            "/webhook",
            content=raw,
            headers={
                "Content-Type": "application/json",
                "X-Hub-Signature-256": f"sha256={signature}",
            },
        )
        assert response.status_code == 200
        return response


@pytest.fixture
def bot(monkeypatch: pytest.MonkeyPatch) -> _Bot:
    return _Bot(monkeypatch)


def _message(name: str, **fields: Any) -> dict[str, Any]:
    return {"id": f"wamid.{name}", "type": "text", "text": {"body": name}, **fields}


def _assert_private(caplog: pytest.LogCaptureFixture) -> None:
    """No record, as a handler would write it, carries the complete user ID."""
    formatter = logging.Formatter("%(name)s %(levelname)s %(message)s")
    text = "\n".join(formatter.format(record) for record in caplog.records)
    assert USER_ID not in text
    assert USER_ID.partition(".")[2] not in text


def test_reply_goes_to_the_user_id(bot: _Bot, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG):
        response = bot.post(_message("hi", from_user_id=USER_ID))

    assert response.json() == {"status": "success", "sender": MASKED, "messages_queued": 1}
    assert bot.engine.turns == ["hi"]
    assert bot.outbound == [
        {
            "messaging_product": "whatsapp",
            "recipient": USER_ID,
            "type": "text",
            "text": {"body": "reply to hi"},
        }
    ]
    session = bot.store.get(USER_ID)
    assert session.metadata["user_id"] == USER_ID
    assert "phone" not in session.metadata
    _assert_private(caplog)


@pytest.mark.parametrize("extra", [{}, {"from_user_id": USER_ID}])
def test_a_visible_phone_number_is_still_the_sender(bot: _Bot, extra: dict[str, Any]) -> None:
    response = bot.post(_message("hi", **{"from": PHONE}, **extra))

    assert response.json()["sender"] == "5491***369"
    assert bot.outbound == [
        {
            "messaging_product": "whatsapp",
            "to": PHONE,
            "type": "text",
            "text": {"body": "reply to hi"},
        }
    ]
    session = bot.store.get(PHONE)
    assert session.metadata["phone"] == PHONE
    assert "user_id" not in session.metadata


def test_messages_are_grouped_by_sender_and_deduplicated(bot: _Bot) -> None:
    first = _message("one", from_user_id=USER_ID)
    bot.post(first, _message("other", **{"from": PHONE}), _message("two", from_user_id=USER_ID))
    repeated = bot.post(first)

    assert "messages_queued" not in repeated.json() or repeated.json()["messages_queued"] == 0
    assert sorted(bot.engine.turns) == ["one", "other", "two"]
    replies = [b["text"]["body"] for b in bot.outbound if b.get("recipient") == USER_ID]
    assert replies == ["reply to one", "reply to two"]
    assert [b["text"]["body"] for b in bot.outbound if b.get("to") == PHONE] == ["reply to other"]


def test_unsupported_media_is_answered(bot: _Bot) -> None:
    bot.post({"id": "wamid.image", "type": "image", "image": {}, "from_user_id": USER_ID})

    assert bot.engine.turns == []
    [body] = bot.outbound
    assert body["recipient"] == USER_ID
    assert "to" not in body
    assert body["text"]["body"] == bot.channel.unsupported_media_message


@pytest.mark.parametrize("msg_type", ["reaction", "system"])
def test_reactions_and_system_events_are_still_ignored(bot: _Bot, msg_type: str) -> None:
    bot.post({"id": "wamid.event", "type": msg_type, msg_type: {}, "from_user_id": USER_ID})

    assert bot.engine.turns == []
    assert bot.outbound == []


def test_the_24h_hook_receives_the_user_id(bot: _Bot, caplog: pytest.LogCaptureFixture) -> None:
    bot.meta_response = httpx.Response(400, json={"error": {"code": 131047}})
    with caplog.at_level(logging.DEBUG):
        bot.post(_message("hi", from_user_id=USER_ID))

    assert bot.expired == [USER_ID]
    assert MASKED in caplog.text
    _assert_private(caplog)


def test_outbound_error_masks_the_user_id(bot: _Bot, caplog: pytest.LogCaptureFixture) -> None:
    bot.meta_response = httpx.Response(
        400, json={"error": {"code": 100, "message": f"Cannot send to {USER_ID}"}}
    )
    with caplog.at_level(logging.DEBUG):
        bot.post(_message("hi", from_user_id=USER_ID))

    assert f"Cannot send to {MASKED}" in caplog.text
    _assert_private(caplog)


def test_traceback_masks_the_user_id(bot: _Bot, caplog: pytest.LogCaptureFixture) -> None:
    bot.engine.error = SessionDeletedError(f"Session '{USER_ID}' was deleted.")
    with caplog.at_level(logging.DEBUG):
        bot.post(_message("hi", from_user_id=USER_ID))

    assert f"Session '{MASKED}' was deleted." in caplog.text
    [body] = bot.outbound
    assert body["text"]["body"] == bot.channel.fallback_message
    _assert_private(caplog)


def test_store_warning_masks_the_user_id(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    db = tmp_path / "sessions.db"
    store, other = SQLiteSessionStore(db), SQLiteSessionStore(db)
    try:
        session = store.get_or_create(USER_ID, Agent(name="Bot", instructions="Test"))
        other.delete(USER_ID)
        with caplog.at_level(logging.DEBUG):
            session.refresh()
    finally:
        store.close()
        other.close()

    assert MASKED in caplog.text
    _assert_private(caplog)


@pytest.mark.parametrize(
    ("session_id", "masked"),
    [
        (USER_ID, MASKED),
        ("US.ENT.11815799212886844830", "US.***830"),
        ("AR.a1", "AR.***"),
        ("AR.123456", "AR.***"),
        # Session IDs of other applications stay readable.
        ("customer-42", "customer-42"),
        ("us.13491208655302741918", "us.13491208655302741918"),
        ("US.1349-1208", "US.1349-1208"),
        (f"US.{'1' * 129}", f"US.{'1' * 129}"),
    ],
)
def test_mask_session_id(session_id: str, masked: str) -> None:
    assert mask_session_id(session_id) == masked
