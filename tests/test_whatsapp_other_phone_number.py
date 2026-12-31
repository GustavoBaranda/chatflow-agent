"""Messages sent to another business number are ignored (#370).

Several numbers can deliver events to one webhook URL. Each change names its number in
``value.metadata.phone_number_id``. A channel configured for a different number must not
answer it, and must not record its ``wamid``, or the right channel would skip the event as
a duplicate on a shared store.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from chatflow_agent.channels.whatsapp import WhatsAppChannel
from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines import BaseEngine
from chatflow_agent.core.engines.base import EngineTurnResult
from chatflow_agent.core.memory import BaseSessionStore, SessionStore, SQLiteSessionStore
from chatflow_agent.core.runner import Runner
from chatflow_agent.types import Message, Role

NUMBER_A = "100000000000001"
NUMBER_B = "200000000000002"
CUSTOMER = "5491100000370"
WARNING = "sent to another business number"
_MISSING = object()


class _Engine(BaseEngine):
    async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
        text = next(m.content for m in reversed(history) if m.role == Role.USER) or ""
        return EngineTurnResult(text=f"re:{text}")


def _channel(
    monkeypatch: pytest.MonkeyPatch, store: BaseSessionStore, number: Any
) -> tuple[WhatsAppChannel, list[str]]:
    """A channel for ``number`` and the list of replies it sends."""
    channel = WhatsAppChannel(
        verify_token="fixture-token",
        access_token="fixture-access",
        phone_number_id=number,
        verify_signature=False,
    )
    channel.attach(
        Runner(Agent(name="Bot", instructions="Test"), session_store=store, engine=_Engine())
    )
    sent: list[str] = []

    async def record(to_phone: str, text: str) -> None:
        sent.append(text)

    monkeypatch.setattr(channel, "_send_outbound_whatsapp", record)
    return channel, sent


def _change(text: str, metadata: Any = _MISSING) -> dict[str, Any]:
    value: dict[str, Any] = {
        "messages": [
            {"id": f"wamid.{text}", "from": CUSTOMER, "type": "text", "text": {"body": text}}
        ]
    }
    if metadata is not _MISSING:
        value["metadata"] = metadata
    return {"field": "messages", "value": value}


def _to(number: Any) -> dict[str, Any]:
    return {"display_phone_number": "15550000000", "phone_number_id": number}


def _post(channel: WhatsAppChannel, *changes: dict[str, Any]) -> dict[str, Any]:
    response = TestClient(channel.app).post(
        "/webhook", json={"object": "whatsapp_business_account", "entry": [{"changes": changes}]}
    )
    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    return body


def test_message_for_another_number_is_ignored(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    store = SessionStore()
    channel, sent = _channel(monkeypatch, store, NUMBER_A)

    with caplog.at_level(logging.WARNING, logger="chatflow_agent.whatsapp"):
        body = _post(channel, _change("private-text", _to(NUMBER_B)))

    assert body == {"status": "ignored_or_status_update"}
    assert sent == []
    assert not store.is_message_processed("wamid.private-text")
    warnings = [r.getMessage() for r in caplog.records if WARNING in r.getMessage()]
    assert len(warnings) == 1
    assert "private-text" not in caplog.text
    assert CUSTOMER not in caplog.text


@pytest.mark.parametrize(
    ("configured", "metadata"),
    [
        (NUMBER_A, _to(NUMBER_A)),
        (NUMBER_A, _to(int(NUMBER_A))),
        (int(NUMBER_A), _to(NUMBER_A)),
        (None, _to(NUMBER_B)),
        ("", _to(NUMBER_B)),
        (NUMBER_A, _MISSING),
        (NUMBER_A, None),
        (NUMBER_A, "not-an-object"),
        (NUMBER_A, [NUMBER_B]),
        (NUMBER_A, {}),
        (NUMBER_A, _to(None)),
        (NUMBER_A, _to("")),
        (NUMBER_A, _to({"id": NUMBER_B})),
        (NUMBER_A, _to(True)),
    ],
)
def test_equal_missing_or_malformed_ids_are_processed(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    configured: Any,
    metadata: Any,
) -> None:
    store = SessionStore()
    channel, _ = _channel(monkeypatch, store, configured)

    with caplog.at_level(logging.WARNING, logger="chatflow_agent.whatsapp"):
        body = _post(channel, _change("hello", metadata))

    assert body["messages_queued"] == 1
    assert store.is_message_processed("wamid.hello")
    assert WARNING not in caplog.text


def test_integer_id_of_another_number_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    channel, sent = _channel(monkeypatch, SessionStore(), NUMBER_A)
    assert _post(channel, _change("hello", _to(int(NUMBER_B)))) == {
        "status": "ignored_or_status_update"
    }
    assert sent == []


def test_mixed_delivery_processes_only_matching_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    store = SessionStore()
    channel, sent = _channel(monkeypatch, store, NUMBER_A)

    body = _post(channel, _change("for-b", _to(NUMBER_B)), _change("for-a", _to(NUMBER_A)))

    assert body["messages_queued"] == 1
    assert sent == ["re:for-a"]
    assert not store.is_message_processed("wamid.for-b")


@pytest.mark.parametrize("extra", [{}, {"messages": []}, {"messages": None}])
def test_status_only_change_logs_no_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, extra: dict[str, Any]
) -> None:
    channel, _ = _channel(monkeypatch, SessionStore(), NUMBER_A)
    status = {"metadata": _to(NUMBER_B), "statuses": [{"status": "delivered"}], **extra}

    with caplog.at_level(logging.WARNING, logger="chatflow_agent.whatsapp"):
        assert _post(channel, {"value": status}) == {"status": "ignored_or_status_update"}

    assert WARNING not in caplog.text


def test_generic_payload_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    channel, sent = _channel(monkeypatch, SessionStore(), NUMBER_A)
    response = TestClient(channel.app).post(
        "/webhook",
        json={"phone": CUSTOMER, "message": "hi", "metadata": _to(NUMBER_B)},
    )
    assert response.status_code == 200
    assert sent == ["re:hi"]


@pytest.fixture(params=["memory", "sqlite"])
def shared_store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[BaseSessionStore]:
    factories: dict[str, Callable[[], BaseSessionStore]] = {
        "memory": SessionStore,
        "sqlite": lambda: SQLiteSessionStore(str(tmp_path / "sessions.db")),
    }
    store = factories[request.param]()
    yield store
    if isinstance(store, SQLiteSessionStore):
        store.close()


@pytest.mark.parametrize("order", ["ab", "ba"])
def test_right_channel_answers_on_a_shared_store(
    monkeypatch: pytest.MonkeyPatch, shared_store: BaseSessionStore, order: str
) -> None:
    channel_a, sent_a = _channel(monkeypatch, shared_store, NUMBER_A)
    channel_b, sent_b = _channel(monkeypatch, shared_store, NUMBER_B)
    channels = {"a": channel_a, "b": channel_b}

    for name in order:
        _post(channels[name], _change("for-b", _to(NUMBER_B)))

    assert sent_a == []
    assert sent_b == ["re:for-b"]
