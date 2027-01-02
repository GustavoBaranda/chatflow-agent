"""Messages that name no sender are ignored with a warning (#369).

Meta omits ``from`` when a user has adopted a username and their phone number is not
available. ``from_user_id`` names the sender then: see test_whatsapp_user_id_sender.py.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest
from starlette.testclient import TestClient

from chatflow_agent.channels.whatsapp import WhatsAppChannel
from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines import BaseEngine
from chatflow_agent.core.engines.base import EngineTurnResult
from chatflow_agent.core.memory import SessionStore
from chatflow_agent.core.runner import Runner
from chatflow_agent.types import Message

CUSTOMER = "5491100000369"
USER_ID = "US.00000000000000000369"
WARNING = "without a sender phone number or user ID"


class _Engine(BaseEngine):
    async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
        return EngineTurnResult(text="reply")


@pytest.fixture
def store() -> SessionStore:
    return SessionStore()


@pytest.fixture
def sent() -> list[str]:
    return []


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, store: SessionStore, sent: list[str]) -> TestClient:
    channel = WhatsAppChannel(
        verify_token="fixture-token",
        access_token="fixture-access",
        phone_number_id="100000000000001",
        verify_signature=False,
    )
    channel.attach(
        Runner(Agent(name="Bot", instructions="Test"), session_store=store, engine=_Engine())
    )

    async def record(to_phone: str, text: str) -> None:
        sent.append(to_phone)

    monkeypatch.setattr(channel, "_send_outbound_whatsapp", record)
    return TestClient(channel.app)


def _message(name: str, **fields: Any) -> dict[str, Any]:
    return {"id": f"wamid.{name}", "type": "text", "text": {"body": "private-text"}, **fields}


def _post(client: TestClient, *messages: dict[str, Any]) -> dict[str, Any]:
    response = client.post(
        "/webhook", json={"entry": [{"changes": [{"value": {"messages": messages}}]}]}
    )
    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    return body


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"from": None},
        {"from": ""},
        {"from_user_id": None},
        {"from_user_id": ""},
        {"from_user_id": 13491208655302},
        {"from_user_id": [USER_ID]},
        {"from_user_id": {"id": USER_ID}},
        {"from_user_id": f"{USER_ID} "},
        {"from_user_id": "US."},
        {"from_user_id": "not a user ID"},
        {"type": "image", "image": {"id": "1"}},
    ],
)
def test_message_without_a_sender_logs_one_warning(
    client: TestClient,
    store: SessionStore,
    sent: list[str],
    caplog: pytest.LogCaptureFixture,
    fields: dict[str, Any],
) -> None:
    with caplog.at_level(logging.WARNING, logger="chatflow_agent.whatsapp"):
        body = _post(client, _message("hidden", **fields))

    assert body == {"status": "ignored_or_status_update"}
    assert sent == []
    assert not store.is_message_processed("wamid.hidden")
    assert len([r for r in caplog.records if WARNING in r.getMessage()]) == 1
    for private in ("private-text", USER_ID, "wamid.hidden"):
        assert private not in caplog.text


@pytest.mark.parametrize("msg_type", ["reaction", "system"])
def test_ignored_events_without_a_phone_number_log_nothing(
    client: TestClient, sent: list[str], caplog: pytest.LogCaptureFixture, msg_type: str
) -> None:
    with caplog.at_level(logging.WARNING, logger="chatflow_agent.whatsapp"):
        body = _post(client, {"id": "wamid.event", "type": msg_type, msg_type: {}})

    assert body == {"status": "ignored_or_status_update"}
    assert sent == []
    assert WARNING not in caplog.text


def test_other_messages_of_the_delivery_are_answered(
    client: TestClient, sent: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="chatflow_agent.whatsapp"):
        body = _post(
            client,
            _message("hidden"),
            _message("visible", **{"from": CUSTOMER, "from_user_id": USER_ID}),
        )

    assert body["messages_queued"] == 1
    assert sent == [CUSTOMER]
    assert caplog.text.count(WARNING) == 1
