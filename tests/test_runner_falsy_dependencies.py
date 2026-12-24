"""Regression tests for custom session stores and engines that evaluate as false (#316)."""

from __future__ import annotations

import pytest
from starlette.testclient import TestClient

from chatflow_agent.channels.whatsapp import WhatsAppChannel
from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines.base import BaseEngine, EngineTurnResult
from chatflow_agent.core.memory import SessionStore
from chatflow_agent.core.runner import Runner
from chatflow_agent.types import Message


class _FalsySessionStore(SessionStore):
    """Container-like SessionStore subclass whose bool() is False when empty."""

    def __init__(self) -> None:
        super().__init__()
        self.recorded_dedup_ids: list[str] = []

    def __len__(self) -> int:
        return len(self._sessions)

    def record_processed_message(self, message_id: str) -> bool:
        self.recorded_dedup_ids.append(message_id)
        return super().record_processed_message(message_id)


class _FalsyEngine(BaseEngine):
    """Custom BaseEngine subclass whose __bool__ always returns False."""

    def __init__(self, reply: str = "ok from falsy engine") -> None:
        self.reply = reply
        self.calls: int = 0

    def __bool__(self) -> bool:
        return False

    async def generate_turn_async(
        self,
        agent: Agent,
        history: list[Message],
    ) -> EngineTurnResult:
        self.calls += 1
        return EngineTurnResult(text=self.reply)


@pytest.mark.asyncio
async def test_runner_preserves_falsy_custom_store_and_engine() -> None:
    agent = Agent(name="Assistant", instructions="Reply briefly.")
    store = _FalsySessionStore()
    engine = _FalsyEngine(reply="handled by falsy engine")

    assert bool(store) is False
    assert bool(engine) is False

    runner = Runner(starting_agent=agent, session_store=store, engine=engine)

    assert runner.session_store is store
    assert runner.engine is engine

    response = await runner.run_async(session_id="sess_1", user_message="hello")

    assert response.content == "handled by falsy engine"
    assert engine.calls == 1
    assert len(store) == 1
    session = store.get("sess_1")
    assert session is not None
    assert session.history[-1].content == "handled by falsy engine"


def test_whatsapp_dedup_uses_falsy_session_store() -> None:
    agent = Agent(name="WhatsApp Bot", instructions="Reply briefly.")
    store = _FalsySessionStore()
    engine = _FalsyEngine(reply="whatsapp reply")

    assert bool(store) is False
    assert bool(engine) is False

    runner = Runner(starting_agent=agent, session_store=store, engine=engine)
    channel = WhatsAppChannel(verify_token="test_token", verify_signature=False)
    channel.attach(runner)

    payload = {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "id": "123456",
                "changes": [
                    {
                        "field": "messages",
                        "value": {
                            "messaging_product": "whatsapp",
                            "messages": [
                                {
                                    "from": "5491112345678",
                                    "id": "wamid.falsy-store-1",
                                    "timestamp": "1710000000",
                                    "text": {"body": "hello"},
                                    "type": "text",
                                }
                            ],
                        },
                    }
                ],
            }
        ],
    }

    client = TestClient(channel.app)

    first = client.post("/webhook", json=payload)
    assert first.status_code == 200
    assert first.json()["messages_queued"] == 1
    assert engine.calls == 1
    assert store.recorded_dedup_ids == ["wamid.falsy-store-1"]

    # Reset sessions so the store is falsy again while still holding the dedup record.
    store.delete("5491112345678")
    assert bool(store) is False

    second = client.post("/webhook", json=payload)
    assert second.status_code == 200
    assert second.json()["messages_queued"] == 0
    assert engine.calls == 1
    assert store.recorded_dedup_ids == ["wamid.falsy-store-1", "wamid.falsy-store-1"]
