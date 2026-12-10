"""Custom stores must implement deduplication or fail closed.

The inherited ``BaseSessionStore`` methods used to return ``True`` without storing
the id. These tests keep that path from looking like a working dedup registry.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

import pytest
from starlette.testclient import TestClient

from chatflow_agent import MessageDedupNotSupportedError
from chatflow_agent.channels.whatsapp import WhatsAppChannel
from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engine import EngineTurnResult
from chatflow_agent.core.engines import BaseEngine
from chatflow_agent.core.memory import (
    BaseSessionStore,
    SessionContext,
    SessionStore,
    SQLiteSessionStore,
)
from chatflow_agent.core.runner import Runner
from chatflow_agent.exceptions import ChatFlowError
from chatflow_agent.types import Message

_WORKERS = 8


class _Sessions(BaseSessionStore):
    """CRUD delegated to an in-memory store. Dedup stays on the subclass."""

    def __init__(self) -> None:
        self._sessions = SessionStore()

    def get_or_create(self, session_id: str) -> SessionContext:
        return self._sessions.get_or_create(session_id)

    def get(self, session_id: str) -> SessionContext | None:
        return self._sessions.get(session_id)

    def delete(self, session_id: str) -> None:
        self._sessions.delete(session_id)

    def list_sessions(self) -> list[str]:
        return self._sessions.list_sessions()

    def clear(self) -> None:
        self._sessions.clear()


class _RecordingStore(_Sessions):
    """Records ids under a lock. A repeated id is rejected exactly once."""

    supports_message_dedup = True

    def __init__(self) -> None:
        super().__init__()
        self._ids: set[str] = set()
        self._lock = threading.Lock()

    def is_message_processed(self, message_id: str) -> bool:
        with self._lock:
            return message_id in self._ids

    def record_processed_message(self, message_id: str) -> bool:
        with self._lock:
            if message_id in self._ids:
                return False
            self._ids.add(message_id)
            return True


class _DeclaredButNotImplemented(_Sessions):
    """Claims support and still uses the base methods."""

    supports_message_dedup = True


class _CheckOnly(_Sessions):
    """Overrides the read and leaves the write unimplemented."""

    supports_message_dedup = True

    def is_message_processed(self, message_id: str) -> bool:
        return False


class _OptOut(_Sessions):
    """Explicit opt-out. Calls still raise; they do not accept the id."""

    supports_message_dedup = False


class _Reply(BaseEngine):
    async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
        return EngineTurnResult(text="ok")


def _race(call: Callable[[], bool]) -> list[bool | BaseException]:
    barrier = threading.Barrier(_WORKERS)
    outcomes: list[bool | BaseException] = []
    guard = threading.Lock()

    def worker() -> None:
        barrier.wait()
        try:
            result: bool | BaseException = call()
        except BaseException as exc:
            result = exc
        with guard:
            outcomes.append(result)

    threads = [threading.Thread(target=worker) for _ in range(_WORKERS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return outcomes


def test_message_dedup_not_supported_is_public() -> None:
    assert issubclass(MessageDedupNotSupportedError, ChatFlowError)
    assert "MessageDedupNotSupportedError" in __import__("chatflow_agent").__all__


def test_recording_store_accepts_a_new_id_once() -> None:
    store = _RecordingStore()

    assert store.supports_message_dedup is True
    assert store.record_processed_message("wamid.new") is True
    assert store.is_message_processed("wamid.new") is True
    assert store.record_processed_message("wamid.new") is False
    assert store.record_processed_message("wamid.other") is True
    assert store.is_message_processed("wamid.missing") is False


def test_recording_store_accepts_one_of_many_concurrent_callers() -> None:
    store = _RecordingStore()

    outcomes = _race(lambda: store.record_processed_message("wamid.same"))

    assert outcomes.count(True) == 1
    assert outcomes.count(False) == _WORKERS - 1
    assert store.is_message_processed("wamid.same") is True


def test_store_without_dedup_refuses_new_and_repeated_ids() -> None:
    store = _Sessions()

    assert store.supports_message_dedup is False
    with pytest.raises(MessageDedupNotSupportedError, match="does not implement message deduplication"):
        store.record_processed_message("wamid.new")
    with pytest.raises(MessageDedupNotSupportedError, match="does not accept message ids"):
        store.record_processed_message("wamid.new")
    with pytest.raises(MessageDedupNotSupportedError, match="is_message_processed"):
        store.is_message_processed("wamid.new")


def test_unimplemented_dedup_raises_for_every_concurrent_caller() -> None:
    store = _Sessions()

    outcomes = _race(lambda: store.record_processed_message("wamid.same"))

    assert len(outcomes) == _WORKERS
    assert all(isinstance(item, MessageDedupNotSupportedError) for item in outcomes)
    assert True not in outcomes


def test_declared_support_without_overrides_still_raises() -> None:
    store = _DeclaredButNotImplemented()

    with pytest.raises(MessageDedupNotSupportedError, match="does not override record_processed_message"):
        store.record_processed_message("wamid.new")
    with pytest.raises(MessageDedupNotSupportedError, match="does not override is_message_processed"):
        store.is_message_processed("wamid.new")


def test_overriding_only_one_method_leaves_the_other_closed() -> None:
    store = _CheckOnly()

    assert store.is_message_processed("wamid.new") is False
    with pytest.raises(MessageDedupNotSupportedError, match="does not override record_processed_message"):
        store.record_processed_message("wamid.new")


def test_explicit_opt_out_does_not_accept_ids() -> None:
    store = _OptOut()

    with pytest.raises(MessageDedupNotSupportedError, match="does not implement message deduplication"):
        store.record_processed_message("wamid.new")


def test_session_store_subclass_keeps_builtin_dedup() -> None:
    class _Child(SessionStore):
        pass

    store = _Child()
    assert store.supports_message_dedup is True
    assert store.record_processed_message("wamid.child") is True
    assert store.record_processed_message("wamid.child") is False


def test_sqlite_dedup_contract_is_unchanged() -> None:
    with SQLiteSessionStore(":memory:") as store:
        assert store.supports_message_dedup is True
        assert store.record_processed_message("wamid.sqlite") is True
        assert store.is_message_processed("wamid.sqlite") is True
        assert store.record_processed_message("wamid.sqlite") is False
        assert store.is_message_processed("wamid.other") is False


def _channel(store: BaseSessionStore) -> WhatsAppChannel:
    agent = Agent(name="Bot", instructions="Help.")
    runner = Runner(starting_agent=agent, session_store=store, engine=_Reply())
    channel = WhatsAppChannel(verify_token="fixture-token", verify_signature=False)
    channel.attach(runner)
    return channel


def _payload(message_id: str) -> dict[str, object]:
    return {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "changes": [
                    {
                        "value": {
                            "messages": [
                                {
                                    "from": "5491112345678",
                                    "id": message_id,
                                    "text": {"body": "hola"},
                                    "type": "text",
                                }
                            ]
                        }
                    }
                ]
            }
        ],
    }


def test_whatsapp_uses_a_store_that_implements_dedup() -> None:
    store = _RecordingStore()
    client = TestClient(_channel(store).app)

    first = client.post("/webhook", json=_payload("wamid.once"))
    second = client.post("/webhook", json=_payload("wamid.once"))

    assert first.status_code == 200
    assert first.json()["messages_queued"] == 1
    assert second.status_code == 200
    assert second.json()["messages_queued"] == 0
    assert store.is_message_processed("wamid.once") is True


def test_whatsapp_refuses_a_store_that_does_not_implement_dedup(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = _Sessions()
    client = TestClient(_channel(store).app)

    with caplog.at_level(logging.ERROR):
        response = client.post("/webhook", json=_payload("wamid.missing"))

    assert response.status_code == 500
    assert response.json()["detail"] == "Message deduplication is not available"
    assert store.get("5491112345678") is None
    logged = " ".join(caplog.messages)
    assert "_Sessions" in logged
    assert "does not implement message deduplication" in logged
    assert "5491112345678" not in logged
    assert "hola" not in logged
    assert "wamid.missing" not in logged

    again = client.post("/webhook", json=_payload("wamid.missing"))
    assert again.status_code == 500
    assert store.get("5491112345678") is None
