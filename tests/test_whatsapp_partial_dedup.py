"""A failed dedup write on a later message must not drop the earlier ones (#309).

One webhook delivery can carry several messages. Each ``wamid`` is recorded before its
background turn is queued. When a later record fails, the endpoint returns HTTP 500 so
Meta retries, and the turns already queued for the earlier messages still run. The retry
skips those as duplicates and delivers only the missing ones.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from chatflow_agent import MessageDedupNotSupportedError
from chatflow_agent.channels.whatsapp import WhatsAppChannel
from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines import BaseEngine
from chatflow_agent.core.engines.base import EngineTurnResult
from chatflow_agent.core.memory import BaseSessionStore, SessionStore, SQLiteSessionStore
from chatflow_agent.core.runner import Runner
from chatflow_agent.types import Message, Role

PHONE = "5491100000309"
SAFETY = 30.0


class _Engine(BaseEngine):
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
        text = next(m.content for m in reversed(history) if m.role == Role.USER) or ""
        self.calls.append(text)
        return EngineTurnResult(text=f"re:{text}")


class _FailOnceStore(SessionStore):
    """Real in-memory dedup that raises once for one chosen ``wamid``."""

    def __init__(self, fail_on: str, error: Callable[[], Exception]) -> None:
        super().__init__()
        self._fail_on: str | None = fail_on
        self._error = error

    def record_processed_message(self, message_id: str) -> bool:
        if message_id == self._fail_on:
            self._fail_on = None
            raise self._error()
        return super().record_processed_message(message_id)


def _channel(store: BaseSessionStore, engine: _Engine) -> WhatsAppChannel:
    channel = WhatsAppChannel(verify_token="fixture-token", verify_signature=False)
    channel.attach(Runner(Agent(name="Bot", instructions="Test"), session_store=store, engine=engine))
    return channel


def _texts(count: int) -> list[str]:
    return [f"message-{i}" for i in range(count)]


def _wamid(i: int) -> str:
    return f"wamid.delivery.{i}"


def _payload(count: int) -> dict[str, Any]:
    messages = [
        {"id": _wamid(i), "from": PHONE, "type": "text", "text": {"body": text}}
        for i, text in enumerate(_texts(count))
    ]
    return {
        "object": "whatsapp_business_account",
        "entry": [{"changes": [{"value": {"messages": messages}}]}],
    }


def _assert_nothing_private_logged(caplog: pytest.LogCaptureFixture, count: int) -> None:
    logged = " ".join(caplog.messages)
    assert PHONE not in logged
    for i, text in enumerate(_texts(count)):
        assert text not in logged
        assert _wamid(i) not in logged


_ERRORS: dict[str, tuple[Callable[[], Exception], str]] = {
    "dedup-not-supported": (
        lambda: MessageDedupNotSupportedError("store does not implement message deduplication"),
        "Message deduplication is not available",
    ),
    "store-error": (lambda: RuntimeError("store exploded"), "Message deduplication failed"),
    "sqlite-locked": (
        lambda: sqlite3.OperationalError("database is locked"),
        "Message deduplication failed",
    ),
}


@pytest.mark.parametrize("error_kind", sorted(_ERRORS))
@pytest.mark.parametrize(
    ("count", "failing"),
    [(2, 1), (3, 1), (3, 2)],
    ids=["2-messages-fail-last", "3-messages-fail-second", "3-messages-fail-last"],
)
def test_earlier_messages_run_once_and_the_retry_delivers_only_the_rest(
    caplog: pytest.LogCaptureFixture, count: int, failing: int, error_kind: str
) -> None:
    error, detail = _ERRORS[error_kind]
    engine = _Engine()
    store = _FailOnceStore(fail_on=_wamid(failing), error=error)
    client = TestClient(_channel(store, engine).app)
    texts = _texts(count)

    with caplog.at_level(logging.INFO):
        first = client.post("/webhook", json=_payload(count))

    assert first.status_code == 500, "Meta must retry the delivery"
    assert engine.calls == texts[:failing], "messages recorded before the failure still run"
    assert first.json() == {"detail": detail, "messages_queued": failing}
    assert not store.is_message_processed(_wamid(failing))
    _assert_nothing_private_logged(caplog, count)

    retry = client.post("/webhook", json=_payload(count))

    assert retry.status_code == 200
    assert retry.json()["messages_queued"] == count - failing
    assert engine.calls == texts, "every message is processed exactly once"

    again = client.post("/webhook", json=_payload(count))

    assert again.status_code == 200
    assert again.json()["messages_queued"] == 0
    assert engine.calls == texts


def test_failure_on_the_first_message_queues_nothing() -> None:
    engine = _Engine()
    store = _FailOnceStore(fail_on=_wamid(0), error=lambda: RuntimeError("store exploded"))
    client = TestClient(_channel(store, engine).app)

    first = client.post("/webhook", json=_payload(2))

    assert first.status_code == 500
    assert first.json() == {"detail": "Message deduplication failed", "messages_queued": 0}
    assert engine.calls == []

    retry = client.post("/webhook", json=_payload(2))

    assert retry.status_code == 200
    assert engine.calls == _texts(2)


def test_store_error_log_names_the_store_and_the_error_class(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = _FailOnceStore(fail_on=_wamid(1), error=lambda: RuntimeError(f"secret {PHONE}"))
    client = TestClient(_channel(store, _Engine()).app)

    with caplog.at_level(logging.ERROR):
        response = client.post("/webhook", json=_payload(2))

    assert response.status_code == 500
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    message = errors[0].getMessage()
    assert "_FailOnceStore" in message
    assert "RuntimeError" in message
    assert "secret" not in message
    assert errors[0].exc_info is None, "no traceback: it could carry the store's error text"
    _assert_nothing_private_logged(caplog, 2)


# Real SQLite locks -------------------------------------------------------------------


def _lock_while_recording(
    store: SQLiteSessionStore, wamid: str, lock: Callable[[], Any]
) -> list[str]:
    """Hold an external write lock while ``store`` records ``wamid`` for the first time."""
    real = store.record_processed_message
    seen: list[str] = []

    def spy(message_id: str) -> bool:
        seen.append(message_id)
        if message_id == wamid and seen.count(wamid) == 1:
            with lock():
                return real(message_id)
        return real(message_id)

    store.record_processed_message = spy  # type: ignore[method-assign]
    return seen


class _MemoryWriter:
    """A second connection to a ``:memory:`` store's shared cache holding a write lock."""

    def __init__(self, store: SQLiteSessionStore) -> None:
        self._conn = sqlite3.connect(store._conn_path, uri=True, check_same_thread=False)

    def __enter__(self) -> _MemoryWriter:
        self._conn.execute("BEGIN IMMEDIATE")
        self._conn.execute(
            "INSERT INTO chatflow_processed_messages (message_id) VALUES ('external-writer')"
        )
        return self

    def __exit__(self, *exc: object) -> None:
        self._conn.rollback()
        self._conn.close()


class _FileWriter:
    """Another process-like connection holding ``BEGIN IMMEDIATE`` on a database file."""

    def __init__(self, db: Path) -> None:
        self._db = db
        self._release = threading.Event()
        self._taken = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        conn = sqlite3.connect(self._db, check_same_thread=False)
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "INSERT INTO chatflow_processed_messages (message_id) VALUES ('external-writer')"
        )
        self._taken.set()
        self._release.wait(SAFETY)
        conn.rollback()
        conn.close()

    def __enter__(self) -> _FileWriter:
        self._thread.start()
        assert self._taken.wait(5)
        return self

    def __exit__(self, *exc: object) -> None:
        self._release.set()
        self._thread.join(SAFETY)


@pytest.fixture
def memory_store() -> Iterator[SQLiteSessionStore]:
    with SQLiteSessionStore(":memory:") as store:
        yield store


@pytest.fixture
def file_store(tmp_path: Path) -> Iterator[tuple[SQLiteSessionStore, Path]]:
    db = tmp_path / "wa.db"
    with SQLiteSessionStore(db) as store:
        yield store, db


def _assert_partial_delivery_recovers(store: SQLiteSessionStore, engine: _Engine) -> None:
    client = TestClient(_channel(store, engine).app)
    texts = _texts(3)

    first = client.post("/webhook", json=_payload(3))

    assert first.status_code == 500
    assert first.json() == {"detail": "Message deduplication failed", "messages_queued": 1}
    assert engine.calls == texts[:1]
    assert store.is_message_processed(_wamid(0))
    assert not store.is_message_processed(_wamid(1))
    assert not store.is_message_processed(_wamid(2))

    retry = client.post("/webhook", json=_payload(3))

    assert retry.status_code == 200
    assert retry.json()["messages_queued"] == 2
    assert engine.calls == texts


def test_memory_sqlite_store_locked_on_the_second_message(
    memory_store: SQLiteSessionStore,
) -> None:
    engine = _Engine()
    seen = _lock_while_recording(memory_store, _wamid(1), lambda: _MemoryWriter(memory_store))

    _assert_partial_delivery_recovers(memory_store, engine)

    assert seen == [_wamid(0), _wamid(1), _wamid(0), _wamid(1), _wamid(2)]


def test_file_sqlite_store_locked_past_busy_timeout_on_the_second_message(
    file_store: tuple[SQLiteSessionStore, Path],
) -> None:
    """The second record waits for busy_timeout (10 s) and fails with a real lock."""
    store, db = file_store
    engine = _Engine()
    seen = _lock_while_recording(store, _wamid(1), lambda: _FileWriter(db))

    _assert_partial_delivery_recovers(store, engine)

    assert seen == [_wamid(0), _wamid(1), _wamid(0), _wamid(1), _wamid(2)]
