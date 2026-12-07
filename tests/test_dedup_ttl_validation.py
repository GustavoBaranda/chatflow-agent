"""dedup_ttl_hours fails fast on both session stores (#215)."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest

from chatflow_agent.core.memory import (
    DEFAULT_DEDUP_TTL_HOURS,
    SessionStore,
    SQLiteSessionStore,
)
from chatflow_agent.exceptions import ConfigurationError

_INVALID: list[object] = [
    True,
    False,
    "48",
    None,
    0,
    0.0,
    -1,
    -0.5,
    float("nan"),
    float("inf"),
    float("-inf"),
    1_000_000.0001,
    1_000_001,
    2_000_000,
]

_VALID: list[int | float] = [
    1,
    0.001,
    24,
    876000,
    999_999.999,
    1_000_000,
    1_000_000.0,
]


def _expected_message(value: object) -> str:
    return (
        "dedup_ttl_hours must be a finite number of hours in the range "
        f"(0, 1000000] (not a bool), got {value!r}."
    )


def _memory(hours: object) -> SessionStore:
    return SessionStore(dedup_ttl_hours=hours)  # type: ignore[arg-type]


def _sqlite_memory(hours: object) -> SQLiteSessionStore:
    return SQLiteSessionStore(":memory:", dedup_ttl_hours=hours)  # type: ignore[arg-type]


@pytest.mark.parametrize("hours", _INVALID)
@pytest.mark.parametrize(
    "opener",
    [
        pytest.param(_memory, id="memory"),
        pytest.param(_sqlite_memory, id="sqlite-memory"),
    ],
)
def test_invalid_dedup_ttl_hours_raises_configuration_error(
    hours: object, opener: Callable[[object], SessionStore | SQLiteSessionStore]
) -> None:
    expected = _expected_message(hours)
    with pytest.raises(ConfigurationError, match=f"^{re.escape(expected)}$"):
        opener(hours)


def test_invalid_dedup_ttl_does_not_create_a_sqlite_file(tmp_path: Path) -> None:
    db = tmp_path / "rejected.db"
    with pytest.raises(ConfigurationError, match="dedup_ttl_hours"):
        SQLiteSessionStore(db, dedup_ttl_hours=0)
    assert not db.exists()


@pytest.mark.parametrize("hours", _VALID)
def test_valid_dedup_ttl_hours_is_stored_unchanged(hours: int | float) -> None:
    memory = SessionStore(dedup_ttl_hours=hours)
    assert memory.dedup_ttl_hours == hours
    assert type(memory.dedup_ttl_hours) is type(hours)
    assert memory.record_processed_message("wamid.1") is True
    assert memory.record_processed_message("wamid.1") is False

    sqlite = SQLiteSessionStore(":memory:", dedup_ttl_hours=hours)
    try:
        assert sqlite.dedup_ttl_hours == hours
        assert type(sqlite.dedup_ttl_hours) is type(hours)
        assert sqlite.record_processed_message("wamid.1") is True
        assert sqlite.record_processed_message("wamid.1") is False
        assert sqlite.is_message_processed("wamid.1") is True
    finally:
        sqlite.close()


def test_default_dedup_ttl_hours_stays_192() -> None:
    memory = SessionStore()
    assert memory.dedup_ttl_hours == DEFAULT_DEDUP_TTL_HOURS == 192
    sqlite = SQLiteSessionStore(":memory:")
    try:
        assert sqlite.dedup_ttl_hours == 192
        assert type(sqlite.dedup_ttl_hours) is int
    finally:
        sqlite.close()


def test_sqlite_million_hour_ttl_renews_1900_and_keeps_1950(tmp_path: Path) -> None:
    """A 1_000_000 hour TTL still dedups, and only rows older than that TTL expire."""
    db = tmp_path / "dedup.db"
    store = SQLiteSessionStore(db, dedup_ttl_hours=1_000_000)
    try:
        assert store.dedup_ttl_hours == 1_000_000
        assert store.record_processed_message("ancient") is True
        assert store.record_processed_message("also-ancient") is True
        assert store.record_processed_message("mid") is True
        assert store.record_processed_message("mid") is False

        conn = sqlite3.connect(db)
        conn.execute(
            "UPDATE chatflow_processed_messages SET processed_at = ? WHERE message_id = ?",
            ("1900-01-01 00:00:00", "ancient"),
        )
        conn.execute(
            "UPDATE chatflow_processed_messages SET processed_at = ? WHERE message_id = ?",
            ("1900-06-01 00:00:00", "also-ancient"),
        )
        conn.execute(
            "UPDATE chatflow_processed_messages SET processed_at = ? WHERE message_id = ?",
            ("1950-06-01 00:00:00", "mid"),
        )
        conn.commit()
        conn.close()

        assert store.is_message_processed("ancient") is False
        assert store.is_message_processed("mid") is True
        assert store.record_processed_message("mid") is False
        assert store.record_processed_message("ancient") is True

        conn = sqlite3.connect(db)
        ids = {row[0] for row in conn.execute("SELECT message_id FROM chatflow_processed_messages")}
        conn.close()
        assert ids == {"ancient", "mid"}
    finally:
        store.close()
