"""SQLite failures of the session store raise SessionStorageError (#322).

The errors stay instances of the original ``sqlite3`` class. Locked databases are real locks
held by a second connection; ``short_busy_timeout`` only shortens the wait.
"""

import pickle
import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

import chatflow_agent
from chatflow_agent import Agent, ChatFlowError, Runner, SessionStorageError, SQLiteSessionStore
from chatflow_agent.core._storage_errors import _CONVERSIONS, storage_errors
from chatflow_agent.testing import ScriptedEngine, reply

AGENT = Agent(name="Bot", instructions="Test")


@pytest.fixture
def short_busy_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    connect = sqlite3.connect

    class Connection(sqlite3.Connection):
        def execute(self, sql: str, *args: Any) -> sqlite3.Cursor:
            return super().execute(sql.replace("busy_timeout = 10000", "busy_timeout = 20"), *args)

    monkeypatch.setattr(
        sqlite3, "connect", lambda *args, **kwargs: connect(*args, **{"factory": Connection, **kwargs})
    )


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "sessions.db"


@pytest.fixture(params=["file", "memory"])
def store(request: pytest.FixtureRequest, db: Path) -> Iterator[SQLiteSessionStore]:
    with SQLiteSessionStore(db if request.param == "file" else ":memory:") as sqlite_store:
        sqlite_store.get_or_create("s", AGENT)
        yield sqlite_store


@pytest.fixture
def locked_store(db: Path, short_busy_timeout: None) -> Iterator[SQLiteSessionStore]:
    with SQLiteSessionStore(db) as sqlite_store:
        sqlite_store.get_or_create("s", AGENT)
        other = sqlite3.connect(db, isolation_level=None)
        other.execute("BEGIN IMMEDIATE")
        try:
            yield sqlite_store
        finally:
            other.execute("ROLLBACK")
            other.close()


def assert_storage_error(err: BaseException, original: type[sqlite3.Error], text: str) -> None:
    assert isinstance(err, SessionStorageError)
    assert isinstance(err, ChatFlowError)
    assert isinstance(err, original), "handlers of the sqlite3 class must keep working"
    assert text in str(err)
    assert type(err.__cause__) is original
    assert str(err) == str(err.__cause__)
    code = getattr(err.__cause__, "sqlite_errorcode", None)  # Python 3.11+
    assert getattr(err, "sqlite_errorcode", None) == code


def test_public_export() -> None:
    assert "SessionStorageError" in chatflow_agent.__all__
    assert issubclass(SessionStorageError, ChatFlowError)


def test_opening_a_corrupted_file(db: Path) -> None:
    db.write_bytes(b"not a database" * 200)
    with pytest.raises(SessionStorageError) as raised:
        SQLiteSessionStore(db)
    assert_storage_error(raised.value, sqlite3.DatabaseError, "not a database")
    assert not isinstance(raised.value, sqlite3.OperationalError)
    db.unlink()  # on Windows this fails if the connection is still open


def test_opening_a_path_that_is_a_directory(tmp_path: Path) -> None:
    with pytest.raises(SessionStorageError) as raised:
        SQLiteSessionStore(tmp_path)
    assert_storage_error(raised.value, sqlite3.OperationalError, "unable to open")


@pytest.mark.parametrize(
    "call",
    [
        lambda store: store.get_or_create("new", AGENT),
        lambda store: store.record_processed_message("m1"),
        lambda store: store.delete("s"),
        lambda store: store.clear(),
    ],
    ids=["get_or_create", "record_processed_message", "delete", "clear"],
)
def test_writing_to_a_locked_database(
    locked_store: SQLiteSessionStore, call: Callable[[SQLiteSessionStore], Any]
) -> None:
    with pytest.raises(SessionStorageError) as raised:
        call(locked_store)
    assert_storage_error(raised.value, sqlite3.OperationalError, "database is locked")


@pytest.mark.parametrize(
    "call",
    [
        lambda store: store.get("s"),
        lambda store: store.get_or_create("s", AGENT),
        lambda store: store.list_sessions(),
    ],
    ids=["get", "get_or_create", "list_sessions"],
)
def test_reading_with_a_missing_table(
    store: SQLiteSessionStore, call: Callable[[SQLiteSessionStore], Any]
) -> None:
    with store._connection() as conn:
        conn.execute("DROP TABLE chatflow_messages")
        conn.execute("DROP TABLE chatflow_sessions")
    with pytest.raises(SessionStorageError) as raised:
        call(store)
    assert_storage_error(raised.value, sqlite3.OperationalError, "no such table")


@pytest.mark.asyncio
async def test_a_turn_whose_commit_fails_is_rolled_back(
    store: SQLiteSessionStore,
) -> None:
    runner = Runner(AGENT, session_store=store, engine=ScriptedEngine([reply("one"), reply("two")]))
    await runner.run_async("s", "first")
    with store._connection() as conn:
        conn.execute(
            "CREATE TRIGGER fail BEFORE INSERT ON chatflow_messages "
            "BEGIN SELECT RAISE(ABORT, 'write refused'); END"
        )
    with pytest.raises(SessionStorageError) as raised:
        await runner.run_async("s", "second")
    assert_storage_error(raised.value, sqlite3.IntegrityError, "write refused")
    session = store.get("s")
    assert session is not None
    assert [m.content for m in session.history] == ["first", "one"]


@pytest.mark.asyncio
async def test_a_turn_on_a_locked_database(locked_store: SQLiteSessionStore) -> None:
    runner = Runner(AGENT, session_store=locked_store, engine=ScriptedEngine([reply("hi")]))
    with pytest.raises(sqlite3.OperationalError) as raised:  # the handler used before 0.6.0
        await runner.run_async("s", "hello")
    assert_storage_error(raised.value, sqlite3.OperationalError, "database is locked")


@pytest.mark.parametrize("method", ["get", "get_or_create"])
def test_an_sqlite_error_of_the_resolver_is_not_converted(
    store: SQLiteSessionStore, method: str
) -> None:
    error = sqlite3.OperationalError("from the application's own database")

    def resolver(name: str) -> Agent | None:
        raise error

    with pytest.raises(sqlite3.OperationalError) as raised:
        if method == "get":
            store.get("s", agent_resolver=resolver)
        else:
            store.get_or_create("s", AGENT, agent_resolver=resolver)
    assert raised.value is error


@pytest.mark.parametrize(
    "original",
    [
        sqlite3.OperationalError,
        sqlite3.IntegrityError,
        sqlite3.ProgrammingError,
        sqlite3.DataError,
        sqlite3.InternalError,
        sqlite3.NotSupportedError,
        sqlite3.DatabaseError,
        sqlite3.InterfaceError,
        sqlite3.Error,
    ],
)
def test_every_sqlite3_class_is_kept_and_can_be_pickled(original: type[sqlite3.Error]) -> None:
    with pytest.raises(SessionStorageError) as raised:
        with storage_errors():
            raise original("failed")
    assert_storage_error(raised.value, original, "failed")
    copy = pickle.loads(pickle.dumps(raised.value))
    assert type(copy) is type(raised.value)
    assert copy.args == ("failed",)
    kept = {old for old, _ in _CONVERSIONS if isinstance(raised.value, old)}
    assert kept == {old for old, _ in _CONVERSIONS if issubclass(original, old)}


def test_nested_blocks_convert_once_and_other_errors_pass() -> None:
    with pytest.raises(SessionStorageError) as raised:
        with storage_errors(), storage_errors():
            raise sqlite3.OperationalError("failed")
    assert type(raised.value.__cause__) is sqlite3.OperationalError
    with pytest.raises(KeyError):
        with storage_errors():
            raise KeyError("x")
