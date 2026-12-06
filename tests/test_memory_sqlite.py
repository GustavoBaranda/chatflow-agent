"""Tests for chatflow-agent persistent SQLiteSessionStore."""

import sqlite3
import threading
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from chatflow_agent import (
    BaseSessionContext,
    BaseSessionStore,
    Runner,
    SQLiteSessionContext,
    SQLiteSessionStore,
)
from chatflow_agent.core import memory
from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines import EngineTurnResult, GeminiEngine
from chatflow_agent.exceptions import JsonCodecError
from chatflow_agent.memory import SQLiteSessionStore as SQLiteStoreFromMemory
from chatflow_agent.types import Handoff, Message, Role, ToolCall


class MockEngine(GeminiEngine):
    """Mock engine that simulates turn evaluations deterministically."""

    def __init__(self, turns_sequence: list[EngineTurnResult]) -> None:
        super().__init__()
        self.turns = list(turns_sequence)

    async def generate_turn_async(
        self,
        agent: Agent,
        history: list[Message],
    ) -> EngineTurnResult:
        if not self.turns:
            return EngineTurnResult(text="No more turns queued.")
        return self.turns.pop(0)


@pytest.fixture
def test_agents() -> tuple[Agent, Agent]:
    billing = Agent(name="Billing", instructions="You handle invoices and billing inquiries.")
    triage = Agent(
        name="Triage", instructions="You route users to specialists.", handoffs=[billing]
    )
    return triage, billing


def test_sqlite_convenience_imports() -> None:
    assert SQLiteSessionStore is SQLiteStoreFromMemory
    assert issubclass(SQLiteSessionStore, BaseSessionStore)
    assert issubclass(SQLiteSessionContext, BaseSessionContext)


def test_sqlite_context_initialization(tmp_path: Path, test_agents: tuple[Agent, Agent]) -> None:
    triage, _ = test_agents
    db_path = tmp_path / "sessions.db"
    store = SQLiteSessionStore(db_path=db_path, default_max_turns=5)

    ctx = store.get_or_create(
        session_id="user_123", default_agent=triage, metadata={"channel": "whatsapp"}
    )

    assert ctx.session_id == "user_123"
    assert ctx.active_agent.name == "Triage"
    assert len(ctx.history) == 0
    assert ctx.metadata == {"channel": "whatsapp"}
    assert "user_123" in store.list_sessions()


def test_sqlite_messages_persistence_and_reload(
    tmp_path: Path, test_agents: tuple[Agent, Agent]
) -> None:
    triage, _ = test_agents
    db_path = tmp_path / "sessions.db"

    # Store instance 1: create session and add messages
    store1 = SQLiteSessionStore(db_path=db_path)
    session1 = store1.get_or_create("user_456", default_agent=triage)
    session1.add_message(Message(role=Role.USER, content="Hello from WhatsApp"))
    session1.add_message(Message(role=Role.MODEL, content="Welcome, how can I help?"))

    assert len(session1.history) == 2

    # Store instance 2 (simulating application restart): re-read from sqlite db
    store2 = SQLiteSessionStore(db_path=db_path)
    assert "user_456" in store2.list_sessions()

    session2 = store2.get_or_create("user_456", default_agent=triage)
    assert len(session2.history) == 2
    assert session2.history[0].role == Role.USER
    assert session2.history[0].content == "Hello from WhatsApp"
    assert session2.history[1].role == Role.MODEL
    assert session2.history[1].content == "Welcome, how can I help?"


def test_sqlite_sliding_window_pruning(tmp_path: Path, test_agents: tuple[Agent, Agent]) -> None:
    triage, _ = test_agents
    db_path = tmp_path / "sessions.db"
    store = SQLiteSessionStore(db_path=db_path, default_max_turns=2)  # max 2 turns = max 4 messages

    ctx = store.get_or_create("user_prune", default_agent=triage)
    for i in range(6):
        role = Role.USER if i % 2 == 0 else Role.MODEL
        ctx.add_message(Message(role=role, content=f"Message {i}"))

    # In-memory history is pruned to 4
    assert len(ctx.history) == 4
    assert ctx.history[0].content == "Message 2"
    assert ctx.history[-1].content == "Message 5"

    # Reload from disk in a fresh store: verify SQLite table is also pruned
    reloaded_store = SQLiteSessionStore(db_path=db_path, default_max_turns=2)
    reloaded_ctx = reloaded_store.get_or_create("user_prune", default_agent=triage)
    assert len(reloaded_ctx.history) == 4
    assert reloaded_ctx.history[0].content == "Message 2"
    assert reloaded_ctx.history[-1].content == "Message 5"


def test_sqlite_active_agent_switch_persistence(
    tmp_path: Path, test_agents: tuple[Agent, Agent]
) -> None:
    triage, billing = test_agents
    db_path = tmp_path / "sessions.db"

    # Store 1: switch active agent to Billing
    store1 = SQLiteSessionStore(db_path=db_path)
    ctx1 = store1.get_or_create("user_handoff", default_agent=triage)
    assert ctx1.active_agent.name == "Triage"

    ctx1.set_active_agent(billing)
    assert ctx1.active_agent.name == "Billing"

    # Store 2: configure resolver and reload
    store2 = SQLiteSessionStore(db_path=db_path)
    agents_map = {"Triage": triage, "Billing": billing}
    store2.set_agent_resolver(lambda name: agents_map.get(name))

    ctx2 = store2.get_or_create("user_handoff", default_agent=triage)
    assert ctx2.active_agent.name == "Billing"


def test_sqlite_handoff_state_is_unchanged_when_context_cannot_be_serialized(
    tmp_path: Path, test_agents: tuple[Agent, Agent]
) -> None:
    triage, billing = test_agents
    db_path = tmp_path / "invalid_handoff_context.db"
    store = SQLiteSessionStore(db_path=db_path)
    session = store.get_or_create(
        "user_invalid_context",
        default_agent=triage,
        metadata={"customer_tier": "standard"},
    )

    with pytest.raises(JsonCodecError):
        session.set_active_agent(billing, {"invalid": object()})

    assert session.active_agent.name == "Triage"
    assert session.metadata == {"customer_tier": "standard"}

    reloaded_store = SQLiteSessionStore(db_path=db_path)
    reloaded_store.set_agent_resolver(lambda name: {"Triage": triage, "Billing": billing}.get(name))
    reloaded_session = reloaded_store.get_or_create("user_invalid_context", default_agent=triage)
    assert reloaded_session.active_agent.name == "Triage"
    assert reloaded_session.metadata == {"customer_tier": "standard"}


def test_sqlite_metadata_update_rejects_unserializable_values_without_changing_state(
    tmp_path: Path, test_agents: tuple[Agent, Agent]
) -> None:
    triage, _ = test_agents
    db_path = tmp_path / "metadata.db"
    session = SQLiteSessionStore(db_path).get_or_create(
        "session", triage, metadata={"customer_tier": "standard"}
    )

    with pytest.raises(JsonCodecError):
        session.update_metadata({"customer_tier": "VIP", "invalid": object()})

    assert session.metadata == {"customer_tier": "standard"}
    assert session.active_agent is triage
    restored = SQLiteSessionStore(db_path).get("session")
    assert restored is not None
    assert restored.metadata == session.metadata
    assert restored.active_agent.name == triage.name


@pytest.mark.parametrize("failure", ["statement", "commit"])
def test_sqlite_metadata_update_preserves_state_when_persistence_fails(
    tmp_path: Path,
    test_agents: tuple[Agent, Agent],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    triage, _ = test_agents
    db_path = tmp_path / "metadata.db"
    session = SQLiteSessionStore(db_path).get_or_create(
        "session", triage, metadata={"customer_tier": "standard"}
    )
    connect = memory._get_sqlite_connection

    def authorize(
        action: int,
        operation: str | None,
        _column: str | None,
        _database: str | None,
        _source: str | None,
    ) -> int:
        denied = (
            failure == "statement"
            and action == sqlite3.SQLITE_UPDATE
            and operation == "chatflow_sessions"
        ) or (
            failure == "commit" and action == sqlite3.SQLITE_TRANSACTION and operation == "COMMIT"
        )
        return sqlite3.SQLITE_DENY if denied else sqlite3.SQLITE_OK

    @contextmanager
    def failing_connection(path: str) -> Generator[sqlite3.Connection, None, None]:
        with connect(path) as conn:
            conn.set_authorizer(authorize)
            yield conn

    with monkeypatch.context() as patch:
        patch.setattr(memory, "_get_sqlite_connection", failing_connection)
        with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
            session.update_metadata({"customer_tier": "VIP", "invoice_id": "INV-101"})

    assert session.metadata == {"customer_tier": "standard"}
    assert session.active_agent is triage
    restored = SQLiteSessionStore(db_path).get("session")
    assert restored is not None
    assert restored.metadata == session.metadata
    assert restored.active_agent.name == triage.name


@pytest.mark.asyncio
async def test_sqlite_handoff_context_updates_reach_tools_and_survive_restart(
    tmp_path: Path, test_agents: tuple[Agent, Agent]
) -> None:
    triage, billing = test_agents
    db_path = tmp_path / "handoff_context.db"
    store1 = SQLiteSessionStore(db_path=db_path)
    observed_context: dict[str, str] = {}
    # The running turn buffers handoff metadata until commit_turn(). A fresh
    # get_or_create() mid-turn reloads the previous commit and would not see it.
    turn_contexts: list[Any] = []
    original_get_or_create = store1.get_or_create

    def watching_get_or_create(*args: Any, **kwargs: Any) -> Any:
        context = original_get_or_create(*args, **kwargs)
        turn_contexts.append(context)
        return context

    store1.get_or_create = watching_get_or_create  # type: ignore[method-assign]

    @triage.tool
    def transfer_with_context() -> Handoff:
        return Handoff(
            target_agent_name="Billing",
            context_updates={"customer_tier": "VIP", "invoice_id": "INV-101"},
        )

    @billing.tool
    def get_customer_context() -> dict[str, str]:
        session = turn_contexts[-1]
        context = {
            "customer_id": session.metadata["customer_id"],
            "customer_tier": session.metadata["customer_tier"],
            "invoice_id": session.metadata["invoice_id"],
        }
        observed_context.update(context)
        return context

    mock_engine = MockEngine(
        [
            EngineTurnResult(
                tool_calls=[ToolCall(id="call_handoff", name="transfer_with_context", args={})]
            ),
            EngineTurnResult(
                tool_calls=[ToolCall(id="call_context", name="get_customer_context", args={})]
            ),
            EngineTurnResult(text="Billing context received."),
        ]
    )
    runner1 = Runner(starting_agent=triage, session_store=store1, engine=mock_engine)

    response = await runner1.run_async(
        session_id="customer_101",
        user_message="Please review invoice INV-101.",
        metadata={"customer_id": "C-1", "customer_tier": "standard"},
    )

    expected_context = {
        "customer_id": "C-1",
        "customer_tier": "VIP",
        "invoice_id": "INV-101",
    }
    assert response.active_agent_name == "Billing"
    assert observed_context == expected_context

    store2 = SQLiteSessionStore(db_path=db_path)
    runner2 = Runner(
        starting_agent=triage,
        session_store=store2,
        engine=MockEngine([EngineTurnResult(text="Restored session.")]),
    )
    restored_session = runner2.get_session("customer_101")

    assert restored_session is not None
    assert restored_session.active_agent.name == "Billing"
    assert restored_session.metadata == expected_context


def test_sqlite_delete_and_clear_history(tmp_path: Path, test_agents: tuple[Agent, Agent]) -> None:
    triage, _ = test_agents
    db_path = tmp_path / "sessions.db"
    store = SQLiteSessionStore(db_path=db_path)

    ctx = store.get_or_create("user_del", default_agent=triage)
    ctx.add_message(Message(role=Role.USER, content="To be deleted"))
    assert len(ctx.history) == 1

    # Clear history only
    ctx.clear_history()
    assert len(ctx.history) == 0

    reloaded = store.get("user_del")
    assert reloaded is not None
    assert len(reloaded.history) == 0

    # Delete entire session
    assert store.delete("user_del") is True
    assert store.get("user_del") is None
    assert "user_del" not in store.list_sessions()
    assert store.delete("non_existent") is False


@pytest.mark.asyncio
async def test_sqlite_runner_survives_reboot(
    tmp_path: Path, test_agents: tuple[Agent, Agent]
) -> None:
    triage, billing = test_agents
    db_path = tmp_path / "runner_sessions.db"

    # Server Instance 1: Runner runs turn with handoff to Billing
    mock_engine1 = MockEngine(
        [
            EngineTurnResult(
                tool_calls=[
                    ToolCall(
                        id="call_h1",
                        name="transfer_to_billing",
                        args={"reason": "Customer invoice query"},
                    )
                ]
            ),
            EngineTurnResult(text="Hello, I am Billing. What invoice do you need?"),
        ]
    )
    store1 = SQLiteSessionStore(db_path=db_path)
    runner1 = Runner(starting_agent=triage, session_store=store1, engine=mock_engine1)

    res1 = await runner1.run_async(session_id="customer_99", user_message="I need an invoice")
    assert res1.active_agent_name == "Billing"
    assert res1.content == "Hello, I am Billing. What invoice do you need?"

    # Server Instance 2 (Simulated reboot with fresh Runner pointing to same DB)
    mock_engine2 = MockEngine(
        [
            EngineTurnResult(text="Here is invoice #12345 for $500."),
        ]
    )
    store2 = SQLiteSessionStore(db_path=db_path)
    runner2 = Runner(starting_agent=triage, session_store=store2, engine=mock_engine2)

    res2 = await runner2.run_async(session_id="customer_99", user_message="Invoice for May")
    # Verified: Runner 2 immediately routed to Billing without defaulting back to Triage!
    assert res2.active_agent_name == "Billing"
    assert res2.content == "Here is invoice #12345 for $500."

    session = runner2.get_session("customer_99")
    assert session is not None
    assert session.active_agent.name == "Billing"


def test_sqlite_pragmas_and_version(tmp_path: Path) -> None:
    """Verify SQLite WAL journal mode, busy_timeout, synchronous normal, and user_version."""
    import sqlite3

    from chatflow_agent.core.memory import _get_sqlite_connection

    db_path = tmp_path / "pragmas.db"
    _ = SQLiteSessionStore(db_path=db_path)

    # Verify persistent DB-level pragmas with a raw connection
    raw_conn = sqlite3.connect(str(db_path))
    user_version = raw_conn.execute("PRAGMA user_version").fetchone()[0]
    assert user_version == 1, f"Expected user_version=1, got {user_version}"
    journal_mode = raw_conn.execute("PRAGMA journal_mode").fetchone()[0].lower()
    assert journal_mode == "wal", f"Expected journal_mode=wal, got {journal_mode}"
    raw_conn.close()

    # Verify connection-level pragmas set by _get_sqlite_connection
    with _get_sqlite_connection(str(db_path)) as conn:
        busy_timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        assert busy_timeout == 10000, f"Expected busy_timeout=10000, got {busy_timeout}"
        sync_mode = conn.execute("PRAGMA synchronous").fetchone()[0]
        assert sync_mode == 1, f"Expected synchronous=NORMAL (1), got {sync_mode}"


def test_sqlite_deduplication_by_wamid_with_ttl(tmp_path: Path) -> None:
    """Verify SQLite deduplication of message IDs and TTL purge."""
    db_path = tmp_path / "dedup.db"
    store = SQLiteSessionStore(db_path=db_path, dedup_ttl_hours=1)

    assert store.is_message_processed("wamid_abc") is False
    assert store.record_processed_message("wamid_abc") is True
    assert store.is_message_processed("wamid_abc") is True

    # Duplicate call should return False
    assert store.record_processed_message("wamid_abc") is False

    # Another distinct wamid
    assert store.record_processed_message("wamid_def") is True
    assert store.is_message_processed("wamid_def") is True


def test_sqlite_atomic_message_and_agent_update(
    tmp_path: Path, test_agents: tuple[Agent, Agent]
) -> None:
    """Verify active_agent_name is updated atomically when messages are appended."""
    triage, billing = test_agents
    db_path = tmp_path / "atomic.db"
    store = SQLiteSessionStore(db_path=db_path)

    ctx = store.get_or_create("session_atomic", default_agent=triage)
    assert ctx.active_agent.name == "Triage"

    # Switch agent in memory and append message
    ctx.set_active_agent(billing)
    ctx.add_message(Message(role=Role.USER, content="Hello Billing!"))

    # Reload fresh from disk
    store2 = SQLiteSessionStore(db_path=db_path)
    agents_map = {"Triage": triage, "Billing": billing}
    store2.set_agent_resolver(lambda name: agents_map.get(name))
    reloaded = store2.get_or_create("session_atomic", default_agent=triage)
    assert reloaded.active_agent.name == "Billing"


def test_sqlite_concurrency_writes_no_lock_error(
    tmp_path: Path, test_agents: tuple[Agent, Agent]
) -> None:
    """Verify concurrent writes across threads do not fail with database locked."""
    import concurrent.futures

    triage, _ = test_agents
    db_path = tmp_path / "concurrent.db"
    store = SQLiteSessionStore(db_path=db_path)

    def worker(worker_id: int) -> None:
        ctx = store.get_or_create(f"concurrent_session_{worker_id % 3}", default_agent=triage)
        for i in range(10):
            ctx.add_message(Message(role=Role.USER, content=f"Worker {worker_id} msg {i}"))

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(worker, wid) for wid in range(15)]
        for f in concurrent.futures.as_completed(futures):
            f.result()  # Should not raise sqlite3.OperationalError: database is locked


@pytest.mark.parametrize("limit", [0, -1, -10])
def test_sqlite_store_rejects_invalid_default_max_turns(tmp_path: Path, limit: int) -> None:
    db = tmp_path / "invalid.db"
    with pytest.raises(ValueError, match="default_max_turns"):
        SQLiteSessionStore(db, default_max_turns=limit)
    assert not db.exists()  # no database created


@pytest.mark.parametrize("limit", [0, -1, -10])
def test_sqlite_context_rejects_invalid_max_turns(tmp_path: Path, limit: int) -> None:
    agent = Agent(name="A", instructions="test")
    with pytest.raises(ValueError, match="max_turns"):
        SQLiteSessionContext("s", agent, db_path=str(tmp_path / "x.db"), max_turns=limit)


def test_sqlite_in_memory_get_or_create_and_messages(test_agents: tuple[Agent, Agent]) -> None:
    """In-memory stores must keep schema and sessions across operations."""
    triage, _ = test_agents
    store = SQLiteSessionStore(db_path=":memory:", default_max_turns=5)
    try:
        assert store.db_path == ":memory:"
        ctx = store.get_or_create("session_1", default_agent=triage, metadata={"channel": "test"})
        ctx.add_message(Message(role=Role.USER, content="hello memory"))
        ctx.add_message(Message(role=Role.MODEL, content="hi"))

        reloaded = store.get_or_create("session_1", default_agent=triage)
        assert len(reloaded.history) == 2
        assert reloaded.history[0].content == "hello memory"
        assert reloaded.metadata == {"channel": "test"}
        assert store.list_sessions() == ["session_1"]
        assert store.delete("session_1") is True
        assert store.list_sessions() == []
    finally:
        store.close()


def test_sqlite_in_memory_instance_isolation(test_agents: tuple[Agent, Agent]) -> None:
    """Independent :memory: stores must not share session state."""
    triage, _ = test_agents
    store1 = SQLiteSessionStore(db_path=":memory:")
    store2 = SQLiteSessionStore(db_path=":memory:")
    try:
        store1.get_or_create("shared_id", default_agent=triage)
        assert "shared_id" in store1.list_sessions()
        assert store2.list_sessions() == []
        store2.get_or_create("shared_id", default_agent=triage)
        store1.clear()
        assert store1.list_sessions() == []
        assert store2.list_sessions() == ["shared_id"]
    finally:
        store1.close()
        store2.close()


def test_sqlite_in_memory_pruning_and_dedup(test_agents: tuple[Agent, Agent]) -> None:
    """Pruning and deduplication must work for in-memory stores."""
    triage, _ = test_agents
    store = SQLiteSessionStore(db_path=":memory:", default_max_turns=2, dedup_ttl_hours=1)
    try:
        ctx = store.get_or_create("prune_mem", default_agent=triage)
        for i in range(6):
            role = Role.USER if i % 2 == 0 else Role.MODEL
            ctx.add_message(Message(role=role, content=f"Message {i}"))
        assert len(ctx.history) == 4

        assert store.record_processed_message("wamid_mem") is True
        assert store.is_message_processed("wamid_mem") is True
        assert store.record_processed_message("wamid_mem") is False
    finally:
        store.close()


def test_sqlite_in_memory_close_and_context_manager(test_agents: tuple[Agent, Agent]) -> None:
    """close() and context manager must release resources and reject later use."""
    triage, _ = test_agents
    store = SQLiteSessionStore(db_path=":memory:")
    store.get_or_create("before_close", default_agent=triage)
    store.close()
    with pytest.raises(RuntimeError, match="closed"):
        store.get_or_create("after_close", default_agent=triage)
    store.close()  # idempotent

    with SQLiteSessionStore(db_path=":memory:") as managed:
        managed.get_or_create("ctx_mgr", default_agent=triage)
        assert "ctx_mgr" in managed.list_sessions()
    with pytest.raises(RuntimeError, match="closed"):
        managed.list_sessions()


def test_sqlite_disk_close_still_works(tmp_path: Path, test_agents: tuple[Agent, Agent]) -> None:
    """Disk-backed stores keep WAL behavior and support explicit close()."""
    triage, _ = test_agents
    db_path = tmp_path / "disk_close.db"
    with SQLiteSessionStore(db_path=db_path) as store:
        store.get_or_create("disk_session", default_agent=triage)
        assert "disk_session" in store.list_sessions()
    with pytest.raises(RuntimeError, match="closed"):
        store.list_sessions()

    raw_conn = sqlite3.connect(str(db_path))
    try:
        journal_mode = raw_conn.execute("PRAGMA journal_mode").fetchone()[0].lower()
        assert journal_mode == "wal"
        row = raw_conn.execute(
            "SELECT session_id FROM chatflow_sessions WHERE session_id = ?",
            ("disk_session",),
        ).fetchone()
        assert row is not None
    finally:
        raw_conn.close()


def test_sqlite_in_memory_concurrent_distinct_sessions(test_agents: tuple[Agent, Agent]) -> None:
    """One :memory: store must accept concurrent writes across distinct sessions."""
    import concurrent.futures

    triage, _ = test_agents
    store = SQLiteSessionStore(db_path=":memory:")
    try:

        def worker(session_idx: int) -> None:
            ctx = store.get_or_create(f"mem_concurrent_{session_idx}", default_agent=triage)
            for i in range(5):
                ctx.add_message(Message(role=Role.USER, content=f"session {session_idx} msg {i}"))

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as executor:
            futures = [executor.submit(worker, idx) for idx in range(12)]
            for fut in concurrent.futures.as_completed(futures):
                fut.result()

        assert len(store.list_sessions()) == 12
        for idx in range(12):
            reloaded = store.get_or_create(f"mem_concurrent_{idx}", default_agent=triage)
            assert len(reloaded.history) == 5
    finally:
        store.close()


def test_sqlite_in_memory_context_fails_after_store_close(
    test_agents: tuple[Agent, Agent],
) -> None:
    """Contexts created before close() must fail clearly, not open a fresh empty DB."""
    triage, _ = test_agents
    store = SQLiteSessionStore(db_path=":memory:")
    ctx = store.get_or_create("kept_context", default_agent=triage)
    ctx.add_message(Message(role=Role.USER, content="before close"))
    store.close()

    with pytest.raises(RuntimeError, match="closed"):
        ctx.add_message(Message(role=Role.USER, content="after close"))
    with pytest.raises(RuntimeError, match="closed"):
        ctx.update_metadata({"x": 1})
    with pytest.raises(RuntimeError, match="closed"):
        ctx.clear_history()


@pytest.mark.asyncio
async def test_runner_turn_on_file_sqlite_coalesces_get_or_create_and_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, test_agents: tuple[Agent, Agent]
) -> None:
    """File-backed Runner turns load and start the turn journal in one connection (#174)."""
    triage, _ = test_agents
    db_path = tmp_path / "coalesced_turn.db"
    with SQLiteSessionStore(db_path=db_path) as store:
        engine = MockEngine(
            [
                EngineTurnResult(text="reply 1"),
                EngineTurnResult(text="reply 2"),
                EngineTurnResult(text="reply 3"),
            ]
        )
        runner = Runner(starting_agent=triage, session_store=store, engine=engine)

        # Warm up session so it already exists in chatflow_sessions
        await runner.run_async("s1", "warmup")

        real_connect = sqlite3.connect
        connect_sql: list[list[str]] = []

        def tracing_connect(*args: object, **kwargs: object) -> sqlite3.Connection:
            conn = real_connect(*args, **kwargs)  # type: ignore[arg-type]
            stmts: list[str] = []
            connect_sql.append(stmts)
            conn.set_trace_callback(lambda sql: stmts.append(" ".join(sql.split())))
            return conn

        def forbid_refresh(self: SQLiteSessionContext) -> None:
            raise AssertionError("refresh() must not run after in-lock get_or_create()")

        monkeypatch.setattr("chatflow_agent.core.memory.sqlite3.connect", tracing_connect)
        monkeypatch.setattr(SQLiteSessionContext, "refresh", forbid_refresh)

        # Turn without metadata: 1 (get_or_create) + 1 (commit_turn) = 2 connections.
        # The user and model rows stay in memory until the turn succeeds.
        res_no_meta = await runner.run_async("s1", "hello")
        assert res_no_meta.content == "reply 2"
        assert len(connect_sql) == 2
        # Connection #1 opens a write transaction with INSERT ... ON CONFLICT DO NOTHING before SELECTs
        assert any(s.upper().startswith("INSERT INTO CHATFLOW_SESSIONS") for s in connect_sql[0])
        assert any("INSERT INTO chatflow_messages" in s for s in connect_sql[1])

        # Turn with metadata: still 2. The metadata merge is part of commit_turn.
        connect_sql.clear()
        res_meta = await runner.run_async("s1", "world", metadata={"channel": "tg"})
        assert res_meta.content == "reply 3"
        assert len(connect_sql) == 2

    with SQLiteSessionStore(db_path=db_path) as check_store:
        loaded = check_store.get("s1")
        assert loaded is not None
        assert loaded.metadata == {"channel": "tg"}
        assert [m.content for m in loaded.history] == [
            "warmup",
            "reply 1",
            "hello",
            "reply 2",
            "world",
            "reply 3",
        ]


@pytest.mark.asyncio
async def test_runner_turn_on_in_memory_and_subclass_sqlite_still_calls_refresh(
    tmp_path: Path, test_agents: tuple[Agent, Agent]
) -> None:
    """Stores that call get_or_create before the lock must still refresh inside the lock."""
    triage, _ = test_agents

    class SubclassSQLiteStore(SQLiteSessionStore):
        pass

    orig_refresh = SQLiteSessionContext.refresh
    for store in (
        SQLiteSessionStore(":memory:"),
        SubclassSQLiteStore(tmp_path / "sub.db"),
    ):
        try:
            refresh_calls = 0

            def counting_refresh(self: SQLiteSessionContext) -> None:
                nonlocal refresh_calls
                refresh_calls += 1
                orig_refresh(self)

            SQLiteSessionContext.refresh = counting_refresh  # type: ignore[method-assign]
            try:
                runner = Runner(
                    starting_agent=triage,
                    session_store=store,
                    engine=MockEngine([EngineTurnResult(text="ok")]),
                )
                await runner.run_async("s1", "hi")
                assert refresh_calls == 1
            finally:
                SQLiteSessionContext.refresh = orig_refresh  # type: ignore[method-assign]
        finally:
            store.close()


def test_get_or_create_discards_orphaned_messages_and_keeps_journal_inactive_outside_turn(
    tmp_path: Path, test_agents: tuple[Agent, Agent]
) -> None:
    """get_or_create() purges orphaned messages on new sessions and leaves _journal_active False."""
    triage, _ = test_agents
    db_path = tmp_path / "orphan.db"
    with SQLiteSessionStore(db_path=db_path) as store:
        with store._connection() as conn:
            conn.execute(
                """
                INSERT INTO chatflow_messages (session_id, role, content, message_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    "s_orphan",
                    Role.USER.value,
                    "stale",
                    Message(role=Role.USER, content="stale").model_dump_json(),
                ),
            )

        ctx = store.get_or_create("s_orphan", default_agent=triage)
        assert isinstance(ctx, SQLiteSessionContext)
        assert ctx.history == []
        assert ctx._checkpoint_row_ids == set()
        assert ctx._journal_active is False


def test_get_or_create_holds_write_transaction_snapshot_and_handles_concurrent_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, test_agents: tuple[Agent, Agent]
) -> None:
    """get_or_create() holds a write transaction across both tables and handles concurrent creation."""
    triage, billing = test_agents
    db_path = tmp_path / "atomic_goc.db"
    with SQLiteSessionStore(db_path=db_path) as store:
        store._agent_resolver = lambda name: {"Triage": triage, "Billing": billing}.get(name)
        ctx = store.get_or_create("s1", default_agent=triage, metadata={"v": 1})
        ctx.add_message(Message(role=Role.USER, content="initial"))

        real_connect = sqlite3.connect
        observed_in_tx: list[bool] = []
        writer_blocked: list[bool] = []

        def hooking_connect(*args: object, **kwargs: object) -> sqlite3.Connection:
            conn = real_connect(*args, **kwargs)  # type: ignore[arg-type]

            def on_sql(sql: str) -> None:
                normalized = " ".join(sql.split()).upper()
                if "SELECT ID, MESSAGE_JSON FROM CHATFLOW_MESSAGES" in normalized:
                    observed_in_tx.append(conn.in_transaction)
                    other = real_connect(str(db_path), timeout=0.0)
                    try:
                        other.execute("PRAGMA busy_timeout = 0")
                        try:
                            other.execute(
                                "DELETE FROM chatflow_sessions WHERE session_id = 's1'"
                            )
                            writer_blocked.append(False)
                        except sqlite3.OperationalError:
                            writer_blocked.append(True)
                    finally:
                        other.close()

            conn.set_trace_callback(on_sql)
            return conn

        monkeypatch.setattr("chatflow_agent.core.memory.sqlite3.connect", hooking_connect)
        loaded = store.get_or_create("s1", default_agent=triage)
        assert observed_in_tx == [True]
        assert writer_blocked == [True]
        assert [m.content for m in loaded.history] == ["initial"]

    monkeypatch.setattr("chatflow_agent.core.memory.sqlite3.connect", real_connect)

    # Concurrent creation across two separate stores with pre-existing orphaned messages
    with SQLiteSessionStore(db_path=db_path) as store_a, SQLiteSessionStore(
        db_path=db_path
    ) as store_b:
        with store_a._connection() as conn:
            conn.execute(
                """
                INSERT INTO chatflow_messages (session_id, role, content, message_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    "s_concurrent",
                    Role.USER.value,
                    "stale-orphan",
                    Message(role=Role.USER, content="stale-orphan").model_dump_json(),
                ),
            )

        barrier = threading.Barrier(2)
        results: list[SQLiteSessionContext] = []
        errors: list[BaseException] = []

        def worker(s: SQLiteSessionStore) -> None:
            try:
                barrier.wait(timeout=5.0)
                c = s.get_or_create("s_concurrent", default_agent=triage, metadata={"ok": True})
                assert isinstance(c, SQLiteSessionContext)
                results.append(c)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        t1 = threading.Thread(target=worker, args=(store_a,))
        t2 = threading.Thread(target=worker, args=(store_b,))
        t1.start()
        t2.start()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)

        assert errors == []
        assert len(results) == 2
        for res in results:
            assert res.history == []
            assert res.metadata == {"ok": True}
            assert res._checkpoint_row_ids == set()


@pytest.mark.asyncio
async def test_runner_file_sqlite_coalesced_turn_surgical_rollback_preserves_external_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, test_agents: tuple[Agent, Agent]
) -> None:
    """Coalesced file-SQLite turn initializes journal for surgical rollback under external writes."""
    triage, billing = test_agents
    db_path = tmp_path / "surgical_coalesced.db"
    with SQLiteSessionStore(db_path=db_path, default_max_turns=2) as store:
        # Seed 2 complete turns (4 messages) so the next turn triggers max_turns pruning
        warmup_engine = MockEngine(
            [EngineTurnResult(text="m1"), EngineTurnResult(text="m2")]
        )
        warmup_runner = Runner(starting_agent=triage, session_store=store, engine=warmup_engine)
        await warmup_runner.run_async("s1", "u1", metadata={"base": 1})
        await warmup_runner.run_async("s1", "u2")

        def forbid_refresh(self: SQLiteSessionContext) -> None:
            raise AssertionError("refresh() must not be called on coalesced file-SQLite turn")

        monkeypatch.setattr(SQLiteSessionContext, "refresh", forbid_refresh)

        @triage.tool
        def transfer_to_billing() -> Handoff:
            # During the turn, an external writer appends a message to s1
            with sqlite3.connect(str(db_path)) as ext_conn:
                ext_conn.execute(
                    """
                    INSERT INTO chatflow_messages (session_id, role, content, message_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        "s1",
                        Role.USER.value,
                        "external-msg",
                        Message(role=Role.USER, content="external-msg").model_dump_json(),
                    ),
                )
                ext_conn.commit()
            return Handoff(
                target_agent_name=billing.name,
                context_updates={"routed": True},
            )

        class FailingAfterExternalWriteEngine(GeminiEngine):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            async def generate_turn_async(
                self, agent: Agent, history: list[Message]
            ) -> EngineTurnResult:
                self.calls += 1
                if self.calls == 1:
                    return EngineTurnResult(
                        tool_calls=[
                            ToolCall(id="call_handoff", name="transfer_to_billing", args={})
                        ]
                    )
                raise RuntimeError("boom on second step")

        runner = Runner(
            starting_agent=triage,
            session_store=store,
            engine=FailingAfterExternalWriteEngine(),
        )
        with pytest.raises(RuntimeError, match="boom on second step"):
            await runner.run_async("s1", "u3-failing", metadata={"turn_meta": "discard"})

    with SQLiteSessionStore(db_path=db_path) as check_store:
        check_store._agent_resolver = lambda name: {"Triage": triage, "Billing": billing}.get(name)
        restored = check_store.get("s1")
        assert restored is not None
        assert restored.active_agent is triage
        assert restored.metadata == {"base": 1}
        assert [m.content for m in restored.history] == [
            "u1",
            "m1",
            "u2",
            "m2",
            "external-msg",
        ]


