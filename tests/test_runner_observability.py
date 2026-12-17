"""Offline tests for Runner turn-level observability via standard logging (#263)."""

from __future__ import annotations

import asyncio
import logging
import re
import uuid
from typing import Any

import pytest

from chatflow_agent import (
    Agent,
    AgentResponse,
    BaseEngine,
    EngineTurnResult,
    Message,
    ProviderError,
    Role,
    Runner,
    SessionStore,
    ToolCall,
    TurnUsage,
)
from chatflow_agent.core import runner as runner_module
from chatflow_agent.exceptions import MaxIterationsError
from chatflow_agent.testing import ScriptedEngine, call_tool, fail, handoff_to, reply


def _runner_records(caplog: pytest.LogCaptureFixture, event: str | None = None) -> list[logging.LogRecord]:
    records = [r for r in caplog.records if r.name == "chatflow_agent.runner"]
    if event is not None:
        return [r for r in records if getattr(r, "event", None) == event]
    return records


async def test_successful_turn_logs_shared_turn_id_and_metadata(caplog: pytest.LogCaptureFixture) -> None:
    agent = Agent(name="Greeter", instructions="Say hello.")
    ScriptedEngine([reply("Hello there!")]).attach(agent)
    runner = Runner(agent, session_store=SessionStore())

    with caplog.at_level(logging.INFO, logger="chatflow_agent.runner"):
        response = await runner.run_async("sess-1", "Hi")

    assert response.content == "Hello there!"
    starts = _runner_records(caplog, "turn.start")
    ends = _runner_records(caplog, "turn.end")
    assert len(starts) == 1
    assert len(ends) == 1

    turn_id = starts[0].turn_id
    assert str(uuid.UUID(turn_id, version=4)) == turn_id
    assert ends[0].turn_id == turn_id
    assert starts[0].session_id == "sess-1"
    assert ends[0].session_id == "sess-1"
    assert starts[0].agent_name == "Greeter"
    assert ends[0].agent_name == "Greeter"
    assert ends[0].outcome == "success"
    assert ends[0].duration_ms >= 0.0
    assert f"[turn_id: {turn_id}]" in starts[0].getMessage()
    assert f"[turn_id: {turn_id}]" in ends[0].getMessage()


async def test_duration_excludes_queue_wait(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 100.0
    monkeypatch.setattr(runner_module.time, "monotonic", lambda: now)

    first_started = asyncio.Event()
    release_first = asyncio.Event()
    call_count = 0

    class _GateEngine(BaseEngine):
        async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
            nonlocal call_count, now
            call_count += 1
            if call_count == 1:
                first_started.set()
                await release_first.wait()
                now += 5.0  # first turn runs for 5.0s
                return EngineTurnResult(text="first")
            now += 0.025  # second turn runs for 25ms
            return EngineTurnResult(text="second")

    agent = Agent(name="Worker", instructions="Work.")
    runner = Runner(agent, session_store=SessionStore(), engine=_GateEngine())

    with caplog.at_level(logging.INFO, logger="chatflow_agent.runner"):
        t1 = asyncio.create_task(runner.run_async("shared-sess", "one"))
        await first_started.wait()
        t2 = asyncio.create_task(runner.run_async("shared-sess", "two"))
        await asyncio.sleep(0)  # let t2 enqueue on the session lock
        release_first.set()
        r1, r2 = await asyncio.gather(t1, t2)

    assert (r1.content, r2.content) == ("first", "second")
    ends = _runner_records(caplog, "turn.end")
    assert len(ends) == 2
    assert ends[0].duration_ms == 5000.0
    assert ends[1].duration_ms == 25.0


async def test_tool_error_reuses_turn_id_as_trace_id_and_logs_validation_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    agent = Agent(name="ToolAgent", instructions="Use tools.")

    @agent.tool
    def explode(code: int) -> str:
        raise RuntimeError("boom")

    @agent.tool
    def strict_num(count: int) -> str:
        return str(count)

    ScriptedEngine(
        [
            call_tool("explode", code=1),
            call_tool("strict_num", count="not-an-int"),
            reply("Recovered"),
        ]
    ).attach(agent)
    store = SessionStore()
    runner = Runner(agent, session_store=store)

    with caplog.at_level(logging.DEBUG, logger="chatflow_agent.runner"):
        res = await runner.run_async("sess-tool", "Run tools")

    assert res.content == "Recovered"
    start = _runner_records(caplog, "turn.start")[0]
    turn_id = start.turn_id
    tool_calls = _runner_records(caplog, "turn.tool_call")
    tool_errors = _runner_records(caplog, "turn.tool_error")
    val_errors = _runner_records(caplog, "turn.tool_validation_error")
    end = _runner_records(caplog, "turn.end")[0]

    assert [r.tool_name for r in tool_calls] == ["explode", "strict_num"]
    assert all(r.turn_id == turn_id for r in (*tool_calls, *tool_errors, *val_errors, end))
    assert tool_errors[0].trace_id == turn_id
    assert tool_errors[0].error_type == "ToolExecutionError"
    assert val_errors[0].error_type == "ToolArgumentValidationError"
    assert end.outcome == "success"

    # Confirm the [trace_id: <uuid>] returned in ToolResult matches turn_id
    ctx = store.get_or_create("sess-tool", agent)
    tool_results = [tr for m in ctx.history if m.role == Role.TOOL for tr in (m.tool_results or [])]
    match = re.search(r"\[trace_id:\s*([a-f0-9\-]+)\]", str(tool_results[0].content))
    assert match is not None and match.group(1) == turn_id
    assert "[trace_id:" not in str(tool_results[1].content)


async def test_handoff_logs_target_agent_under_same_turn_id(caplog: pytest.LogCaptureFixture) -> None:
    billing = Agent(name="Billing", instructions="Handle billing.")
    triage = Agent(name="Triage", instructions="Route.", handoffs=[billing])
    ScriptedEngine([handoff_to("Billing", reason="invoice"), reply("Invoice sent.")]).attach(
        triage, billing
    )
    runner = Runner(triage, session_store=SessionStore())

    with caplog.at_level(logging.INFO, logger="chatflow_agent.runner"):
        res = await runner.run_async("sess-ho", "Check invoice")

    assert res.content == "Invoice sent."
    start = _runner_records(caplog, "turn.start")[0]
    handoff = _runner_records(caplog, "turn.handoff")[0]
    end = _runner_records(caplog, "turn.end")[0]
    turn_id = start.turn_id

    assert handoff.turn_id == turn_id
    assert handoff.agent_name == "Triage"
    assert handoff.target_agent_name == "Billing"
    assert end.turn_id == turn_id
    assert end.agent_name == "Billing"
    assert end.outcome == "success"


async def test_timeout_and_cancellation_outcomes_share_turn_id_without_user_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_msg = "SUPER_SECRET_USER_PROMPT_XYZ"

    class _SlowEngine(BaseEngine):
        def __init__(self) -> None:
            self.entered = asyncio.Event()

        async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
            self.entered.set()
            await asyncio.Event().wait()
            return EngineTurnResult(text="never")

    agent = Agent(name="SlowBot", instructions="Wait.")
    runner = Runner(agent, session_store=SessionStore(), engine=_SlowEngine())

    with caplog.at_level(logging.INFO, logger="chatflow_agent.runner"):
        with pytest.raises(asyncio.TimeoutError):
            await runner.run_async("sess-to", secret_msg, turn_timeout=0.05)

    start_to = _runner_records(caplog, "turn.start")[0]
    end_to = _runner_records(caplog, "turn.end")[0]
    assert start_to.turn_id == end_to.turn_id
    assert end_to.outcome == "timeout"
    assert all(secret_msg not in r.getMessage() for r in _runner_records(caplog))

    caplog.clear()
    cancel_engine = _SlowEngine()
    runner_cancel = Runner(agent, session_store=SessionStore(), engine=cancel_engine)

    with caplog.at_level(logging.INFO, logger="chatflow_agent.runner"):
        task = asyncio.create_task(runner_cancel.run_async("sess-cancel", secret_msg))
        await cancel_engine.entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    start_c = _runner_records(caplog, "turn.start")[0]
    end_c = _runner_records(caplog, "turn.end")[0]
    assert start_c.turn_id == end_c.turn_id
    assert end_c.outcome == "cancelled"
    assert all(secret_msg not in r.getMessage() for r in _runner_records(caplog))


async def test_provider_error_and_max_iterations_error_outcomes(caplog: pytest.LogCaptureFixture) -> None:
    secret_detail = "DO_NOT_LOG_EXCEPTION_TEXT_123"
    agent = Agent(name="ErrBot", instructions="Run.")

    @agent.tool
    def noop() -> str:
        return "ok"

    ScriptedEngine([fail(ProviderError(secret_detail))]).attach(agent)
    runner = Runner(agent, session_store=SessionStore())

    with caplog.at_level(logging.INFO, logger="chatflow_agent.runner"):
        with pytest.raises(ProviderError):
            await runner.run_async("sess-pe", "Hi")

    end_pe = _runner_records(caplog, "turn.end")[0]
    assert end_pe.outcome == "error"
    assert end_pe.error_type == "ProviderError"
    assert secret_detail not in end_pe.getMessage()

    caplog.clear()
    ScriptedEngine([call_tool("noop"), call_tool("noop")]).attach(agent)
    runner_max = Runner(agent, session_store=SessionStore(), max_tool_iterations=1)

    with caplog.at_level(logging.INFO, logger="chatflow_agent.runner"):
        with pytest.raises(MaxIterationsError):
            await runner_max.run_async("sess-max", "Loop")

    end_max = _runner_records(caplog, "turn.end")[0]
    assert end_max.outcome == "error"
    assert end_max.error_type == "MaxIterationsError"


async def test_llm_call_logs_full_partial_and_absent_usage_per_call(
    caplog: pytest.LogCaptureFixture,
) -> None:
    agent = Agent(name="UsageBot", instructions="Track.", model="gpt-4o-mini", provider="openai")

    @agent.tool
    def ping() -> str:
        return "pong"

    results = [
        # Full usage with reasoning_tokens
        EngineTurnResult(
            tool_calls=[ToolCall(id="c1", name="ping", args={})],
            usage=TurnUsage(input_tokens=10, output_tokens=20, total_tokens=35, reasoning_tokens=5),
        ),
        # Partial usage (e.g. Anthropic: no total_tokens, no reasoning_tokens)
        EngineTurnResult(
            tool_calls=[ToolCall(id="c2", name="ping", args={})],
            usage=TurnUsage(input_tokens=40, output_tokens=12, total_tokens=None, reasoning_tokens=None),
        ),
        # Absent usage
        EngineTurnResult(text="Done", usage=None),
    ]

    class _SeqEngine(BaseEngine):
        provider = "openai"

        async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
            return results.pop(0)

    agent.engine = _SeqEngine()
    runner = Runner(agent, session_store=SessionStore())

    with caplog.at_level(logging.DEBUG, logger="chatflow_agent.runner"):
        res = await runner.run_async("sess-u", "Go")

    assert res.content == "Done"
    llm_records = _runner_records(caplog, "turn.llm_call")
    assert len(llm_records) == 3

    # Call 1: full usage
    assert llm_records[0].input_tokens == 10
    assert llm_records[0].output_tokens == 20
    assert llm_records[0].total_tokens == 35
    assert llm_records[0].reasoning_tokens == 5
    assert llm_records[0].provider == "openai"
    assert llm_records[0].model == "gpt-4o-mini"

    # Call 2: partial usage (not summed, no invented total_tokens or zeros)
    assert llm_records[1].input_tokens == 40
    assert llm_records[1].output_tokens == 12
    assert not hasattr(llm_records[1], "total_tokens")
    assert not hasattr(llm_records[1], "reasoning_tokens")

    # Call 3: absent usage
    assert not hasattr(llm_records[2], "input_tokens")
    assert not hasattr(llm_records[2], "output_tokens")
    assert not hasattr(llm_records[2], "total_tokens")


async def test_no_sensitive_payloads_leaked_in_observability_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    user_secret = "USER_SECRET_TOKEN_ABC"
    arg_secret = "TOOL_ARG_SECRET_DEF"
    reply_secret = "MODEL_REPLY_SECRET_GHI"

    agent = Agent(name="SafeBot", instructions="Safe.")

    @agent.tool
    def lookup(api_secret: str) -> str:
        return "ok"

    ScriptedEngine([call_tool("lookup", api_secret=arg_secret), reply(reply_secret)]).attach(agent)
    runner = Runner(agent, session_store=SessionStore())

    with caplog.at_level(logging.DEBUG, logger="chatflow_agent.runner"):
        res = await runner.run_async("sess-safe", user_secret)

    assert res.content == reply_secret
    for record in _runner_records(caplog):
        msg = record.getMessage()
        assert user_secret not in msg
        assert arg_secret not in msg
        assert reply_secret not in msg


async def test_concurrent_sessions_receive_distinct_turn_ids(caplog: pytest.LogCaptureFixture) -> None:
    agent = Agent(name="ConcBot", instructions="Run.")
    e1 = asyncio.Event()
    e2 = asyncio.Event()
    release = asyncio.Event()

    class _ParEngine(BaseEngine):
        async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
            if history[0].content == "m1":
                e1.set()
            else:
                e2.set()
            await release.wait()
            return EngineTurnResult(text=f"ok-{history[0].content}")

    runner = Runner(agent, session_store=SessionStore(), engine=_ParEngine())

    with caplog.at_level(logging.INFO, logger="chatflow_agent.runner"):
        t1 = asyncio.create_task(runner.run_async("s-alpha", "m1"))
        t2 = asyncio.create_task(runner.run_async("s-beta", "m2"))
        await asyncio.gather(e1.wait(), e2.wait())
        release.set()
        await asyncio.gather(t1, t2)

    ends = {r.session_id: r.turn_id for r in _runner_records(caplog, "turn.end")}
    assert set(ends.keys()) == {"s-alpha", "s-beta"}
    assert ends["s-alpha"] != ends["s-beta"]


async def test_logging_handler_failure_does_not_break_turn() -> None:
    class _BrokenHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            raise RuntimeError("logging backend down")

    target_logger = logging.getLogger("chatflow_agent.runner")
    broken = _BrokenHandler()
    old_level = target_logger.level
    target_logger.setLevel(logging.DEBUG)
    target_logger.addHandler(broken)
    try:
        agent = Agent(name="ResilientBot", instructions="Hi.")
        ScriptedEngine([reply("Still works")]).attach(agent)
        res = await Runner(agent, session_store=SessionStore()).run_async("s-logerr", "Hi")
        assert res.content == "Still works"
    finally:
        target_logger.removeHandler(broken)
        target_logger.setLevel(old_level)


async def test_rollback_error_logs_turn_id(caplog: pytest.LogCaptureFixture) -> None:
    rollback_secret = "rb_secret_TOKEN_11111"
    turn_secret = "turn_secret_TOKEN_22222"
    chained_cause_secret = "cause_secret_TOKEN_33333"
    raw_phone = "5491198765432"

    class _BadRestoreStore(SessionStore):
        def get_or_create(self, session_id: str, default_agent: Agent, metadata: dict[str, Any] | None = None) -> Any:
            ctx = super().get_or_create(session_id, default_agent, metadata)

            def _boom(*args: Any, **kwargs: Any) -> None:
                cause = RuntimeError(f"underlying cause {chained_cause_secret}")
                raise OSError(f"disk read-only {rollback_secret}") from cause

            ctx.restore_history = _boom  # type: ignore[method-assign]
            return ctx

    agent = Agent(name="RbBot", instructions="Hi.")
    ScriptedEngine([fail(ProviderError(f"upstream failed {turn_secret}"))]).attach(agent)
    runner = Runner(agent, session_store=_BadRestoreStore())

    with caplog.at_level(logging.INFO, logger="chatflow_agent.runner"):
        with pytest.raises(OSError, match="disk read-only"):
            await runner.run_async(raw_phone, "Hi")

    start = _runner_records(caplog, "turn.start")[0]
    rb_err = _runner_records(caplog, "turn.rollback_error")[0]
    end = _runner_records(caplog, "turn.end")[0]
    turn_id = start.turn_id
    assert rb_err.turn_id == turn_id
    assert rb_err.agent_name == "RbBot"
    assert rb_err.error_type == "OSError"
    assert rb_err.exc_info is None
    assert rb_err.session_id == "5491***432"
    assert end.turn_id == turn_id
    assert end.outcome == "error"

    for secret in (rollback_secret, turn_secret, chained_cause_secret, raw_phone):
        assert secret not in caplog.text
    for record in _runner_records(caplog):
        assert record.exc_info is None


async def test_rollback_error_without_turn_id_masks_session_and_omits_exc_info(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rollback_secret = "rb_direct_SECRET_99999"
    raw_phone = "5491198765432"
    store = SessionStore()
    agent = Agent(name="RbDirectBot", instructions="Hi.")
    ctx = store.get_or_create(raw_phone, agent)

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise OSError(f"restore failed {rollback_secret}")

    ctx.restore_history = _boom  # type: ignore[method-assign]
    runner = Runner(agent, session_store=store)

    with caplog.at_level(logging.ERROR, logger="chatflow_agent.runner"):
        with pytest.raises(OSError, match="restore failed"):
            await runner._roll_back(ctx, [], agent, {})

    records = [r for r in caplog.records if r.name == "chatflow_agent.runner"]
    assert len(records) == 1
    record = records[0]
    assert record.exc_info is None
    assert "5491***432" in record.getMessage()
    assert "(error_type=OSError)" in record.getMessage()
    assert raw_phone not in caplog.text
    assert rollback_secret not in caplog.text


def test_runner_sync_compatibility_and_agent_response_unchanged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    agent = Agent(name="SyncBot", instructions="Hi.")
    ScriptedEngine([reply("Sync OK")]).attach(agent)
    runner = Runner(agent, session_store=SessionStore())

    with caplog.at_level(logging.INFO, logger="chatflow_agent.runner"):
        res = runner.run("s-sync", "Ping")

    assert isinstance(res, AgentResponse)
    assert res.content == "Sync OK"
    assert not hasattr(res, "turn_id")
    assert not hasattr(res, "usage")
    assert len(_runner_records(caplog, "turn.start")) == 1
    assert len(_runner_records(caplog, "turn.end")) == 1


async def test_phone_like_session_id_is_masked_in_turn_logs(caplog: pytest.LogCaptureFixture) -> None:
    raw_phone = "5491198765432"
    agent = Agent(name="PhoneBot", instructions="Hi.")
    ScriptedEngine([reply("OK")]).attach(agent)
    runner = Runner(agent, session_store=SessionStore())

    with caplog.at_level(logging.INFO, logger="chatflow_agent.runner"):
        await runner.run_async(raw_phone, "Hello")

    for record in _runner_records(caplog):
        assert raw_phone not in record.getMessage()
        assert record.session_id == "5491***432"


async def test_arbitrary_token_in_tool_exception_is_not_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    arbitrary_token = "tok_live_ARBITRARY_SECRET_987654321"
    agent = Agent(name="TokenBot", instructions="Use tool.")

    @agent.tool
    def call_external() -> str:
        raise RuntimeError(f"upstream rejected credential {arbitrary_token}")

    ScriptedEngine([call_tool("call_external"), reply("Failed gracefully")]).attach(agent)
    runner = Runner(agent, session_store=SessionStore())

    with caplog.at_level(logging.DEBUG, logger="chatflow_agent.runner"):
        res = await runner.run_async("s-tok", "Run")

    assert res.content == "Failed gracefully"
    tool_errors = _runner_records(caplog, "turn.tool_error")
    assert len(tool_errors) == 1
    assert tool_errors[0].exc_info is None
    assert tool_errors[0].error_type == "ToolExecutionError"
    assert tool_errors[0].original_error_type == "RuntimeError"
    for record in _runner_records(caplog):
        assert arbitrary_token not in record.getMessage()
