"""Multi-agent Swarm-style execution Runner for chatflow-agent."""

import asyncio
import contextvars
import copy
import functools
import inspect
import logging
import math
import sys
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager, suppress
from types import TracebackType
from typing import Any, NamedTuple, TypeVar, cast

from chatflow_agent.core._redaction import mask_session_id
from chatflow_agent.core._sync_work import (
    _is_running_sync_work,
    _track_sync_work,
    _wait_for_sync_work,
)
from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines import BaseEngine, GeminiEngine, TurnUsage, resolve_engine
from chatflow_agent.core.engines._http_pool import _ClientPool, _lent_pool
from chatflow_agent.core.json_codec import MIN_TOOL_OUTPUT_BYTES, to_jsonable_with_size
from chatflow_agent.core.memory import (
    BaseSessionStore,
    SessionContext,
    SessionStore,
    SQLiteSessionContext,
    SQLiteSessionStore,
    _offloads_blocking_io,
    _run_blocking,
)
from chatflow_agent.exceptions import (
    AgentHandoffError,
    ConfigurationError,
    JsonCodecError,
    MaxIterationsError,
    ReentrantTurnError,
    ToolArgumentValidationError,
    ToolExecutionError,
)
from chatflow_agent.types import (
    AgentResponse,
    Handoff,
    Message,
    Role,
    ToolResult,
)

logger = logging.getLogger("chatflow_agent.runner")

_T = TypeVar("_T")
# Phone-number-like session IDs are masked in logs; the rule is shared with the stores (#312).
_mask_session_id_for_log = mask_session_id


def _usage_log_fields(usage: TurnUsage | None) -> dict[str, int]:
    """Return only the non-None token counters from ``usage`` without synthesizing values."""
    if usage is None:
        return {}
    fields: dict[str, int] = {}
    if usage.input_tokens is not None:
        fields["input_tokens"] = usage.input_tokens
    if usage.output_tokens is not None:
        fields["output_tokens"] = usage.output_tokens
    if usage.total_tokens is not None:
        fields["total_tokens"] = usage.total_tokens
    if usage.reasoning_tokens is not None:
        fields["reasoning_tokens"] = usage.reasoning_tokens
    return fields


def _log_turn_event(
    level: int,
    event: str,
    *,
    turn_id: str,
    session_id: str,
    agent_name: str,
    message: str,
    args: tuple[Any, ...] = (),
    extra_fields: dict[str, Any] | None = None,
    exc_info: bool = False,
) -> None:
    """Emit a structured turn-level log record without failing on logging errors."""
    if not logger.isEnabledFor(level):
        return
    try:
        safe_session_id = _mask_session_id_for_log(session_id)
        safe_args = tuple(safe_session_id if arg == session_id else arg for arg in args)
        extra: dict[str, Any] = {
            "event": event,
            "turn_id": turn_id,
            "session_id": safe_session_id,
            "agent_name": agent_name,
        }
        if extra_fields:
            extra.update(extra_fields)
        logger.log(level, message, *safe_args, extra=extra, exc_info=exc_info or None)
    except Exception:
        return


class _DispatchLimits(NamedTuple):
    """Limits a channel sets for the next turn it dispatches (see ``_dispatch_limits``)."""

    wait_deadline: float  # event loop time by which the session lock must be held
    turn_timeout: float | None  # passed to _within(): None, or any value it accepts


# Limits for the turn a channel is about to dispatch. They travel in the context so that
# they reach run_async() without changing the dispatch_async(session_id, message, metadata)
# signature that channels, subclasses and tests rely on.
#
# Contract (internal):
# * The channel sets it right before awaiting dispatch_async() and resets it with the
#   returned token in a ``finally``; it never stays set after the dispatch.
# * The first run_async() that runs in a context holding it consumes it: it sets the
#   variable to None before doing anything else, so the turn's own code (tools and the
#   tasks or threads they start) never sees it, and a later run_async() in that context
#   gets no limits.
# * Each task has its own copy of the context. A task created while the variable is set
#   (by a dispatch_async() override before it calls run_async(), or by wait_for() on
#   Python 3.10) starts with the limits, and its first run_async() consumes them in that
#   task only. Concurrent dispatches never see each other's limits.
# * spawn_turn() clears it for the turn it starts.
# * Values come from the channel, not from users, and are not validated by run_async():
#   the channel validates or normalizes them.
_dispatch_limits: contextvars.ContextVar[_DispatchLimits | None] = contextvars.ContextVar(
    "chatflow_dispatch_limits", default=None
)


class _SessionWaitTimeout(asyncio.TimeoutError):
    """The session lock was not acquired before the channel's wait deadline.

    The turn did not start: nothing was written to the session.
    """


class _TurnTimeout(asyncio.TimeoutError):
    """The turn exceeded its ``turn_timeout`` and was cancelled and rolled back."""


async def _within(
    timeout: float | None,
    coro: Coroutine[Any, Any, _T],
    expired: type[asyncio.TimeoutError] = asyncio.TimeoutError,
) -> _T:
    """Await ``coro``; after ``timeout`` seconds cancel it and raise ``expired``.

    Only this limit raises ``expired``: a ``TimeoutError`` raised by ``coro`` itself
    propagates unchanged. ``None``, ``inf`` and ``nan`` set no limit; zero or negative
    values expire at once. No timer is ever scheduled for ``nan``: ``asyncio.timeout(nan)``
    expires at once on 3.11+, and a NaN timer can stop the event loop (seen on 3.13).
    """
    if timeout is None or math.isnan(timeout) or timeout == math.inf:
        return await coro
    if sys.version_info >= (3, 11):
        scope = asyncio.timeout(timeout)
        try:
            async with scope:
                return await coro
        except TimeoutError:
            if scope.expired():
                raise expired(f"Limit of {timeout}s exceeded.") from None
            raise
    # Python 3.10 has no asyncio.timeout(). Run coro in a task (it inherits the current
    # context, and so the turn lineage) and cancel it from a timer that records that it
    # fired: the loop may run a timer slightly before its due time, so the elapsed time
    # cannot tell this limit apart from a TimeoutError raised by coro.
    loop = asyncio.get_running_loop()
    task = asyncio.ensure_future(coro)
    fired = False

    def expire() -> None:
        nonlocal fired
        if not task.done():
            fired = True
            task.cancel()

    handle = loop.call_later(timeout, expire)
    try:
        # Cancelling this await (the caller was cancelled) cancels the task as well.
        return await task
    except asyncio.CancelledError:
        if fired:
            raise expired(f"Limit of {timeout}s exceeded.") from None
        raise
    finally:
        handle.cancel()


class _TurnToken:
    """Marks a running turn for every piece of code it starts."""

    __slots__ = ("store", "session_id", "active")

    def __init__(self, store: object, session_id: str) -> None:
        self.store = store
        self.session_id = session_id
        self.active = True


# The turns the current code runs inside. Context variables are copied into tasks created
# during a turn (create_task, gather, wait_for, TaskGroup) and into asyncio.to_thread workers,
# so tools and everything they start see the turn that started them.
_turn_lineage: contextvars.ContextVar[tuple[_TurnToken, ...]] = contextvars.ContextVar(
    "chatflow_turn_lineage", default=()
)


def _accepts_agent_resolver(method: Callable[..., Any]) -> bool:
    """Return True when a store method declares an ``agent_resolver`` parameter."""
    try:
        return "agent_resolver" in inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False


def _refuse_nested_turn(store: object, session_id: str) -> None:
    """Refuse a turn started from inside a still-running turn of the same session.

    Code started by a turn cannot know whether that turn is waiting for it, and if it is,
    waiting for the session lock would never end. The check covers the turn's own task and
    every task or thread it starts, in any asyncio pattern.
    """
    if _is_running_sync_work(store, session_id) or any(
        token.active and token.store is store and token.session_id == session_id
        for token in _turn_lineage.get()
    ):
        raise ReentrantTurnError(
            f"Runner.run_async() was called for session '{session_id}' while code started by "
            "a turn of that session is already running a turn for it (for example, from inside "
            "a tool or a task it created). Waiting for the session lock could deadlock. To "
            "queue a follow-up turn, use Runner.spawn_turn() and do not await it inside the "
            "current turn."
        )


# Whether run() drives its loop with asyncio.Runner (3.11+), and _cancel_other_tasks() knows
# which tasks the loop's teardown cancels. On Python 3.10 it leaves them to the teardown.
_TEARDOWN_OBSERVABLE = sys.version_info >= (3, 11)


class _LoopTeardown:
    """What ``Runner.run()`` knows about the teardown of its ``asyncio.Runner`` (3.11+)."""

    def __init__(self) -> None:
        # The tasks the teardown cancels, waits for and reports: those still running when
        # asyncio.Runner.run raised. None until then.
        self.tasks: set[asyncio.Task[Any]] | None = None

    def reports(self, task: "asyncio.Task[Any]") -> bool:
        """Whether the teardown reports how ``task`` ended."""
        return self.tasks is not None and task in self.tasks


def _report_shutdown_error(task: "asyncio.Task[Any]", teardown: _LoopTeardown | None) -> None:
    """Done callback of a task ``run()`` cancelled: report its error as ``asyncio.run``'s
    teardown reports the tasks it cancels, unless that teardown reports this task itself.

    KeyboardInterrupt and SystemExit are not reported: they propagate out of the loop."""
    if task.cancelled() or (teardown is not None and teardown.reports(task)):
        return
    error = task.exception()
    if isinstance(error, Exception):
        task.get_loop().call_exception_handler(
            {
                "message": "unhandled exception during asyncio.run() shutdown",
                "exception": error,
                "task": task,
            }
        )


async def _cancel_other_tasks(turn_interrupted: bool, teardown: _LoopTeardown | None) -> None:
    """Cancel and wait for every other task on the running loop, as ``asyncio.run`` would next.

    Mirrors ``asyncio.runners._cancel_all_tasks``, including how errors are reported, but runs
    inside the loop and leaves out the current task, so ``Runner.run()`` can do it before
    closing its scope.

    - Unless the loop's teardown has started, every other task is cancelled, including one
      that once absorbed a cancellation, exactly as ``asyncio.run`` would. That holds however
      the turn ended, even if its own task was cancelled or swallowed a cancellation.
    - Once the teardown has started (``teardown.tasks``: a KeyboardInterrupt or SystemExit
      escaped the loop while the turn's task was still running), it has cancelled the tasks
      then running and reports their errors, so they are only waited for here, never
      cancelled again. Tasks created since are neither cancelled nor waited for: the teardown
      leaves them running when it closes the loop, and waiting could block forever.
    - Each task cancelled here is reported once, when it ends, even if this wait is
      interrupted: here if it ended before the teardown started, otherwise by the teardown.
    - Python 3.10 (``teardown`` is None) can't tell whether the teardown has started, so after
      an interrupted turn (``turn_interrupted``: cancelled, KeyboardInterrupt or SystemExit)
      everything is left to it, as are the tasks still running if this wait is interrupted.
    - If this wait is cancelled (Ctrl-C during it), it stops without cancelling the tasks
      again; ``asyncio.run`` deals with those still running.
    """
    # asyncio.run makes one more loop pass after the main task ends, so tasks the turn has
    # just created take their first step before they are cancelled.
    await asyncio.sleep(0)
    current = asyncio.current_task()
    others = asyncio.all_tasks() - {current}

    if teardown is not None and teardown.tasks is not None:
        to_cancel: set[asyncio.Task[Any]] = set()
        others &= teardown.tasks
    elif teardown is None and turn_interrupted:
        return
    else:
        to_cancel = others
    if not others:
        return

    report = functools.partial(_report_shutdown_error, teardown=teardown)
    for task in to_cancel:
        task.cancel()
        task.add_done_callback(report)

    try:
        await asyncio.wait(others)
    finally:
        if teardown is None:
            for task in to_cancel:
                task.remove_done_callback(report)


def _raised_interrupt(task: "asyncio.Task[Any]") -> bool:
    """Whether ``task`` ended with a KeyboardInterrupt or SystemExit of its own.

    asyncio also raises that exception out of the loop, so ``Runner.run()`` raises it."""
    return task.done() and not task.cancelled() and isinstance(task.exception(), (KeyboardInterrupt, SystemExit))


class _FollowUps:
    """Turns ``spawn_turn()`` started on the event loop of one ``Runner.run()`` call (#343).

    ``run()`` closes that loop, so nothing can finish them afterwards: it waits for them when
    the turn succeeds, and logs a warning for those that end cancelled or interrupted, or
    never finish.
    """

    def __init__(self) -> None:
        # Those running, those that raised an interrupt, and those cancelled since run() or
        # its loop's teardown began to cancel tasks. One cancelled before that was cancelled
        # by the application.
        self._tasks: set[asyncio.Task[Any]] = set()
        self._timed_out: set[asyncio.Task[Any]] = set()
        self._late: set[asyncio.Task[Any]] = set()  # queued once run() had begun closing
        self._closing = False
        self._loop_teardown_started = False
        self.turn_failed = False

    def add(self, task: "asyncio.Task[Any]") -> None:
        self._tasks.add(task)
        task.add_done_callback(self._on_done)
        if self._closing:
            self._late.add(task)
        if self._loop_teardown_started:
            # The teardown cancels only the tasks it found, and closes the loop under any
            # other. Cancelled now, this one ends before taking its first step.
            task.cancel()

    def _on_done(self, task: "asyncio.Task[Any]") -> None:
        if not (task.cancelled() and self._closing) and not _raised_interrupt(task):
            self._tasks.discard(task)

    async def wait(self, timeout: float | None) -> None:
        """Wait for every follow-up, including those queued meanwhile, for ``timeout`` in all."""
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout
        while True:
            pending = {task for task in self._tasks if not task.done()}
            if not pending:
                # A task that a turn has just created may queue one in its first step.
                await asyncio.sleep(0)
                pending = {task for task in self._tasks if not task.done()}
                if not pending:
                    return
            remaining = None if deadline is None else deadline - loop.time()
            if remaining is not None and remaining <= 0:
                self._timed_out = pending
                return
            await asyncio.wait(pending, timeout=remaining)

    def start_closing(self) -> None:
        """``run()`` no longer waits for follow-ups, and is about to cancel them."""
        self._closing = True

    async def cancel_late(self) -> None:
        """Cancel and wait for the follow-ups queued since ``run()`` cancelled the others."""
        late = {task for task in self._late if not task.done()}
        for task in late:
            task.cancel()
        if late:
            await asyncio.wait(late)

    def start_loop_teardown(self) -> None:
        """The loop's teardown is about to cancel every task, and then close the loop."""
        self._closing = True
        self._loop_teardown_started = True

    def report(self) -> None:
        """Warn about the follow-ups ``run()`` left unfinished. Called once its loop is closed."""
        unfinished = {
            task for task in self._tasks if not task.done() or task.cancelled() or _raised_interrupt(task)
        }
        if not unfinished:
            return
        timed_out = unfinished & self._timed_out
        late = unfinished & self._late
        interrupted = {task for task in unfinished if _raised_interrupt(task)} - timed_out - late
        others = unfinished - timed_out - late - interrupted
        reasons = [
            (timed_out, "unfinished when the wait for them reached turn_timeout"),
            (interrupted, "ended by a KeyboardInterrupt or SystemExit raised in the turn itself"),
            (
                others,
                "cancelled because the turn run() was called for failed"
                if self.turn_failed
                else "cancelled because run() was interrupted",
            ),
            # For example, by a background task while run() was cancelling it.
            (late, "queued while run() was closing its event loop"),
        ]
        logger.warning(
            "Runner.run() did not complete %d turn(s) queued with spawn_turn(): %s. "
            "Send those messages again if they are still needed.",
            len(unfinished),
            "; ".join(f"{len(tasks)} {reason}" for tasks, reason in reasons if tasks),
        )


class _LoopRunner:
    """The part of ``asyncio.Runner`` that ``Runner.run()`` needs, for Python 3.10.

    Does what ``asyncio.run`` does there, but lets ``run()`` act before the teardown starts.
    """

    def __enter__(self) -> "_LoopRunner":
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
        except BaseException:
            # Nothing ran on the loop yet. Whatever fails here must not replace that error.
            with suppress(Exception):
                loop.close()
            with suppress(Exception):
                asyncio.set_event_loop(None)
            raise
        self._loop = loop
        return self

    def get_loop(self) -> asyncio.AbstractEventLoop:
        return self._loop

    def run(self, main: Coroutine[Any, Any, _T]) -> _T:
        return self._loop.run_until_complete(main)

    def __exit__(self, *exc_info: object) -> None:
        loop = self._loop
        try:
            tasks = asyncio.all_tasks(loop)
            for task in tasks:
                task.cancel()
            if tasks:
                loop.run_until_complete(asyncio.wait(tasks))
            for task in tasks:
                if not task.cancelled() and (error := task.exception()) is not None:
                    loop.call_exception_handler(
                        {
                            "message": "unhandled exception during asyncio.run() shutdown",
                            "exception": error,
                            "task": task,
                        }
                    )
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.run_until_complete(loop.shutdown_default_executor())
        finally:
            asyncio.set_event_loop(None)
            loop.close()


# The follow-ups of each running ``Runner.run()`` call, by its loop. Module-level because a
# tool can call spawn_turn() on a runner other than the one whose run() owns the loop.
_run_follow_ups: dict[asyncio.AbstractEventLoop, _FollowUps] = {}


@asynccontextmanager
async def _hold_session_lock(
    store: object,
    session_id: str,
    lock: asyncio.Lock,
    wait_deadline: float | None = None,
) -> AsyncIterator[None]:
    """Hold the session lock and mark the turn in the context of the code it runs.

    With ``wait_deadline`` (event loop time), raise ``_SessionWaitTimeout`` instead of
    holding the lock if it is not acquired by then. A lock obtained after the deadline
    (the loop was busy when it was handed over) is released at once: an expired turn
    never runs.
    """
    if wait_deadline is None:
        await lock.acquire()
    else:
        loop = asyncio.get_running_loop()
        remaining = wait_deadline - loop.time()
        if remaining <= 0:
            raise _SessionWaitTimeout(f"Session '{session_id}' wait deadline already passed.")
        await _within(remaining, lock.acquire(), _SessionWaitTimeout)
        if loop.time() > wait_deadline:
            lock.release()
            raise _SessionWaitTimeout(f"Session '{session_id}' was acquired after its deadline.")
    try:
        token = _TurnToken(store, session_id)
        reset = _turn_lineage.set(_turn_lineage.get() + (token,))
        try:
            yield
        finally:
            token.active = False
            _turn_lineage.reset(reset)
    finally:
        lock.release()


class Runner:
    """Orchestrates multi-agent conversation loops, tool calling, and autonomous handoffs."""

    def __init__(
        self,
        starting_agent: Agent,
        session_store: BaseSessionStore | SessionStore | None = None,
        engine: BaseEngine | None = None,
        api_key: str | None = None,
        max_handoffs_per_turn: int = 5,
        max_tool_iterations: int = 10,
        *,
        max_tool_output_bytes: int | None = None,
    ) -> None:
        if engine is not None and not isinstance(engine, BaseEngine):
            raise ConfigurationError(
                f"Runner 'engine' must be an instance of BaseEngine or None, got {type(engine).__name__}."
            )
        if (
            not isinstance(max_tool_iterations, int)
            or isinstance(max_tool_iterations, bool)
            or max_tool_iterations < 1
        ):
            raise ConfigurationError("max_tool_iterations must be an integer >= 1 (excluding bool).")
        if (
            not isinstance(max_handoffs_per_turn, int)
            or isinstance(max_handoffs_per_turn, bool)
            or max_handoffs_per_turn < 0
        ):
            raise ConfigurationError("max_handoffs_per_turn must be an integer >= 0 (excluding bool).")
        if max_tool_output_bytes is not None and (
            not isinstance(max_tool_output_bytes, int)
            or isinstance(max_tool_output_bytes, bool)
            or max_tool_output_bytes < MIN_TOOL_OUTPUT_BYTES
        ):
            raise ConfigurationError(
                f"max_tool_output_bytes must be None or an integer >= {MIN_TOOL_OUTPUT_BYTES}."
            )
        self.starting_agent = starting_agent
        self.session_store: BaseSessionStore | SessionStore = (
            session_store if session_store is not None else SessionStore()
        )
        self.engine = engine if engine is not None else GeminiEngine(api_key=api_key)
        # Remember whether the caller supplied the engine explicitly: an explicit
        # engine must take precedence over the model-prefix heuristics.
        self._engine_provided = engine is not None
        self.max_handoffs_per_turn = max_handoffs_per_turn
        self.max_tool_iterations = max_tool_iterations
        self.max_tool_output_bytes = max_tool_output_bytes

        # Turns started with spawn_turn(): asyncio keeps only weak references to tasks, so
        # they are held here until they finish.
        self._spawned_turns: set[asyncio.Task[AgentResponse]] = set()

        # Pooled Gemini HTTP clients of the open ``async with runner:`` scopes, one per event
        # loop, with the scope nesting depth. Only this dict is shared between threads; each
        # pool is used only on its own loop.
        self._client_pools: dict[asyncio.AbstractEventLoop, tuple[_ClientPool, int]] = {}
        self._client_pools_lock = threading.Lock()

        # Registry of all known agents (starting agent + all transitive handoffs)
        self._agents_registry: dict[str, Agent] = {}
        # Names registered via register_agent() (not the construction-time tree).
        self._manual_agent_names: set[str] = set()
        self._registry_lock = threading.Lock()
        self._register_agent_tree(self.starting_agent)
        self._validate_agent_configurations()

        # Store-level fallback for direct store calls that pass no agent_resolver (last one
        # wins, as before). Runner's own loads always pass _lookup_agent per call.
        if hasattr(self.session_store, "set_agent_resolver"):
            self.session_store.set_agent_resolver(lambda name: self._agents_registry.get(name))

    def _validate_agent_configurations(self) -> None:
        """Validate that all registered agents have a valid engine configuration."""
        with self._registry_lock:
            for agent in self._agents_registry.values():
                resolve_engine(
                    agent,
                    default_engine=self.engine,
                    prefer_default_engine=self._engine_provided,
                )

    def _register_agent_tree(self, root: Agent) -> None:
        """Traverse and index all agents in the handoff tree."""
        with self._registry_lock:
            self._register_agent_tree_unlocked(root)

    def _collect_new_agents_unlocked(
        self,
        root: Agent,
        registry: dict[str, Agent] | None = None,
    ) -> dict[str, Agent]:
        """Return agents to add from ``root``'s graph without mutating the registry.

        Caller must hold ``_registry_lock``. Raises ``ValueError`` on duplicate
        names. The same instance may appear on several branches. ``registry``
        defaults to the live registry; pass a trial map to validate a planned
        replacement before committing.
        """
        view = self._agents_registry if registry is None else registry
        to_add: dict[str, Agent] = {}
        seen: set[int] = set()
        stack = [root]
        while stack:
            agent = stack.pop()
            identity = id(agent)
            if identity in seen:
                continue
            seen.add(identity)

            existing = view.get(agent.name)
            if existing is not None:
                if existing is agent:
                    stack.extend(agent.handoffs)
                    continue
                raise ValueError(
                    f"Duplicate agent name {agent.name!r}: distinct Agent instances "
                    "cannot share a name in one Runner tree."
                )

            planned = to_add.get(agent.name)
            if planned is not None:
                if planned is agent:
                    stack.extend(agent.handoffs)
                    continue
                raise ValueError(
                    f"Duplicate agent name {agent.name!r}: distinct Agent instances "
                    "cannot share a name in one Runner tree."
                )

            to_add[agent.name] = agent
            stack.extend(agent.handoffs)
        return to_add

    def _register_agent_tree_unlocked(self, root: Agent) -> None:
        """Index ``root`` and its reachable peers atomically. Caller must hold lock.

        Collects the full set of new agents first, then commits. A duplicate
        deeper in the graph leaves the registry unchanged.
        """
        to_add = self._collect_new_agents_unlocked(root)
        self._agents_registry.update(to_add)

    def _agent_reachable_unlocked(self, target: Agent) -> bool:
        """Return whether ``target`` is reachable from ``starting_agent``."""
        seen: set[int] = set()
        stack = [self.starting_agent]
        while stack:
            agent = stack.pop()
            identity = id(agent)
            if identity in seen:
                continue
            seen.add(identity)
            if agent is target:
                return True
            stack.extend(agent.handoffs)
        return False

    def _resolve_handoff_target(self, current_agent: Agent, target_name: str) -> Agent:
        """Resolve a handoff target to the peer the current agent declares.

        Peers added via ``Agent.add_handoff()`` after ``Runner`` construction are
        accepted only when declared on ``current_agent.handoffs``. Unauthorized
        names fail closed with ``AgentHandoffError``. When a late replacement
        swaps in a new object under the same name, the registry is updated to
        that object unless the previous instance is still reachable elsewhere,
        was manually registered, or the replacement tree fails validation.
        """
        # Authorization first: the target must be declared on the current
        # agent's own handoffs. Presence in the global registry alone is not
        # sufficient, so one branch cannot jump into another branch's agents.
        authorized = next(
            (peer for peer in current_agent.handoffs if peer.name == target_name),
            None,
        )
        if authorized is None:
            raise AgentHandoffError(
                f"Agent '{current_agent.name}' is not authorized to hand off to '{target_name}'."
            )

        with self._registry_lock:
            existing = self._agents_registry.get(target_name)
            if existing is None:
                to_add = self._collect_new_agents_unlocked(authorized)
                candidates: list[Agent] = []
                seen_cands: set[int] = set()
                for cand in [authorized] + list(to_add.values()):
                    if id(cand) not in seen_cands:
                        seen_cands.add(id(cand))
                        candidates.append(cand)
                for cand in candidates:
                    resolve_engine(
                        cand,
                        default_engine=self.engine,
                        prefer_default_engine=self._engine_provided,
                    )
                self._agents_registry.update(to_add)
                return authorized
            if existing is authorized:
                resolve_engine(
                    authorized,
                    default_engine=self.engine,
                    prefer_default_engine=self._engine_provided,
                )
                return authorized
            if target_name in self._manual_agent_names:
                raise ValueError(
                    f"Cannot replace manually registered agent {target_name!r} "
                    "via late handoff."
                )
            if self._agent_reachable_unlocked(existing):
                raise ValueError(
                    f"Duplicate agent name {target_name!r}: distinct Agent instances "
                    "cannot share a name in one Runner tree."
                )

            # Validate the full replacement against a trial registry, then commit.
            trial = dict(self._agents_registry)
            trial[target_name] = authorized
            peers_to_add: dict[str, Agent] = {}
            for peer in authorized.handoffs:
                peers_to_add.update(
                    self._collect_new_agents_unlocked(peer, registry=trial)
                )
                trial.update(peers_to_add)

            candidates = []
            seen_cands = set()
            for cand in [authorized] + list(peers_to_add.values()):
                if id(cand) not in seen_cands:
                    seen_cands.add(id(cand))
                    candidates.append(cand)
            for cand in candidates:
                resolve_engine(
                    cand,
                    default_engine=self.engine,
                    prefer_default_engine=self._engine_provided,
                )

            self._agents_registry[target_name] = authorized
            self._agents_registry.update(peers_to_add)
            return authorized

    def register_agent(self, agent: Agent) -> None:
        """Manually register an agent to the runner index.

        Names added through this API are protected from silent late handoff
        replacement.
        """
        with self._registry_lock:
            to_add = self._collect_new_agents_unlocked(agent)
            candidates: list[Agent] = []
            seen_cands: set[int] = set()
            for cand in [agent] + list(to_add.values()):
                if id(cand) not in seen_cands:
                    seen_cands.add(id(cand))
                    candidates.append(cand)
            for cand in candidates:
                resolve_engine(
                    cand,
                    default_engine=self.engine,
                    prefer_default_engine=self._engine_provided,
                )
            self._agents_registry.update(to_add)
            for name in to_add:
                self._manual_agent_names.add(name)
            if self._agents_registry.get(agent.name) is agent:
                self._manual_agent_names.add(agent.name)

    def _lookup_agent(self, name: str) -> Agent | None:
        """Resolve a stored agent name within this runner's own agent graph."""
        return self._agents_registry.get(name)

    def _load_kwargs(
        self, store: BaseSessionStore, method: str
    ) -> dict[str, Callable[[str], Agent | None]]:
        """Per-call agent resolver for SQLite stores, which may be shared by several runners.

        Subclasses that override ``method`` without an ``agent_resolver`` parameter get no
        kwarg and keep their own signature; they use the store-level resolver instead.
        """
        if isinstance(store, SQLiteSessionStore) and _accepts_agent_resolver(
            getattr(type(store), method)
        ):
            return {"agent_resolver": self._lookup_agent}
        return {}

    def get_session(self, session_id: str) -> SessionContext | None:
        """Fetch session context by session_id."""
        return self.session_store.get(
            session_id, **self._load_kwargs(self.session_store, "get")
        )

    async def reset_session_async(self, session_id: str) -> bool:
        """Clear a session's conversation history while coordinated with its turn lock.

        Waits for any active turn (and any residual synchronous tool work) on
        ``session_id`` before clearing its history, and holds the session lock
        until ``clear_history()`` completes so a subsequent turn cannot start
        mid-reset. Calling this method for a session from code started by a
        running turn of that same session raises ``ReentrantTurnError``.
        On ``SessionStore``, calling it while another event loop is already inside
        that session raises ``CrossLoopTurnError``.

        Returns ``True`` if an existing session was cleared, or ``False`` if
        no session existed for ``session_id``.
        """
        _refuse_nested_turn(self.session_store, session_id)
        store = self.session_store
        memory_store = store if isinstance(store, SessionStore) else None
        entered = False
        session: SessionContext | None = None
        if memory_store is not None:
            memory_store._enter_session_loop(session_id, asyncio.get_running_loop())
            entered = True
        try:
            if isinstance(store, SQLiteSessionStore):
                lock = store._session_lock(session_id)
            else:
                session = store.get(session_id)
                if session is None:
                    return False
                lock = session.lock

            async with _hold_session_lock(store, session_id, lock):
                await _wait_for_sync_work(store, session_id)
                session = await _run_blocking(
                    store, functools.partial(self.get_session, session_id)
                )
                if session is None:
                    return False
                await _run_blocking(store, session.clear_history)
                return True
        finally:
            if entered and memory_store is not None:
                memory_store._exit_session_loop(session_id, session)

    def reset_session(self, session_id: str) -> bool:
        """Synchronous convenience wrapper for ``reset_session_async``."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.reset_session_async(session_id))
        raise RuntimeError(
            "Runner.reset_session() cannot be called from a running event loop. "
            "Use `await runner.reset_session_async(...)` instead."
        )

    async def run_async(
        self,
        session_id: str,
        user_message: str,
        metadata: dict[str, Any] | None = None,
        *,
        turn_timeout: float | None = None,
    ) -> AgentResponse:
        """Process a user message through the active agent and resolve tools/handoffs.

        Merge incoming metadata into the session before processing this turn.

        Turns of the same session run one at a time. Calling this method for a session from
        code started by a turn of that same session (a tool, or a task or thread it starts)
        while that turn is running raises ``ReentrantTurnError``; use ``spawn_turn()`` to
        queue a follow-up turn instead. On ``SessionStore``, a call from another event loop
        while this session is in use raises ``CrossLoopTurnError`` instead of waiting.

        ``turn_timeout`` (seconds, keyword-only) limits the turn itself: it starts once this
        call holds the session, so time spent waiting behind earlier turns of the same session
        does not count. When it expires the turn is cancelled, the session is restored to the
        state it had before the turn, and ``TimeoutError`` (``asyncio.TimeoutError``) is
        raised. It must be a positive finite number; ``None`` (the default) sets no limit.
        """
        # Consume the limits of the channel that dispatched this call first, whatever
        # happens next, so that they never apply to the turn's code or to a later call.
        limits = _dispatch_limits.get()
        if limits is not None:
            _dispatch_limits.set(None)
        if turn_timeout is not None and (
            isinstance(turn_timeout, bool) or not (math.isfinite(turn_timeout) and turn_timeout > 0)
        ):
            raise ValueError(
                f"turn_timeout must be a positive finite number or None, got {turn_timeout!r}"
            )
        wait_deadline: float | None = None
        if limits is not None:
            wait_deadline = limits.wait_deadline
            if turn_timeout is None:
                turn_timeout = limits.turn_timeout

        _refuse_nested_turn(self.session_store, session_id)
        # Store calls go through _run_blocking(): for a file-backed SQLiteSessionStore they
        # run in worker threads so a slow disk or a locked database does not stop the
        # event loop; for other stores they run here, as before.
        store = self.session_store
        memory_store = store if isinstance(store, SessionStore) else None
        entered = False
        session: SessionContext | None = None
        if memory_store is not None:
            # Before get_or_create, so a second loop cannot build another context and
            # then wait on the shared lock.
            memory_store._enter_session_loop(session_id, asyncio.get_running_loop())
            entered = True
        try:
            if _offloads_blocking_io(store):
                # Loading the session runs in a worker thread, and threads finish in any order:
                # wait for the session first, so turns keep waiting in the order they arrive.
                lock = cast(SQLiteSessionStore, store)._session_lock(session_id)
            else:
                session = store.get_or_create(
                    session_id=session_id,
                    default_agent=self.starting_agent,
                    metadata=metadata,
                    **self._load_kwargs(store, "get_or_create"),
                )
                lock = session.lock

            async with _hold_session_lock(store, session_id, lock, wait_deadline=wait_deadline):
                # A timed-out sync tool keeps running in its worker thread. Treat that work as
                # part of the queue for this session: do not begin another turn until it really
                # finishes, and charge the wait to the channel's original queue deadline.
                if wait_deadline is None:
                    await _wait_for_sync_work(store, session_id)
                else:
                    loop = asyncio.get_running_loop()
                    remaining = wait_deadline - loop.time()
                    if remaining <= 0:
                        raise _SessionWaitTimeout(
                            f"Session '{session_id}' wait deadline passed before residual "
                            "synchronous work finished."
                        )
                    await _within(
                        remaining,
                        _wait_for_sync_work(store, session_id),
                        _SessionWaitTimeout,
                    )
                    if loop.time() > wait_deadline:
                        raise _SessionWaitTimeout(
                            f"Session '{session_id}' residual synchronous work finished after "
                            "the wait deadline."
                        )
                if session is None:
                    session = await _run_blocking(
                        store,
                        functools.partial(
                            store.get_or_create,
                            session_id=session_id,
                            default_agent=self.starting_agent,
                            metadata=metadata,
                            **self._load_kwargs(store, "get_or_create"),
                        ),
                    )
                    start_journal = getattr(session, "_start_turn_from_loaded_state", None)
                    if callable(start_journal):
                        start_journal()
                else:
                    # Reload the state committed by turns that held the lock before this one.
                    # Before the turn's checkpoint: nothing has changed yet if it fails.
                    refresh = getattr(session, "refresh", None)
                    if callable(refresh):
                        await _run_blocking(store, refresh)
                turn_id = str(uuid.uuid4())
                started_at = time.monotonic()
                _log_turn_event(
                    logging.INFO,
                    "turn.start",
                    turn_id=turn_id,
                    session_id=session.session_id,
                    agent_name=session.active_agent.name,
                    message="Turn started [turn_id: %s] - Session: %r, Agent: %r",
                    args=(turn_id, session.session_id, session.active_agent.name),
                )
                with _track_sync_work(store, session_id):
                    try:
                        response = await _within(
                            turn_timeout,
                            self._execute_turn(session, user_message, metadata, turn_id=turn_id),
                            _TurnTimeout,
                        )
                    except _TurnTimeout as err:
                        if logger.isEnabledFor(logging.WARNING):
                            duration_ms = round((time.monotonic() - started_at) * 1000.0, 2)
                            err_type = type(err).__name__
                            _log_turn_event(
                                logging.WARNING,
                                "turn.end",
                                turn_id=turn_id,
                                session_id=session.session_id,
                                agent_name=session.active_agent.name,
                                message=(
                                    "Turn finished [turn_id: %s] - Session: %r, Agent: %r, "
                                    "outcome=timeout, error_type=%s, duration_ms=%.2f"
                                ),
                                args=(
                                    turn_id,
                                    session.session_id,
                                    session.active_agent.name,
                                    err_type,
                                    duration_ms,
                                ),
                                extra_fields={
                                    "outcome": "timeout",
                                    "error_type": err_type,
                                    "duration_ms": duration_ms,
                                },
                            )
                        raise
                    except asyncio.CancelledError as err:
                        if logger.isEnabledFor(logging.WARNING):
                            duration_ms = round((time.monotonic() - started_at) * 1000.0, 2)
                            err_type = type(err).__name__
                            _log_turn_event(
                                logging.WARNING,
                                "turn.end",
                                turn_id=turn_id,
                                session_id=session.session_id,
                                agent_name=session.active_agent.name,
                                message=(
                                    "Turn finished [turn_id: %s] - Session: %r, Agent: %r, "
                                    "outcome=cancelled, error_type=%s, duration_ms=%.2f"
                                ),
                                args=(
                                    turn_id,
                                    session.session_id,
                                    session.active_agent.name,
                                    err_type,
                                    duration_ms,
                                ),
                                extra_fields={
                                    "outcome": "cancelled",
                                    "error_type": err_type,
                                    "duration_ms": duration_ms,
                                },
                            )
                        raise
                    except Exception as err:
                        if logger.isEnabledFor(logging.ERROR):
                            duration_ms = round((time.monotonic() - started_at) * 1000.0, 2)
                            err_type = type(err).__name__
                            _log_turn_event(
                                logging.ERROR,
                                "turn.end",
                                turn_id=turn_id,
                                session_id=session.session_id,
                                agent_name=session.active_agent.name,
                                message=(
                                    "Turn finished [turn_id: %s] - Session: %r, Agent: %r, "
                                    "outcome=error, error_type=%s, duration_ms=%.2f"
                                ),
                                args=(
                                    turn_id,
                                    session.session_id,
                                    session.active_agent.name,
                                    err_type,
                                    duration_ms,
                                ),
                                extra_fields={
                                    "outcome": "error",
                                    "error_type": err_type,
                                    "duration_ms": duration_ms,
                                },
                            )
                        raise
                    else:
                        if logger.isEnabledFor(logging.INFO):
                            duration_ms = round((time.monotonic() - started_at) * 1000.0, 2)
                            _log_turn_event(
                                logging.INFO,
                                "turn.end",
                                turn_id=turn_id,
                                session_id=session.session_id,
                                agent_name=response.active_agent_name,
                                message=(
                                    "Turn finished [turn_id: %s] - Session: %r, Agent: %r, "
                                    "outcome=success, duration_ms=%.2f"
                                ),
                                args=(
                                    turn_id,
                                    session.session_id,
                                    response.active_agent_name,
                                    duration_ms,
                                ),
                                extra_fields={
                                    "outcome": "success",
                                    "duration_ms": duration_ms,
                                },
                            )
                        return response
        finally:
            if entered and memory_store is not None:
                memory_store._exit_session_loop(session_id, session)

    async def _commit_turn(self, session: SessionContext) -> None:
        """Persist the turn. _execute_turn owns rollback even if the commit fails."""
        commit = (
            session._commit_for_runner
            if isinstance(session, SQLiteSessionContext)
            else getattr(session, "commit_turn", None)
        )
        if callable(commit):
            await _run_blocking(self.session_store, commit)

    async def _execute_turn(
        self,
        session: SessionContext,
        user_message: str,
        metadata: dict[str, Any] | None,
        *,
        turn_id: str | None = None,
    ) -> AgentResponse:
        """Run one turn on a session whose lock is held; on failure, restore its state.

        Every store call is awaited before the next step and before the rollback, so the
        rollback never overlaps a write still running in a worker thread.
        """
        active_turn_id = turn_id or str(uuid.uuid4())
        store = self.session_store
        checkpoint_history = list(session.history)
        checkpoint_agent = session.active_agent
        checkpoint_metadata = copy.deepcopy(session.metadata)
        try:
            if metadata:
                await _run_blocking(store, functools.partial(session.update_metadata, metadata))

            # 1. Append inbound user message to history
            await _run_blocking(
                store,
                functools.partial(session.add_message, Message(role=Role.USER, content=user_message)),
            )

            tool_calls_executed: list[str] = []
            last_handoff: Handoff | None = None
            handoff_counter = 0

            # 2. Main agent execution loop
            for _ in range(self.max_tool_iterations):
                current_agent = session.active_agent
                active_engine = resolve_engine(
                    current_agent,
                    default_engine=self.engine,
                    prefer_default_engine=self._engine_provided,
                )
                # Lend this loop's pooled client (if a scope is open) to the engine call.
                lent = _lent_pool.set(self._client_pool_for_running_loop())
                try:
                    turn_result = await active_engine.generate_turn_async(
                        agent=current_agent,
                        history=session.history,
                    )
                finally:
                    _lent_pool.reset(lent)

                if logger.isEnabledFor(logging.DEBUG):
                    llm_extra: dict[str, Any] = _usage_log_fields(turn_result.usage)
                    provider = getattr(active_engine, "provider", None) or current_agent.provider
                    if provider is not None:
                        llm_extra["provider"] = provider
                    if current_agent.model is not None:
                        llm_extra["model"] = current_agent.model
                    _log_turn_event(
                        logging.DEBUG,
                        "turn.llm_call",
                        turn_id=active_turn_id,
                        session_id=session.session_id,
                        agent_name=current_agent.name,
                        message=(
                            "LLM call completed [turn_id: %s] - Session: %r, Agent: %r, "
                            "engine=%s, tool_calls=%d"
                        ),
                        args=(
                            active_turn_id,
                            session.session_id,
                            current_agent.name,
                            type(active_engine).__name__,
                            len(turn_result.tool_calls),
                        ),
                        extra_fields=llm_extra,
                    )

                # If the model requested tool calls
                if turn_result.has_tool_calls:
                    # Record model's intent in history
                    await _run_blocking(
                        store,
                        functools.partial(
                            session.add_message,
                            Message(
                                role=Role.MODEL,
                                content=turn_result.text,
                                tool_calls=turn_result.tool_calls,
                            ),
                        ),
                    )

                    tool_results: list[ToolResult] = []
                    available_tools = {t.name: t for t in current_agent.get_all_tools()}

                    for call_index, call in enumerate(turn_result.tool_calls):
                        tool_calls_executed.append(call.name)
                        tool_instance = available_tools.get(call.name)

                        if not tool_instance:
                            tool_results.append(
                                ToolResult(
                                    tool_call_id=call.id,
                                    name=call.name,
                                    content=f"Error: Tool '{call.name}' not found on agent '{current_agent.name}'.",
                                    is_error=True,
                                )
                            )
                            continue

                        # Execute tool safely
                        _log_turn_event(
                            logging.DEBUG,
                            "turn.tool_call",
                            turn_id=active_turn_id,
                            session_id=session.session_id,
                            agent_name=current_agent.name,
                            message="Executing tool [turn_id: %s] - Session: %r, Agent: %r, Tool: %r",
                            args=(active_turn_id, session.session_id, current_agent.name, call.name),
                            extra_fields={"tool_name": call.name},
                        )
                        try:
                            raw_output = await tool_instance.execute_async(**call.args)
                        except ToolArgumentValidationError as err:
                            _log_turn_event(
                                logging.WARNING,
                                "turn.tool_validation_error",
                                turn_id=active_turn_id,
                                session_id=session.session_id,
                                agent_name=current_agent.name,
                                message=(
                                    "Tool argument validation failed [turn_id: %s] - "
                                    "Tool: '%s' on agent '%s': %s"
                                ),
                                args=(active_turn_id, call.name, current_agent.name, type(err).__name__),
                                extra_fields={
                                    "tool_name": call.name,
                                    "error_type": type(err).__name__,
                                },
                            )
                            tool_results.append(
                                ToolResult(
                                    tool_call_id=call.id,
                                    name=call.name,
                                    content=f"{err.message}. Please provide valid arguments matching the required schema.",
                                    is_error=True,
                                )
                            )
                            continue
                        except Exception as err:
                            trace_id = active_turn_id
                            error_type = type(err).__name__
                            tool_error_extra: dict[str, Any] = {
                                "trace_id": trace_id,
                                "tool_name": call.name,
                                "error_type": error_type,
                            }
                            if isinstance(err, ToolExecutionError):
                                original_error_type = type(err.original_error).__name__
                                tool_error_extra["original_error_type"] = original_error_type
                                err_message = (
                                    "Tool execution failed [trace_id: %s] [turn_id: %s] - "
                                    "Tool: '%s' on agent '%s' (error_type=%s, original_error_type=%s)"
                                )
                                err_args: tuple[Any, ...] = (
                                    trace_id,
                                    active_turn_id,
                                    call.name,
                                    current_agent.name,
                                    error_type,
                                    original_error_type,
                                )
                            else:
                                err_message = (
                                    "Tool execution failed [trace_id: %s] [turn_id: %s] - "
                                    "Tool: '%s' on agent '%s' (error_type=%s)"
                                )
                                err_args = (
                                    trace_id,
                                    active_turn_id,
                                    call.name,
                                    current_agent.name,
                                    error_type,
                                )
                            _log_turn_event(
                                logging.ERROR,
                                "turn.tool_error",
                                turn_id=active_turn_id,
                                session_id=session.session_id,
                                agent_name=current_agent.name,
                                message=err_message,
                                args=err_args,
                                extra_fields=tool_error_extra,
                            )
                            tool_results.append(
                                ToolResult(
                                    tool_call_id=call.id,
                                    name=call.name,
                                    content=f"Tool execution failed [trace_id: {trace_id}]. Please try a different approach or inform the user.",
                                    is_error=True,
                                )
                            )
                            continue

                        # Check if tool execution resulted in a Handoff
                        if isinstance(raw_output, Handoff):
                            target_name = raw_output.target_agent_name
                            target_agent = self._resolve_handoff_target(
                                current_agent, target_name
                            )

                            handoff_counter += 1

                            if handoff_counter > self.max_handoffs_per_turn:
                                tool_results.append(
                                    ToolResult(
                                        tool_call_id=call.id,
                                        name=call.name,
                                        content="Maximum agent transfers exceeded for a single turn.",
                                        is_error=True,
                                    )
                                )
                                # Preserve call/result parity without executing the skipped tools.
                                tool_results.extend(
                                    ToolResult(
                                        tool_call_id=skipped_call.id,
                                        name=skipped_call.name,
                                        content="Tool skipped because the maximum agent transfers were exceeded for this turn.",
                                        is_error=True,
                                    )
                                    for skipped_call in turn_result.tool_calls[call_index + 1 :]
                                )
                                break

                            await _run_blocking(
                                store,
                                functools.partial(
                                    session.set_active_agent,
                                    target_agent,
                                    raw_output.context_updates,
                                ),
                            )
                            last_handoff = raw_output
                            _log_turn_event(
                                logging.INFO,
                                "turn.handoff",
                                turn_id=active_turn_id,
                                session_id=session.session_id,
                                agent_name=current_agent.name,
                                message=(
                                    "Agent handoff [turn_id: %s] - Session: %r, "
                                    "from=%r, to=%r"
                                ),
                                args=(
                                    active_turn_id,
                                    session.session_id,
                                    current_agent.name,
                                    target_agent.name,
                                ),
                                extra_fields={"target_agent_name": target_agent.name},
                            )
                            tool_results.append(
                                ToolResult(
                                    tool_call_id=call.id,
                                    name=call.name,
                                    content={
                                        "status": "HANDOFF_SUCCESS",
                                        "transferred_to": target_agent.name,
                                        "reason": raw_output.reason or "Specialist routing",
                                    },
                                )
                            )
                            # The rest of this response was planned by the previous agent: run
                            # none of it, not even another handoff. Keep call/result parity and
                            # let the new agent decide on its own turn (#313).
                            tool_results.extend(
                                ToolResult(
                                    tool_call_id=skipped_call.id,
                                    name=skipped_call.name,
                                    content=(
                                        "Tool skipped because the conversation was transferred "
                                        f"to agent '{target_agent.name}' earlier in this response."
                                    ),
                                    is_error=True,
                                )
                                for skipped_call in turn_result.tool_calls[call_index + 1 :]
                            )
                            break
                        else:
                            try:
                                limit = self.max_tool_output_bytes
                                content, size = to_jsonable_with_size(
                                    raw_output, max_bytes=limit
                                )
                            except JsonCodecError as err:
                                # A circular reference or a non-string key (#315). The tool
                                # already ran, so report it like any other tool failure;
                                # neither the log nor the model gets the raw value.
                                trace_id = active_turn_id
                                original_error_type = type(err.__cause__).__name__
                                _log_turn_event(
                                    logging.ERROR,
                                    "turn.tool_error",
                                    turn_id=active_turn_id,
                                    session_id=session.session_id,
                                    agent_name=current_agent.name,
                                    message=(
                                        "Tool result could not be encoded [trace_id: %s] "
                                        "[turn_id: %s] - Tool: '%s' on agent '%s' "
                                        "(error_type=%s, original_error_type=%s)"
                                    ),
                                    args=(
                                        trace_id,
                                        active_turn_id,
                                        call.name,
                                        current_agent.name,
                                        type(err).__name__,
                                        original_error_type,
                                    ),
                                    extra_fields={
                                        "trace_id": trace_id,
                                        "tool_name": call.name,
                                        "error_type": type(err).__name__,
                                        "original_error_type": original_error_type,
                                    },
                                )
                                tool_results.append(
                                    ToolResult(
                                        tool_call_id=call.id,
                                        name=call.name,
                                        content=(
                                            "Tool result could not be encoded as JSON "
                                            f"[trace_id: {trace_id}]. Please try a different "
                                            "approach or inform the user."
                                        ),
                                        is_error=True,
                                    )
                                )
                                continue
                            if limit is not None and size > limit:
                                _log_turn_event(
                                    logging.WARNING,
                                    "turn.tool_output_truncated",
                                    turn_id=active_turn_id,
                                    session_id=session.session_id,
                                    agent_name=current_agent.name,
                                    message="Replaced output of tool '%s' (%d bytes, limit=%d)",
                                    args=(call.name, size, limit),
                                    extra_fields={
                                        "tool_name": call.name,
                                        "output_bytes": size,
                                        "max_tool_output_bytes": limit,
                                    },
                                )
                            tool_results.append(
                                ToolResult(tool_call_id=call.id, name=call.name, content=content)
                            )

                    # Append tool results to conversation history
                    await _run_blocking(
                        store,
                        functools.partial(
                            session.add_message, Message(role=Role.TOOL, tool_results=tool_results)
                        ),
                    )
                    # Continue loop: active agent evaluates the tool results

                else:
                    # No more tool calls: final text response reached
                    final_text = turn_result.text or ""
                    await _run_blocking(
                        store,
                        functools.partial(
                            session.add_message, Message(role=Role.MODEL, content=final_text)
                        ),
                    )
                    await self._commit_turn(session)

                    return AgentResponse(
                        content=final_text,
                        active_agent_name=session.active_agent.name,
                        tool_calls_executed=tool_calls_executed,
                        handoff=last_handoff,
                    )

            raise MaxIterationsError(
                agent_name=session.active_agent.name,
                max_tool_iterations=self.max_tool_iterations,
                tool_calls_executed=tool_calls_executed,
            )

        except GeneratorExit:
            # The coroutine is being closed: it cannot await the restore.
            raise
        except BaseException:
            # Any error, cancellation, or exit (SystemExit, KeyboardInterrupt raised by an
            # async tool, #317) restores the checkpoint, then propagates unchanged.
            await self._roll_back(
                session,
                checkpoint_history,
                checkpoint_agent,
                checkpoint_metadata,
                turn_id=active_turn_id,
            )
            raise

    async def _roll_back(
        self,
        session: SessionContext,
        history: list[Message],
        active_agent: Agent,
        metadata: dict[str, Any],
        *,
        turn_id: str | None = None,
    ) -> None:
        """Restore the session to the turn's checkpoint; log and raise if that fails.

        The restore always runs to completion, even if the task is cancelled meanwhile.
        If it fails, its error is raised (instead of the turn's error or cancellation), so
        the turn is never reported as rolled back when it was not.
        """
        try:
            await _run_blocking(
                self.session_store,
                functools.partial(
                    session.restore_history, history, active_agent=active_agent, metadata=metadata
                ),
                must_run=True,
            )
        except Exception as err:
            error_type = type(err).__name__
            if turn_id is not None:
                _log_turn_event(
                    logging.ERROR,
                    "turn.rollback_error",
                    turn_id=turn_id,
                    session_id=session.session_id,
                    agent_name=active_agent.name,
                    message=(
                        "Rolling back the failed turn of session %r failed [turn_id: %s] "
                        "(error_type=%s): its stored state may still contain changes made by that turn."
                    ),
                    args=(session.session_id, turn_id, error_type),
                    extra_fields={"error_type": error_type},
                )
            else:
                logger.error(
                    "Rolling back the failed turn of session %r failed "
                    "(error_type=%s): its stored state may still contain changes made by that turn.",
                    _mask_session_id_for_log(session.session_id),
                    error_type,
                )
            raise

    def spawn_turn(
        self,
        session_id: str,
        user_message: str,
        metadata: dict[str, Any] | None = None,
    ) -> "asyncio.Task[AgentResponse]":
        """Start a turn as an independent task, outside any turn that is running.

        Meant for tools that need a follow-up turn for their own session: the new turn
        waits until the current turn of that session ends, then runs. It is not a nested
        call: **never await the returned task inside the turn that spawned it** (that turn
        would wait for a turn that waits for it). Await it, or read ``task.exception()``,
        after that turn ends if you need the result or its errors.

        The runner keeps a reference to the task until it finishes. Must be called while an
        event loop is running.

        ``run()`` waits for these turns before it returns, because it closes its event loop.
        See ``run()`` for the cases in which it cancels them and logs a warning instead.
        """
        context = contextvars.copy_context()
        context.run(_turn_lineage.set, ())
        context.run(_dispatch_limits.set, None)
        coro =self.run_async(session_id, user_message, metadata=metadata)
        task: asyncio.Task[AgentResponse] = context.run(asyncio.ensure_future, coro)
        self._spawned_turns.add(task)
        task.add_done_callback(self._spawned_turns.discard)
        follow_ups = _run_follow_ups.get(task.get_loop())
        if follow_ups is not None:
            follow_ups.add(task)
        return task

    def run(
        self,
        session_id: str,
        user_message: str,
        metadata: dict[str, Any] | None = None,
        *,
        turn_timeout: float | None = None,
    ) -> AgentResponse:
        """Synchronous convenience wrapper for run_async.

        ``turn_timeout`` is keyword-only and is passed unchanged to ``run_async()``.
        ``None`` (the default) sets no limit. Validation, when the limit starts, rollback,
        and ``TimeoutError`` are those of ``run_async()``.

        Each call runs on its own event loop inside its own ``async with runner:`` scope, so
        the turn's Gemini requests share one pooled client, closed before the call returns.
        Synchronous tools run in that loop's default executor, which closing the loop shuts
        down. If one is still running when ``turn_timeout`` expires, the turn is rolled back
        on time, but ``run()`` raises ``TimeoutError`` only once that tool finishes, so it can
        return well after the limit. On Python 3.12+ asyncio stops waiting after 300 seconds
        and emits a ``RuntimeWarning``; the session then stays fenced until the tool returns.

        Turns queued with ``spawn_turn()`` during the call are completed before it returns,
        including those queued by another follow-up. The response is still the first turn's.
        With ``turn_timeout``, the wait for all of them together is bounded by that same
        number of seconds, so ``run()`` can take about twice as long. ``run()`` stops waiting
        if that wait expires, if the first turn fails, or if it is interrupted (for example,
        by Ctrl-C): it cancels and rolls back the follow-ups still unfinished, and logs a
        ``WARNING``. Without ``turn_timeout``, follow-ups that never stop queueing others keep
        ``run()`` waiting indefinitely.

        ``run()`` then cancels any other background task and waits for its cleanup. A turn
        queued by such a cleanup completes only if it ends during that wait, for example
        because the cleanup awaits it; otherwise it is cancelled and counted in the
        ``WARNING``. After an interrupt it can be cancelled before it starts.

        Raises RuntimeError if called from a running event loop; use
        ``await runner.run_async(...)`` instead in that case.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            follow_ups = _FollowUps()
            try:
                return self._run_on_new_loop(
                    session_id,
                    user_message,
                    metadata=metadata,
                    turn_timeout=turn_timeout,
                    follow_ups=follow_ups,
                )
            finally:
                follow_ups.report()
        raise RuntimeError(
            "Runner.run() cannot be called from a running event loop. "
            "Use `await runner.run_async(...)` instead."
        )

    def _run_on_new_loop(
        self,
        session_id: str,
        user_message: str,
        metadata: dict[str, Any] | None,
        *,
        turn_timeout: float | None,
        follow_ups: _FollowUps,
    ) -> AgentResponse:
        """Run ``_run_in_own_scope()`` on a new event loop and close that loop.

        What ``asyncio.run`` does, but ``run()`` learns when the loop's teardown starts.
        """
        teardown = _LoopTeardown() if _TEARDOWN_OBSERVABLE else None
        if sys.version_info >= (3, 11):
            loop_runner = cast(_LoopRunner, asyncio.Runner())
        else:
            loop_runner = _LoopRunner()
        loop: asyncio.AbstractEventLoop | None = None
        try:
            with loop_runner:
                loop = loop_runner.get_loop()
                _run_follow_ups[loop] = follow_ups
                try:
                    return loop_runner.run(
                        self._run_in_own_scope(
                            session_id,
                            user_message,
                            metadata=metadata,
                            turn_timeout=turn_timeout,
                            teardown=teardown,
                            follow_ups=follow_ups,
                        )
                    )
                except BaseException:
                    # Closing loop_runner (the `with` exit) cancels exactly these tasks
                    # next, before the loop runs again.
                    if teardown is not None:
                        teardown.tasks = asyncio.all_tasks(loop)
                    raise
                finally:
                    follow_ups.start_loop_teardown()
        finally:
            # Not before the loop is closed: a task's cleanup may still queue a turn.
            if loop is not None:
                _run_follow_ups.pop(loop, None)

    async def _run_in_own_scope(
        self,
        session_id: str,
        user_message: str,
        metadata: dict[str, Any] | None,
        *,
        turn_timeout: float | None,
        teardown: _LoopTeardown | None,
        follow_ups: _FollowUps,
    ) -> AgentResponse:
        """One turn and its follow-ups inside their own ``async with runner:`` scope."""
        await self.__aenter__()
        try:
            turn_interrupted = False
            try:
                response = await self.run_async(
                    session_id,
                    user_message,
                    metadata=metadata,
                    turn_timeout=turn_timeout,
                )
                # Nothing can finish them once this loop is closed.
                await follow_ups.wait(turn_timeout)
            except BaseException as err:
                turn_interrupted = not isinstance(err, Exception)
                follow_ups.turn_failed = not turn_interrupted
                raise
            finally:
                follow_ups.start_closing()
                # The step asyncio.run performs next, done before the scope closes so that
                # nothing still uses the pooled client when it is closed.
                await _cancel_other_tasks(turn_interrupted, teardown)
                await follow_ups.cancel_late()
        except BaseException:
            try:
                await self.__aexit__(None, None, None)
            except Exception as err:
                # Keep the error the turn failed with; report this one.
                logger.error(f"Failed to close the runner's connection scope: {err!r}")
            raise
        await self.__aexit__(None, None, None)
        return response

    async def __aenter__(self) -> "Runner":
        """Open a connection-pooling scope for the running event loop.

        While the scope is open, Gemini requests the runner makes on this loop share one
        pooled HTTP client, so connections are reused across turns. Engines with their own
        ``http_client`` keep using it. Entering opens no connection. Scopes nest per loop,
        and scopes on other loops or threads are independent. The runner remains usable after
        the scope closes; requests then use a client per attempt again.
        """
        loop = asyncio.get_running_loop()
        with self._client_pools_lock:
            pool, depth = self._client_pools.get(loop) or (None, 0)
            self._client_pools[loop] = (pool or _ClientPool(), depth + 1)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the scope; the outermost exit on a loop closes that loop's pooled client.

        Requests that start afterwards use a client per attempt. Requests already using the
        pooled client finish first; nothing is cancelled. Exceptions from the ``async with``
        body propagate unchanged.
        """
        loop = asyncio.get_running_loop()
        with self._client_pools_lock:
            entry = self._client_pools.get(loop)
            if entry is None:
                raise RuntimeError(
                    "Runner.__aexit__() was called on an event loop without an open "
                    "`async with runner:` scope."
                )
            pool, depth = entry
            if depth > 1:
                self._client_pools[loop] = (pool, depth - 1)
                return
            del self._client_pools[loop]
            pool.stop_lending()
        await pool.aclose()

    def _client_pool_for_running_loop(self) -> _ClientPool | None:
        """The pool of the scope open on the running loop, if any."""
        loop = asyncio.get_running_loop()
        with self._client_pools_lock:
            entry = self._client_pools.get(loop)
        return entry[0] if entry is not None else None

    def __repr__(self) -> str:
        return (
            f"<Runner starting_agent={self.starting_agent.name!r} "
            f"registered_agents={list(self._agents_registry.keys())}>"
        )
