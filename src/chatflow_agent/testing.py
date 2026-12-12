"""Deterministic test doubles for chatflow-agent.

``ScriptedEngine`` replays a fixed script of model turns, so an application can test its
agents' tool calls, handoffs, and error handling through a real ``Runner`` without calling
a provider. It has no dependency beyond the core install and does not import a test
framework.

Example::

    from chatflow_agent.testing import ScriptedEngine, call_tool, handoff_to, reply

    engine = ScriptedEngine([
        call_tool("get_order", order_id="A-17"),
        handoff_to("Billing"),
        reply("Your refund is on its way."),
    ]).attach(triage, billing)

``attach()`` sets the engine on each agent. An engine attached to an agent takes precedence
over the agent's ``provider`` and ``base_url`` and over ``Runner(engine=...)``, so no request
reaches a provider. Passing the engine only to ``Runner(engine=...)`` is not enough when an
agent sets ``provider`` or ``base_url``.

Steps are consumed in call order, across all agents and sessions that share the engine. Use
one engine per session when turns of different sessions run concurrently.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines.base import BaseEngine, EngineTurnResult
from chatflow_agent.types import Message, ToolCall

__all__ = [
    "ScriptExhaustedError",
    "ScriptStep",
    "ScriptedCall",
    "ScriptedEngine",
    "call_tool",
    "call_tools",
    "fail",
    "handoff_to",
    "reply",
]


@dataclass(frozen=True)
class _Reply:
    text: str


@dataclass(frozen=True)
class _ToolCallStep:
    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class _HandoffStep:
    agent_name: str
    reason: str | None


@dataclass(frozen=True)
class _ToolCallsStep:
    calls: tuple[_ToolCallStep | _HandoffStep, ...]


@dataclass(frozen=True)
class _Fail:
    error: BaseException


ScriptStep = (
    _Reply
    | _ToolCallStep
    | _HandoffStep
    | _ToolCallsStep
    | _Fail
    | Callable[[Agent, list[Message]], EngineTurnResult]
)
"""One model turn of a script: a step helper's result, or a callable ``(agent, history)``
that returns an ``EngineTurnResult``."""

_STEP_TYPES = (_Reply, _ToolCallStep, _HandoffStep, _ToolCallsStep, _Fail)


def reply(text: str) -> _Reply:
    """A model turn that answers with ``text`` and requests no tool."""
    if not isinstance(text, str):
        raise TypeError(f"reply() text must be a str, got {type(text).__name__}.")
    return _Reply(text)


def call_tool(tool_name: str, /, **args: Any) -> _ToolCallStep:
    """A model turn that calls ``tool_name`` with ``args``.

    ``tool_name`` is positional-only, so a tool parameter may itself be called ``tool_name``.
    The tool runs for real through ``Runner``, including argument validation.
    """
    if not isinstance(tool_name, str) or not tool_name:
        raise TypeError("call_tool() tool_name must be a non-empty str.")
    return _ToolCallStep(tool_name, dict(args))


def handoff_to(agent_name: str, reason: str | None = None) -> _HandoffStep:
    """A model turn that calls the current agent's handoff tool for ``agent_name``.

    The tool name is resolved when the step runs, against the agent active at that moment,
    so handoff tool names disambiguated by ``Agent`` are handled.
    """
    if not isinstance(agent_name, str) or not agent_name:
        raise TypeError("handoff_to() agent_name must be a non-empty str.")
    if reason is not None and not isinstance(reason, str):
        raise TypeError("handoff_to() reason must be a str or None.")
    return _HandoffStep(agent_name, reason)


def call_tools(*calls: _ToolCallStep | _HandoffStep) -> _ToolCallsStep:
    """A model turn that requests several calls at once, in order.

    Each argument is a ``call_tool(...)`` or ``handoff_to(...)`` step.
    """
    if not calls:
        raise TypeError("call_tools() needs at least one call_tool(...) or handoff_to(...).")
    for call in calls:
        if not isinstance(call, (_ToolCallStep, _HandoffStep)):
            raise TypeError(
                "call_tools() accepts only call_tool(...) and handoff_to(...) steps, "
                f"got {type(call).__name__}."
            )
    return _ToolCallsStep(tuple(calls))


def fail(error: BaseException) -> _Fail:
    """A model turn that raises ``error`` from ``generate_turn_async()``.

    Use it for provider failures, for example ``fail(ProviderError("quota"))``.
    """
    if not isinstance(error, BaseException):
        raise TypeError(f"fail() needs an exception instance, got {type(error).__name__}.")
    return _Fail(error)


@dataclass(frozen=True)
class ScriptedCall:
    """One call to ``ScriptedEngine.generate_turn_async()``.

    ``history`` is a deep copy of the history the engine received, so later turns do not
    change it.
    """

    agent_name: str
    history: list[Message]


class ScriptExhaustedError(AssertionError):
    """Raised when a ``ScriptedEngine`` is called after its last step.

    It is an ``AssertionError``, so test runners report it as a test failure.
    """

    def __init__(self, agent_name: str, step_count: int) -> None:
        super().__init__(
            f"ScriptedEngine has no step left for agent '{agent_name}': "
            f"the script had {step_count} step(s), and all of them were used."
        )
        self.agent_name = agent_name
        self.step_count = step_count


def _handoff_tool_name(agent: Agent, target_name: str) -> str:
    """The name of ``agent``'s handoff tool for ``target_name``.

    ``Agent.get_all_tools()`` returns the agent's own tools followed by one handoff tool
    per entry of ``agent.handoffs``, in that order; the names are paired by position.
    """
    all_tools = agent.get_all_tools()
    handoff_tools = all_tools[len(agent.tools) :]
    if len(handoff_tools) != len(agent.handoffs):
        raise RuntimeError(
            "Agent.get_all_tools() no longer lists one handoff tool per handoff after the "
            "agent's own tools; ScriptedEngine cannot resolve handoff tool names."
        )
    for peer, handoff_tool in zip(agent.handoffs, handoff_tools, strict=True):
        if peer.name == target_name:
            return handoff_tool.name
    available = ", ".join(repr(peer.name) for peer in agent.handoffs) or "none"
    raise ValueError(
        f"handoff_to({target_name!r}): agent '{agent.name}' has no handoff to that agent "
        f"(its handoffs: {available})."
    )


class ScriptedEngine(BaseEngine):
    """A ``BaseEngine`` that replays a fixed script of model turns.

    Each call to ``generate_turn_async()`` records the agent and a copy of the history in
    ``calls``, then runs the next step. Tool call ids are ``call_1``, ``call_2``, ... per
    engine. A call after the last step raises ``ScriptExhaustedError``.
    """

    def __init__(self, steps: Iterable[ScriptStep]) -> None:
        script = list(steps)
        for index, step in enumerate(script):
            if not isinstance(step, _STEP_TYPES) and not callable(step):
                raise TypeError(
                    f"ScriptedEngine step {index} is a {type(step).__name__}; use reply(), "
                    "call_tool(), call_tools(), handoff_to(), fail(), or a callable."
                )
        self._steps = script
        self._position = 0
        self._call_counter = 0
        self.calls: list[ScriptedCall] = []

    @property
    def remaining(self) -> int:
        """How many steps have not been used yet."""
        return len(self._steps) - self._position

    def attach(self, *agents: Agent) -> "ScriptedEngine":
        """Set this engine on each agent and return the engine."""
        for agent in agents:
            if not isinstance(agent, Agent):
                raise TypeError(f"attach() expects Agent instances, got {type(agent).__name__}.")
            agent.engine = self
        return self

    def _tool_call(self, name: str, args: dict[str, Any]) -> ToolCall:
        self._call_counter += 1
        return ToolCall(id=f"call_{self._call_counter}", name=name, args=dict(args))

    def _resolve_call(self, agent: Agent, step: _ToolCallStep | _HandoffStep) -> ToolCall:
        if isinstance(step, _ToolCallStep):
            return self._tool_call(step.name, step.args)
        args = {} if step.reason is None else {"reason": step.reason}
        return self._tool_call(_handoff_tool_name(agent, step.agent_name), args)

    async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
        self.calls.append(
            ScriptedCall(
                agent_name=agent.name,
                history=[message.model_copy(deep=True) for message in history],
            )
        )
        if self._position >= len(self._steps):
            raise ScriptExhaustedError(agent.name, len(self._steps))
        step = self._steps[self._position]
        self._position += 1

        if isinstance(step, _Reply):
            return EngineTurnResult(text=step.text)
        if isinstance(step, (_ToolCallStep, _HandoffStep)):
            return EngineTurnResult(tool_calls=[self._resolve_call(agent, step)])
        if isinstance(step, _ToolCallsStep):
            return EngineTurnResult(
                tool_calls=[self._resolve_call(agent, call) for call in step.calls]
            )
        if isinstance(step, _Fail):
            raise step.error
        result = step(agent, history)
        if not isinstance(result, EngineTurnResult):
            raise TypeError(
                "A ScriptedEngine callable step must return an EngineTurnResult, "
                f"got {type(result).__name__}."
            )
        return result
