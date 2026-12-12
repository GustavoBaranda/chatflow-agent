"""Static type checks for ``chatflow_agent.testing`` (#274).

Checked in CI with ``python -m mypy --strict tests/type_checks``; pytest does
not collect this module. The step helpers, ``ScriptedEngine``, and its
attributes must stay precisely typed. If any of them regresses to ``Any``, the
``type: ignore[...]`` comments below become unused and ``--strict`` fails.
"""

from chatflow_agent import Agent, BaseEngine, EngineTurnResult, Message, ProviderError
from chatflow_agent.testing import (
    ScriptedCall,
    ScriptedEngine,
    ScriptExhaustedError,
    ScriptStep,
    call_tool,
    call_tools,
    fail,
    handoff_to,
    reply,
)


def custom(agent: Agent, history: list[Message]) -> EngineTurnResult:
    return EngineTurnResult(text=agent.name)


steps: list[ScriptStep] = [
    reply("hi"),
    call_tool("lookup", order_id="A-17"),
    call_tools(call_tool("a"), handoff_to("Billing", reason="refund")),
    handoff_to("Billing"),
    fail(ProviderError("quota")),
    custom,
]
engine = ScriptedEngine(steps)
same_engine: ScriptedEngine = engine.attach(Agent(name="Bot", instructions="x"))
as_base: BaseEngine = engine
remaining: int = engine.remaining
calls: list[ScriptedCall] = engine.calls
agent_name: str = calls[0].agent_name if calls else ""
exhausted: AssertionError = ScriptExhaustedError("Bot", 1)

bad_reply = reply(1)  # type: ignore[arg-type]
bad_fail = fail("boom")  # type: ignore[arg-type]
bad_batch = call_tools(reply("x"))  # type: ignore[arg-type]
bad_remaining: str = engine.remaining  # type: ignore[assignment]
