"""Static type checks for TurnUsage and EngineTurnResult.usage (#264)."""

from collections.abc import Mapping
from typing import Any

from chatflow_agent import EngineTurnResult, TurnUsage
from chatflow_agent.core.engines import EngineTurnResult as CoreEngineTurnResult
from chatflow_agent.core.engines import TurnUsage as CoreTurnUsage


def _check_usage_types() -> None:
    u1: TurnUsage = TurnUsage()
    u2: CoreTurnUsage = CoreTurnUsage(
        input_tokens=10,
        output_tokens=20,
        total_tokens=30,
        reasoning_tokens=5,
        raw={"cached": 2},
    )
    r1: EngineTurnResult = EngineTurnResult(text="hello")
    r2: CoreEngineTurnResult = CoreEngineTurnResult(text="hi", usage=u2)

    usage: TurnUsage | None = r1.usage
    if usage is not None:
        _inp: int | None = usage.input_tokens
        _out: int | None = usage.output_tokens
        _tot: int | None = usage.total_tokens
        _rea: int | None = usage.reasoning_tokens
        _raw: Mapping[str, Any] | None = usage.raw
        _ = (_inp, _out, _tot, _rea, _raw)

    _ = (u1, r2)
