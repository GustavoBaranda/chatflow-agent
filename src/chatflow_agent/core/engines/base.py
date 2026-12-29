"""Base engine interfaces and standardized turn result for chatflow-agent."""

import copy
import hashlib
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from chatflow_agent.types import Message, Role, ToolCall

if TYPE_CHECKING:
    from chatflow_agent.core.agent import Agent


def _freeze_value(value: Any) -> Any:
    """Return a recursively immutable defensive copy of a JSON-like value."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_value(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze_value(item) for item in value)
    if isinstance(value, bytearray):
        return bytes(value)
    return value


def _freeze_usage_mapping(mapping: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return a recursively immutable defensive copy of a provider usage mapping."""
    return MappingProxyType({k: _freeze_value(v) for k, v in mapping.items()})


def _optional_non_negative_int(mapping: Mapping[str, Any], key: str) -> int | None:
    """Return ``mapping[key]`` if it is a non-negative non-bool int, otherwise ``None``."""
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


@dataclass(frozen=True, slots=True)
class TurnUsage:
    """Optional token usage metadata reported by an LLM provider for a single engine call.

    Fields omitted by the provider or reported with invalid values remain ``None``;
    no values (including ``total_tokens``) are synthesized or estimated. ``raw`` holds
    a recursively immutable defensive copy of the provider's usage payload when present.
    """

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    reasoning_tokens: int | None = None
    raw: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.raw is not None:
            if not isinstance(self.raw, Mapping):
                raise TypeError(
                    f"TurnUsage.raw must be a Mapping or None, got {type(self.raw).__name__}."
                )
            object.__setattr__(self, "raw", _freeze_usage_mapping(self.raw))


def system_prompt(instructions: str | None, history: list[Message]) -> str | None:
    """The agent's instructions followed by the Role.SYSTEM messages in history, in order.

    For providers that take one system prompt beside the messages (Anthropic, Gemini). The
    agent's instructions stay first; system messages added to the session later follow them.
    """
    parts = [instructions] if instructions else []
    parts += [msg.content for msg in history if msg.role == Role.SYSTEM and msg.content]
    return "\n\n".join(parts) or None


def replacement_tool_call_id(call_id: str) -> str:
    """The ID to send instead of a tool-call ID the provider would reject.

    After a handoff, the history may hold IDs another provider issued. The same ID always
    gives the same replacement, so a call and its result still match, and the replacement
    (``call_`` and 24 hex digits) is valid for every provider. The history keeps the original.
    """
    return "call_" + hashlib.sha256(call_id.encode("utf-8")).hexdigest()[:24]


class EngineTurnResult:
    """Standardized output from a single LLM evaluation turn."""

    def __init__(
        self,
        text: str | None = None,
        tool_calls: list[ToolCall] | None = None,
        raw_response: Any | None = None,
        *,
        usage: TurnUsage | None = None,
        provider_content: dict[str, Any] | None = None,
    ) -> None:
        self.text = text
        self.tool_calls = tool_calls or []
        self.raw_response = raw_response
        self.usage = usage
        self.provider_content: dict[str, Any] | None = (
            copy.deepcopy(provider_content) if provider_content is not None else None
        )

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0

    def __repr__(self) -> str:
        names = [c.name for c in self.tool_calls]
        return f"<EngineTurnResult text={self.text!r} tool_calls={names}>"


class BaseEngine(ABC):
    """Abstract base interface for all LLM provider engines."""

    @abstractmethod
    async def generate_turn_async(
        self,
        agent: "Agent",
        history: list[Message],
    ) -> EngineTurnResult:
        """Evaluate conversation history with the agent's tools and instructions."""
        raise NotImplementedError
