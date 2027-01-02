"""Agent abstraction and peer handoff orchestration for chatflow-agent."""

import hashlib
import re
import unicodedata
from collections.abc import Callable
from typing import Any, overload

from chatflow_agent.core.engines.base import BaseEngine
from chatflow_agent.core.engines.factory import _ALL_SUPPORTED_PROVIDERS, _GEMINI_PROVIDERS
from chatflow_agent.core.engines.openai_compatible import _redact_url
from chatflow_agent.core.tools import Tool
from chatflow_agent.exceptions import ConfigurationError
from chatflow_agent.types import Handoff

# Model used when an Agent targets Gemini (no provider and no base_url, or a Gemini
# provider) and omits ``model``. Other providers and custom endpoints require ``model``.
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

_MAX_TOOL_NAME_LEN = 60
_HANDOFF_PREFIX = "transfer_to_"


def _sanitize_tool_name(name: str) -> str:
    """Convert an agent name into a valid tool identifier.

    Accented Latin characters are transliterated via NFKD normalization.
    Names that yield no ASCII alphanumeric content (non-Latin scripts, emojis)
    fall back to a deterministic hash so the result is never empty.
    The full tool name is capped at 60 characters and matches
    ``^[a-zA-Z_][a-zA-Z0-9_]*$``.
    """
    stripped = name.strip()
    normalized = unicodedata.normalize("NFKD", stripped)
    without_marks = "".join(c for c in normalized if not unicodedata.combining(c))
    clean = re.sub(r"[^a-zA-Z0-9_]", "_", without_marks.lower())
    clean = re.sub(r"_+", "_", clean).strip("_")

    if not clean:
        digest = hashlib.sha256(stripped.encode("utf-8")).hexdigest()[:12]
        clean = f"u{digest}"

    max_clean_len = _MAX_TOOL_NAME_LEN - len(_HANDOFF_PREFIX)
    if len(clean) > max_clean_len:
        clean = clean[:max_clean_len].rstrip("_")
        if not clean:
            digest = hashlib.sha256(stripped.encode("utf-8")).hexdigest()[:12]
            clean = f"u{digest}"[:max_clean_len]

    return f"{_HANDOFF_PREFIX}{clean}"


def _allocate_tool_name(base_name: str, used: set[str]) -> str:
    """Return ``base_name`` or a disambiguated variant absent from ``used``."""
    if base_name not in used:
        return base_name

    counter = 2
    while True:
        suffix = f"_{counter}"
        max_base_len = _MAX_TOOL_NAME_LEN - len(suffix)
        candidate = base_name[:max_base_len].rstrip("_") + suffix
        if candidate not in used:
            return candidate
        counter += 1


def _validate_handoff_description(handoff_description: str | None) -> None:
    """Validate ``Agent.handoff_description``."""
    if handoff_description is None:
        return
    if not isinstance(handoff_description, str):
        raise ConfigurationError(
            "Agent 'handoff_description' must be a string or None, "
            f"got {type(handoff_description).__name__}."
        )
    if not handoff_description.strip():
        raise ConfigurationError(
            "Agent 'handoff_description' cannot be an empty or whitespace-only string."
        )


class Agent:
    """Represents an autonomous specialized agent with its own tools and peer handoffs."""

    def __init__(
        self,
        name: str,
        instructions: str | Callable[[], str],
        model: str | None = None,
        tools: list[Tool | Callable[..., Any]] | None = None,
        handoffs: list["Agent"] | None = None,
        provider: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        engine: BaseEngine | None = None,
        *,
        handoff_description: str | None = None,
    ) -> None:
        if not name or not name.strip():
            raise ValueError("Agent name must be a non-empty string.")
        if engine is not None and not isinstance(engine, BaseEngine):
            raise ConfigurationError(
                f"Agent 'engine' must be an instance of BaseEngine or None, got {type(engine).__name__}."
            )
        if provider is not None:
            if not isinstance(provider, str):
                raise ConfigurationError(
                    f"Agent 'provider' must be a string or None, got {type(provider).__name__}."
                )
            clean_provider = provider.strip().lower()
            if not clean_provider:
                raise ConfigurationError("Agent 'provider' cannot be an empty or whitespace-only string.")
            if clean_provider not in _ALL_SUPPORTED_PROVIDERS:
                supported_list = ", ".join(sorted(_ALL_SUPPORTED_PROVIDERS))
                raise ConfigurationError(
                    f"Unsupported provider {provider!r}. Supported providers are: {supported_list}."
                )
            if clean_provider in _GEMINI_PROVIDERS and base_url:
                raise ConfigurationError(
                    f"Provider {provider!r} does not support a custom 'base_url'. "
                    "To configure a custom endpoint for Gemini, set the GOOGLE_GEMINI_BASE_URL environment variable."
                )
        if base_url is not None:
            if not isinstance(base_url, str):
                raise ConfigurationError(
                    f"Agent 'base_url' must be a string or None, got {type(base_url).__name__}."
                )
            if not base_url.strip():
                raise ConfigurationError("Agent 'base_url' cannot be an empty or whitespace-only string.")
        if model is None:
            if base_url is not None:
                raise ConfigurationError(
                    f"Agent {name!r} sets base_url {_redact_url(base_url)!r} but no 'model'. "
                    "Pass model='...' with the name of a model that endpoint serves."
                )
            if provider is not None and provider.strip().lower() not in _GEMINI_PROVIDERS:
                raise ConfigurationError(
                    f"Agent {name!r} uses provider {provider!r} but no 'model'. "
                    f"Pass model='...' with a model of that provider; the default "
                    f"{DEFAULT_GEMINI_MODEL!r} is a Gemini model."
                )
            model = DEFAULT_GEMINI_MODEL
        _validate_handoff_description(handoff_description)
        self.name = name
        self.instructions = instructions
        self.model: str = model
        self.provider = provider
        self.base_url = base_url
        self.api_key = api_key
        self.engine: BaseEngine | None = engine
        self.handoff_description: str | None = handoff_description
        self.tools: list[Tool] = []
        self.handoffs: list[Agent] = []

        if tools:
            for t in tools:
                self.add_tool(t)

        if handoffs:
            for h in handoffs:
                self.add_handoff(h)

    def get_instructions(self) -> str:
        """Resolve and return the system instructions."""
        if callable(self.instructions):
            return self.instructions()
        return self.instructions

    def add_tool(
        self,
        tool_or_callable: Tool | Callable[..., Any],
        *,
        validate_args: bool | None = None,
    ) -> Tool:
        """Register a tool or callable to this agent."""
        if isinstance(tool_or_callable, Tool):
            if validate_args is not None and validate_args != tool_or_callable.validate_args:
                # Never mutate the caller's Tool instance: create an independently
                # configured copy preserving metadata, schema and execution behavior.
                t = tool_or_callable.clone(validate_args=validate_args)
            else:
                t = tool_or_callable
        else:
            effective_validate_args = True if validate_args is None else validate_args
            t = Tool(tool_or_callable, validate_args=effective_validate_args)

        # Avoid duplicate tools by name
        self.tools = [existing for existing in self.tools if existing.name != t.name]
        self.tools.append(t)
        return t

    @overload
    def tool(
        self,
        name_or_func: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        validate_args: bool = True,
    ) -> Tool: ...

    @overload
    def tool(
        self,
        name_or_func: str | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
        validate_args: bool = True,
    ) -> Callable[[Callable[..., Any]], Tool]: ...

    def tool(
        self,
        name_or_func: str | Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
        validate_args: bool = True,
    ) -> Tool | Callable[[Callable[..., Any]], Tool]:
        """Decorator to register a tool directly onto this agent instance.

        Usage:
            @agent.tool
            def query_db(id: int) -> dict: ...

            @agent.tool(name="custom_query", description="Fetch db row")
            def query_db(id: int) -> dict: ...
        """
        if callable(name_or_func):
            t = Tool(name_or_func, validate_args=validate_args)
            self.add_tool(t)
            return t

        def decorator(fn: Callable[..., Any]) -> Tool:
            tool_name = name or (name_or_func if isinstance(name_or_func, str) else None)
            t = Tool(
                fn,
                name=tool_name,
                description=description,
                validate_args=validate_args,
            )
            self.add_tool(t)
            return t

        return decorator

    def add_handoff(self, target_agent: "Agent") -> None:
        """Register a peer agent to which this agent can hand off dialogue."""
        if target_agent.name == self.name:
            raise ValueError(f"Agent '{self.name}' cannot register a handoff to itself.")

        # Avoid duplicates
        self.handoffs = [h for h in self.handoffs if h.name != target_agent.name]
        self.handoffs.append(target_agent)

    def _create_handoff_tool(self, target_agent: "Agent", tool_name: str) -> Tool:
        """Generate a synthetic routing tool that transfers control to target_agent."""
        _validate_handoff_description(target_agent.handoff_description)
        if target_agent.handoff_description is not None:
            desc = target_agent.handoff_description
        else:
            desc = f"Hand off the dialogue to '{target_agent.name}'."

        def handoff_executor(reason: str | None = None) -> Handoff:
            """Transfer the conversation to another specialized agent."""
            return Handoff(
                target_agent_name=target_agent.name,
                reason=reason,
            )

        return Tool(func=handoff_executor, name=tool_name, description=desc)

    def get_all_tools(self) -> list[Tool]:
        """Combine user tools with handoff tools, disambiguating name collisions."""
        combined: list[Tool] = list(self.tools)
        tool_names = {t.name for t in combined}
        for peer in self.handoffs:
            base_name = _sanitize_tool_name(peer.name)
            tool_name = _allocate_tool_name(base_name, tool_names)
            combined.append(self._create_handoff_tool(peer, tool_name))
            tool_names.add(tool_name)
        return combined

    def __repr__(self) -> str:
        return (
            f"<Agent name={self.name!r} model={self.model!r} "
            f"tools={len(self.tools)} handoffs={len(self.handoffs)}>"
        )
