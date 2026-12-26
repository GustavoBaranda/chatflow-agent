"""Engine factory and dynamic resolver for multi-provider agent swarms."""

from typing import TYPE_CHECKING

from chatflow_agent.core.engines.anthropic import AnthropicEngine
from chatflow_agent.core.engines.base import BaseEngine
from chatflow_agent.core.engines.gemini import GeminiEngine, _clean_key
from chatflow_agent.core.engines.openai_compatible import (
    PROVIDER_PRESETS,
    OpenAIEngine,
    _is_official_endpoint,
)
from chatflow_agent.exceptions import ConfigurationError

if TYPE_CHECKING:
    from chatflow_agent.core.agent import Agent

_GEMINI_PROVIDERS: frozenset[str] = frozenset({"gemini", "google"})
_ANTHROPIC_PROVIDERS: frozenset[str] = frozenset({"anthropic", "claude"})
_OPENAI_COMPATIBLE_PROVIDERS: frozenset[str] = frozenset(PROVIDER_PRESETS.keys())
_ALL_SUPPORTED_PROVIDERS: frozenset[str] = (
    _GEMINI_PROVIDERS | _ANTHROPIC_PROVIDERS | _OPENAI_COMPATIBLE_PROVIDERS
)

_OPENAI_COMPATIBLE_PREFIXES = (
    "gpt-", "o1", "o3", "chatgpt-", "text-embedding-", "dall-e"
)
_CLAUDE_PREFIXES = ("claude-",)
_OLLAMA_PREFIXES = ("gemma", "llama", "mistral", "qwen", "phi")
_DEEPSEEK_PREFIXES = ("deepseek-",)


def _provider_for_official_base_url(base_url: str) -> str:
    """Return the preset whose official endpoint is exactly base_url, else "openai".

    The provider decides which environment key OpenAIEngine may read, so a
    base_url only selects a provider when it is that provider's official endpoint.
    Any other URL keeps "openai", whose engine then requires an explicit api_key
    (or applies the local-endpoint rule).
    """
    for name, preset in PROVIDER_PRESETS.items():
        if _is_official_endpoint(base_url, preset["base_url"]):
            return name
    return "openai"


def _gemini_engine_with_key(engine: GeminiEngine, api_key: str) -> GeminiEngine:
    """A GeminiEngine like ``engine`` that sends ``api_key``; every other setting is kept."""
    return GeminiEngine(
        api_key=api_key,
        timeout_seconds=engine.timeout_seconds,
        max_retries=engine.max_retries,
        base_delay=engine.base_delay,
        max_delay=engine.max_delay,
        http_client=engine._external_client,
        api_key_in_query=engine.api_key_in_query,
    )


def _validate_model_for_engine(agent: "Agent", engine: BaseEngine) -> None:
    """Reject OpenAI/Anthropic engines when the agent omitted ``model``."""
    if isinstance(engine, (OpenAIEngine, AnthropicEngine)) and not getattr(
        agent, "_model_explicit", True
    ):
        from chatflow_agent.core.agent import DEFAULT_GEMINI_MODEL

        engine_name = (
            "AnthropicEngine" if isinstance(engine, AnthropicEngine) else "OpenAIEngine"
        )
        raise ConfigurationError(
            f"Agent {agent.name!r} uses {engine_name} without an explicit 'model'. "
            f"Pass model='...' with a model served by that provider; the default "
            f"{DEFAULT_GEMINI_MODEL!r} is a Gemini model."
        )


def resolve_engine(
    agent: "Agent",
    default_engine: BaseEngine | None = None,
    *,
    prefer_default_engine: bool = False,
) -> BaseEngine:
    """Automatically resolve the appropriate LLM engine for an agent.

    Resolution order:
    1. agent.engine if explicitly attached.
    2. agent.provider if explicitly set (gemini, openai, grok, xai, ollama, gemma, anthropic, claude, deepseek).
    3. agent.base_url if a custom connection endpoint is set on agent.
    4. default_engine when it was explicitly supplied by the caller
       (``prefer_default_engine=True``). A deliberate caller choice must win over
       the model-name heuristics below.
    5. Heuristic matching on the agent.model name prefix when it names a concrete
       non-Gemini provider. These take precedence over a generic fallback
       ``default_engine`` so that a model such as ``claude-sonnet-4-6`` or
       ``deepseek-chat`` is not silently routed to the default (Gemini) engine.
    6. default_engine if provided (e.g. from Runner or test mock). Applies to
       Gemini models and to models without a recognizable provider prefix. If
       agent.api_key is set and default_engine is a plain GeminiEngine, a copy of
       it that uses agent.api_key is returned instead.
    7. Default GeminiEngine.

    agent.api_key never selects a provider by itself: it is the key of the engine
    that steps 2, 3, 5 or 7 select, and at step 6 only when default_engine is a plain
    GeminiEngine (any other default_engine is returned unchanged). It does not
    replace an engine attached to the agent (step 1) or supplied explicitly by the
    caller (step 4).
    """
    # 1. Custom engine explicitly on agent
    if hasattr(agent, "engine") and agent.engine is not None:
        if not isinstance(agent.engine, BaseEngine):
            raise ConfigurationError(
                f"Agent 'engine' must be an instance of BaseEngine or None, got {type(agent.engine).__name__}."
            )
        _validate_model_for_engine(agent, agent.engine)
        return agent.engine

    raw_provider = getattr(agent, "provider", None)
    api_key = getattr(agent, "api_key", None)
    base_url = getattr(agent, "base_url", None)
    model = (getattr(agent, "model", None) or "").lower()

    # 2. Provider explicit match or validation
    if raw_provider is not None:
        if not isinstance(raw_provider, str):
            raise ConfigurationError(
                f"Agent 'provider' must be a string or None, got {type(raw_provider).__name__}."
            )
        clean_provider = raw_provider.strip().lower()
        if not clean_provider:
            raise ConfigurationError("Agent 'provider' cannot be an empty or whitespace-only string.")
        if clean_provider not in _ALL_SUPPORTED_PROVIDERS:
            supported_list = ", ".join(sorted(_ALL_SUPPORTED_PROVIDERS))
            raise ConfigurationError(
                f"Unsupported provider {raw_provider!r}. Supported providers are: {supported_list}."
            )
        if clean_provider in _GEMINI_PROVIDERS:
            if base_url:
                raise ConfigurationError(
                    f"Provider {raw_provider!r} does not support a custom 'base_url'. "
                    "To configure a custom endpoint for Gemini, set the GOOGLE_GEMINI_BASE_URL environment variable."
                )
            return GeminiEngine(api_key=api_key)

        if clean_provider in _ANTHROPIC_PROVIDERS:
            return AnthropicEngine(api_key=api_key, base_url=base_url or "https://api.anthropic.com/v1")

        if clean_provider in _OPENAI_COMPATIBLE_PROVIDERS:
            return OpenAIEngine(api_key=api_key, base_url=base_url, provider=clean_provider)

    # 3. Agent has custom base_url without provider. An official
    #    endpoint (e.g. DeepSeek's) selects its own provider and environment key;
    #    OPENAI_API_KEY is never assumed for another host.
    if base_url:
        return OpenAIEngine(
            api_key=api_key,
            base_url=base_url,
            provider=_provider_for_official_base_url(base_url),
        )

    # 4. An explicitly supplied engine (e.g. ``Runner(engine=...)``) is a
    #    deliberate caller choice, so it wins over the model-prefix heuristics.
    if prefer_default_engine and default_engine is not None:
        _validate_model_for_engine(agent, default_engine)
        return default_engine

    # 5. Model prefix heuristics for a concrete non-Gemini provider. A model name
    #    that identifies a specific provider is more precise than a generic
    #    fallback engine, so it must win over ``default_engine`` below.
    if any(model.startswith(p) for p in _CLAUDE_PREFIXES):
        return AnthropicEngine(api_key=api_key, base_url=base_url or "https://api.anthropic.com/v1")

    if any(model.startswith(p) for p in _OPENAI_COMPATIBLE_PREFIXES):
        return OpenAIEngine(api_key=api_key, base_url=base_url, provider="openai")

    if model.startswith("grok"):
        return OpenAIEngine(api_key=api_key, base_url=base_url, provider="grok")

    if any(model.startswith(p) for p in _DEEPSEEK_PREFIXES):
        return OpenAIEngine(api_key=api_key, base_url=base_url, provider="deepseek")

    if any(model.startswith(p) for p in _OLLAMA_PREFIXES):
        return OpenAIEngine(api_key=api_key, base_url=base_url, provider="ollama")

    # 6. Fallback engine for Gemini models and unrecognized models (e.g. the
    #    engine Runner builds from its ``api_key``). Respect it as-is, except that
    #    an api_key set on the agent replaces the key of a plain GeminiEngine: the
    #    provider stays Gemini. Subclasses (custom engines, mocks) are kept unchanged.
    if default_engine is not None:
        agent_key = _clean_key(api_key)
        if (
            agent_key is not None
            and type(default_engine) is GeminiEngine
            and agent_key != default_engine.api_key
        ):
            return _gemini_engine_with_key(default_engine, agent_key)
        _validate_model_for_engine(agent, default_engine)
        return default_engine

    # 7. Ultimate fallback: a Gemini engine.
    return GeminiEngine(api_key=api_key)
