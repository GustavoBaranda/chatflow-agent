"""An Agent without ``model`` uses the Gemini default only when it targets Gemini (#296)."""

from __future__ import annotations

from pathlib import Path

import pytest

from chatflow_agent import Agent, ConfigurationError, Runner, SessionStore, SQLiteSessionStore
from chatflow_agent.core.agent import DEFAULT_GEMINI_MODEL
from chatflow_agent.core.engines.openai_compatible import PROVIDER_PRESETS
from chatflow_agent.testing import ScriptedEngine, reply

NON_GEMINI_PROVIDERS = [
    "openai",
    "grok",
    "xai",
    "anthropic",
    "claude",
    "deepseek",
    "groq",
    "ollama",
    "gemma",
]


@pytest.mark.parametrize("provider", NON_GEMINI_PROVIDERS)
def test_non_gemini_provider_without_model_raises(provider: str) -> None:
    with pytest.raises(ConfigurationError) as exc_info:
        Agent(name="A", instructions="x", provider=provider)

    message = str(exc_info.value)
    assert repr(provider) in message
    assert "model" in message


def test_provider_name_is_reported_as_given() -> None:
    with pytest.raises(ConfigurationError, match="'  OpenAI  '"):
        Agent(name="A", instructions="x", provider="  OpenAI  ")


def test_base_url_without_model_raises_and_names_the_endpoint() -> None:
    with pytest.raises(ConfigurationError) as exc_info:
        Agent(name="A", instructions="x", base_url="https://llm.example.com/v1")

    message = str(exc_info.value)
    assert "https://llm.example.com/v1" in message
    assert "model" in message


def test_base_url_error_does_not_echo_credentials() -> None:
    with pytest.raises(ConfigurationError) as exc_info:
        Agent(
            name="A",
            instructions="x",
            base_url="https://user:s3cret-pass@llm.example.com/v1?key=s3cret-query",
        )

    message = str(exc_info.value)
    assert "https://llm.example.com/v1" in message
    assert "s3cret-pass" not in message
    assert "s3cret-query" not in message


@pytest.mark.parametrize("provider", NON_GEMINI_PROVIDERS)
def test_non_gemini_provider_with_base_url_and_no_model_raises(provider: str) -> None:
    with pytest.raises(ConfigurationError, match="model"):
        Agent(name="A", instructions="x", provider=provider, base_url="http://localhost:9999/v1")


@pytest.mark.parametrize("provider", [None, "gemini", "google", "Gemini", " GOOGLE "])
def test_gemini_or_no_provider_uses_default_model(provider: str | None) -> None:
    agent = Agent(name="A", instructions="x", provider=provider)
    assert agent.model == DEFAULT_GEMINI_MODEL
    assert isinstance(agent.model, str)


@pytest.mark.parametrize("provider", [*NON_GEMINI_PROVIDERS, "gemini", "google", None])
def test_explicit_model_is_kept_by_keyword(provider: str | None) -> None:
    agent = Agent(name="A", instructions="x", model="my-model-1", provider=provider)
    assert agent.model == "my-model-1"


def test_explicit_model_is_kept_positionally() -> None:
    agent = Agent("A", "x", "my-positional-model", provider="openai")
    assert agent.model == "my-positional-model"
    assert agent.provider == "openai"


def test_explicit_model_with_base_url_is_kept() -> None:
    agent = Agent(name="A", instructions="x", model="local-model", base_url="http://localhost:8000/v1")
    assert agent.model == "local-model"


def test_gemini_provider_with_base_url_keeps_its_existing_error() -> None:
    with pytest.raises(ConfigurationError, match="does not support a custom 'base_url'"):
        Agent(name="A", instructions="x", provider="gemini", base_url="https://proxy.example.com/v1")


def test_unsupported_provider_keeps_its_existing_error() -> None:
    with pytest.raises(ConfigurationError, match="Unsupported provider"):
        Agent(name="A", instructions="x", provider="mistral")


@pytest.mark.asyncio
async def test_scripted_engine_works_without_model() -> None:
    agent = Agent(name="A", instructions="x")
    ScriptedEngine([reply("hello")]).attach(agent)
    runner = Runner(starting_agent=agent, session_store=SessionStore())
    result = await runner.run_async("s", "hi")
    assert result.content == "hello"


def test_provider_presets_have_no_unused_default_model() -> None:
    assert all("default_model" not in preset for preset in PROVIDER_PRESETS.values())


def test_sqlite_placeholder_agent_uses_default_model(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    original = Agent(name="Stored", instructions="x", model="explicit-model")
    with SQLiteSessionStore(db) as store:
        store.get_or_create("s", original)
    with SQLiteSessionStore(db) as reopened:
        session = reopened.get("s")
        assert session is not None
        assert session.active_agent.name == "Stored"
        assert session.active_agent.model == DEFAULT_GEMINI_MODEL


def test_default_gemini_model_is_a_current_model() -> None:
    # gemini-2.5-flash was shut down on 2026-12-01 (#304).
    assert DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"
    assert Agent(name="A", instructions="x").model == "gemini-3.5-flash-lite"
