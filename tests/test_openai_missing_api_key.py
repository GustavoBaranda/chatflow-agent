"""OpenAIEngine fails before sending when an official endpoint has no key (#314).

Without ``api_key`` and without the provider's environment variable, a request to an
official cloud endpoint used to go out with no ``Authorization`` header. It now raises
``ProviderError`` naming the variable, and nothing is sent. An explicit ``api_key=""``,
local endpoints such as Ollama, and custom endpoints keep their current behavior.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines.openai_compatible import PROVIDER_PRESETS, OpenAIEngine
from chatflow_agent.core.memory import SessionStore
from chatflow_agent.core.runner import Runner
from chatflow_agent.exceptions import ConfigurationError, ProviderError
from chatflow_agent.types import Message, Role

# Every preset whose official endpoint is a cloud API that needs a key.
CLOUD_PRESETS = {
    name: preset["env_key"]
    for name, preset in PROVIDER_PRESETS.items()
    if preset["base_url"].startswith("https://")
}
ALL_ENV_KEYS = sorted({preset["env_key"] for preset in PROVIDER_PRESETS.values()})
OTHER_SECRET = "sk-other-provider-secret-value"


class _Recorder:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
        )

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=self.transport)


@pytest.fixture(autouse=True)
def _no_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ALL_ENV_KEYS:
        monkeypatch.delenv(name, raising=False)
    for name in PROVIDER_PRESETS:
        monkeypatch.delenv(f"{name.upper()}_BASE_URL", raising=False)


async def _generate(engine: OpenAIEngine) -> Any:
    agent = Agent(name="Bot", instructions="x", provider="openai", model="gpt-5.4-mini")
    return await engine.generate_turn_async(agent, [Message(role=Role.USER, content="hi")])


def test_the_cloud_presets_are_the_ones_expected() -> None:
    assert CLOUD_PRESETS == {
        "openai": "OPENAI_API_KEY",
        "grok": "XAI_API_KEY",
        "xai": "XAI_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
        "groq": "GROQ_API_KEY",
    }


# Missing key on an official endpoint ---------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "env_key"), sorted(CLOUD_PRESETS.items()))
async def test_missing_key_on_an_official_endpoint_raises_before_sending(
    provider: str, env_key: str
) -> None:
    recorder = _Recorder()
    engine = OpenAIEngine(provider=provider, http_client=recorder.client())

    with pytest.raises(ProviderError) as raised:
        await _generate(engine)

    assert recorder.requests == [], "nothing is sent without a key"
    message = str(raised.value)
    assert env_key in message
    assert message.startswith(f"{provider.upper()} API key is not configured")


@pytest.mark.asyncio
async def test_the_error_names_no_other_provider_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", OTHER_SECRET)
    recorder = _Recorder()
    engine = OpenAIEngine(provider="deepseek", http_client=recorder.client())

    with pytest.raises(ProviderError) as raised:
        await _generate(engine)

    assert recorder.requests == []
    assert "DEEPSEEK_API_KEY" in str(raised.value)
    assert OTHER_SECRET not in str(raised.value)


@pytest.mark.asyncio
async def test_runner_turn_fails_without_reaching_the_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The audit reproduction: an agent with provider="openai" and no key at all."""
    sent: list[str] = []

    async def no_network(self: Any, request: httpx.Request) -> httpx.Response:
        sent.append(str(request.url))
        raise AssertionError("a request was sent without an API key")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", no_network)
    agent = Agent(name="Bot", instructions="x", provider="openai", model="gpt-5.4-mini")
    store = SessionStore()
    runner = Runner(agent, session_store=store)

    async with runner:
        with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
            await runner.run_async("session", "first")

    assert sent == []
    session = store.get("session")
    assert session is None or session.history == []


# Unchanged behavior --------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "env_key"), sorted(CLOUD_PRESETS.items()))
async def test_the_environment_key_is_still_sent(
    monkeypatch: pytest.MonkeyPatch, provider: str, env_key: str
) -> None:
    monkeypatch.setenv(env_key, "sk-env-value")
    recorder = _Recorder()
    engine = OpenAIEngine(provider=provider, http_client=recorder.client())

    result = await _generate(engine)

    assert result.text == "ok"
    assert recorder.requests[0].headers["Authorization"] == "Bearer sk-env-value"


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", sorted(CLOUD_PRESETS))
async def test_explicit_empty_key_still_sends_no_credential(provider: str) -> None:
    recorder = _Recorder()
    engine = OpenAIEngine(provider=provider, api_key="", http_client=recorder.client())

    result = await _generate(engine)

    assert result.text == "ok"
    assert "Authorization" not in recorder.requests[0].headers


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["ollama", "gemma"])
async def test_ollama_without_a_key_is_unchanged(provider: str) -> None:
    recorder = _Recorder()
    engine = OpenAIEngine(provider=provider, http_client=recorder.client())

    result = await _generate(engine)

    assert result.text == "ok"
    assert recorder.requests[0].headers["Authorization"] == "Bearer ollama"


@pytest.mark.asyncio
async def test_local_custom_endpoint_without_a_key_is_unchanged() -> None:
    recorder = _Recorder()
    engine = OpenAIEngine(
        provider="openai", base_url="http://localhost:8000/v1", http_client=recorder.client()
    )

    result = await _generate(engine)

    assert result.text == "ok"
    assert len(recorder.requests) == 1


@pytest.mark.asyncio
async def test_remote_custom_endpoint_with_an_explicit_key_is_unchanged() -> None:
    recorder = _Recorder()
    engine = OpenAIEngine(
        provider="openai",
        base_url="https://gateway.example.test/v1",
        api_key="",
        http_client=recorder.client(),
    )

    result = await _generate(engine)

    assert result.text == "ok"
    assert "Authorization" not in recorder.requests[0].headers


def test_remote_custom_endpoint_without_a_key_still_fails_at_construction() -> None:
    with pytest.raises(ConfigurationError, match="without an explicit api_key"):
        OpenAIEngine(provider="openai", base_url="https://gateway.example.test/v1")
