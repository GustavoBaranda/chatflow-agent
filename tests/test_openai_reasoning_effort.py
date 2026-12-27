"""Chat Completions reasoning effort for tools and handoffs (#302)."""

import inspect
import json
from typing import Any

import httpx
import pytest

from chatflow_agent import Agent, ConfigurationError, Message, OpenAIEngine, Role


async def _request_body(agent: Agent, **options: Any) -> dict[str, Any]:
    body: dict[str, Any] = {}

    def respond(request: httpx.Request) -> httpx.Response:
        body.update(json.loads(request.content))
        message = {"role": "assistant", "content": "OK"}
        return httpx.Response(
            200, json={"choices": [{"message": message, "finish_reason": "stop"}]}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        engine = OpenAIEngine(api_key="", http_client=client, **options)
        await engine.generate_turn_async(agent, [Message(role=Role.USER, content="Find a book")])
    return body


@pytest.mark.asyncio
async def test_string_none_is_sent_with_tools_and_handoffs() -> None:
    librarian = Agent(name="Librarian", instructions="Find books.")
    agent = Agent(
        name="Desk", instructions="Route requests.", model="gpt-6-luna", handoffs=[librarian]
    )

    @agent.tool
    def opening_hours() -> str:
        """Return the library's opening hours."""
        return "9 to 5"

    default_body = await _request_body(agent)
    assert "reasoning_effort" not in default_body
    body = await _request_body(agent, reasoning_effort="none")
    assert body == {**default_body, "reasoning_effort": "none"}
    assert body["tool_choice"] == "auto"
    assert {tool["function"]["name"] for tool in body["tools"]} == {
        "opening_hours",
        "transfer_to_librarian",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider", ["openai", "grok", "xai", "ollama", "gemma", "deepseek", "groq"]
)
async def test_default_and_explicit_none_preserve_the_request(provider: str) -> None:
    agent = Agent(name="Desk", instructions="Help readers.", model="example")
    expected = {
        "model": "example",
        "messages": [
            {"role": "system", "content": "Help readers."},
            {"role": "user", "content": "Find a book"},
        ],
    }
    assert await _request_body(agent, provider=provider) == expected
    assert await _request_body(agent, provider=provider, reasoning_effort=None) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("effort", ["none", "minimal", "low", "medium", "high", "xhigh", "max"])
async def test_explicit_effort_is_sent_even_without_tools(effort: str) -> None:
    agent = Agent(name="Desk", instructions="Help readers.", model="example")
    body = await _request_body(agent, reasoning_effort=effort)
    assert body["reasoning_effort"] == effort
    assert "tools" not in body


@pytest.mark.asyncio
async def test_other_providers_can_use_their_own_effort_values() -> None:
    agent = Agent(name="Desk", instructions="Help readers.", model="example")
    body = await _request_body(
        agent, provider="custom", base_url="http://localhost/v1", reasoning_effort="adaptive"
    )
    assert body["reasoning_effort"] == "adaptive"


def test_reasoning_effort_is_keyword_only() -> None:
    parameter = inspect.signature(OpenAIEngine).parameters["reasoning_effort"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None


@pytest.mark.parametrize("provider", ["openai", "groq"])
@pytest.mark.parametrize("value", [False, 0, [], {}, "", "   ", " high "])
def test_invalid_reasoning_effort_fails_at_construction(provider: str, value: Any) -> None:
    with pytest.raises(ConfigurationError, match="reasoning_effort"):
        OpenAIEngine(api_key="", provider=provider, reasoning_effort=value)


def test_openai_rejects_unknown_reasoning_effort() -> None:
    with pytest.raises(ConfigurationError, match="reasoning_effort"):
        OpenAIEngine(api_key="", provider=" OpenAI ", reasoning_effort="adaptive")
