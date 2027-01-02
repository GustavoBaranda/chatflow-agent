"""Regression tests for #301: reject OpenAIEngine/AnthropicEngine without explicit model."""

import json

import httpx
import pytest

from chatflow_agent import Agent, Runner, SessionStore
from chatflow_agent.core.engines import (
    AnthropicEngine,
    BaseEngine,
    EngineTurnResult,
    GeminiEngine,
    OpenAIEngine,
)
from chatflow_agent.exceptions import ConfigurationError
from chatflow_agent.testing import ScriptedEngine, reply
from chatflow_agent.types import Message


class _CustomEngine(BaseEngine):
    async def generate_turn_async(
        self,
        agent: Agent,
        history: list[Message],
        tools: list[object] | None = None,
        metadata: dict[str, object] | None = None,
    ) -> EngineTurnResult:
        return EngineTurnResult(text=f"custom:{agent.model}")


@pytest.mark.parametrize(
    "engine_factory",
    [
        lambda: OpenAIEngine(api_key="sk-test-openai"),
        lambda: AnthropicEngine(api_key="sk-ant-test"),
    ],
    ids=["openai", "anthropic"],
)
def test_agent_with_non_gemini_engine_requires_explicit_model(engine_factory) -> None:
    with pytest.raises(ConfigurationError, match=r"Billing.*model"):
        Agent(name="Billing", instructions="help", engine=engine_factory())


@pytest.mark.parametrize(
    "engine_factory",
    [
        lambda: OpenAIEngine(api_key="sk-test-openai"),
        lambda: AnthropicEngine(api_key="sk-ant-test"),
    ],
    ids=["openai", "anthropic"],
)
def test_runner_with_non_gemini_engine_requires_explicit_model(engine_factory) -> None:
    agent = Agent(name="Support", instructions="help")
    with pytest.raises(ConfigurationError, match=r"Support.*model"):
        Runner(starting_agent=agent, session_store=SessionStore(), engine=engine_factory())


@pytest.mark.parametrize(
    "engine_factory",
    [
        lambda: OpenAIEngine(api_key="sk-test-openai"),
        lambda: AnthropicEngine(api_key="sk-ant-test"),
    ],
    ids=["openai", "anthropic"],
)
def test_runner_validates_handoff_target_and_late_registration(engine_factory) -> None:
    missing = Agent(name="NoModel", instructions="help")
    start = Agent(name="Start", instructions="help", model="explicit-model", handoffs=[missing])
    with pytest.raises(ConfigurationError, match=r"NoModel.*model"):
        Runner(starting_agent=start, session_store=SessionStore(), engine=engine_factory())

    solo = Agent(name="Solo", instructions="help", model="explicit-model")
    runner = Runner(starting_agent=solo, session_store=SessionStore(), engine=engine_factory())
    with pytest.raises(ConfigurationError, match=r"Late.*model"):
        runner.register_agent(Agent(name="Late", instructions="help"))


def test_explicit_model_is_sent_as_given() -> None:
    captured_models: list[str] = []

    def openai_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        captured_models.append(body["model"])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    def anthropic_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        captured_models.append(body["model"])
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
            },
        )

    oa_client = httpx.AsyncClient(transport=httpx.MockTransport(openai_handler))
    oa_engine = OpenAIEngine(api_key="sk-test-openai", http_client=oa_client)
    oa_agent = Agent(name="OA", instructions="help", model="gpt-5.4-mini", engine=oa_engine)
    Runner(starting_agent=oa_agent, session_store=SessionStore()).run("s1", "hi")

    an_client = httpx.AsyncClient(transport=httpx.MockTransport(anthropic_handler))
    an_engine = AnthropicEngine(api_key="sk-ant-test", http_client=an_client)
    an_agent = Agent(name="AN", instructions="help", model="claude-sonnet-4-6", engine=an_engine)
    Runner(starting_agent=an_agent, session_store=SessionStore()).run("s2", "hi")

    assert captured_models == ["gpt-5.4-mini", "claude-sonnet-4-6"]


def test_gemini_scripted_and_custom_engines_still_work_without_model() -> None:
    gemini_agent = Agent(name="G", instructions="help", engine=GeminiEngine(api_key="k"))
    Runner(starting_agent=gemini_agent, session_store=SessionStore())

    scripted_agent = Agent(name="S", instructions="help")
    res_scripted = Runner(
        starting_agent=scripted_agent,
        session_store=SessionStore(),
        engine=ScriptedEngine([reply("hello")]),
    ).run("s-scripted", "hi")
    assert res_scripted.content == "hello"

    custom_agent = Agent(name="C", instructions="help", engine=_CustomEngine())
    res_custom = Runner(starting_agent=custom_agent, session_store=SessionStore()).run(
        "s-custom", "hi"
    )
    assert res_custom.content.startswith("custom:")
