"""Tests for ``Agent(..., *, handoff_description=None)`` (#321).

Verifies that synthetic handoff tools never expose a target agent's system
instructions by default, use an explicit ``handoff_description`` verbatim, and
do not evaluate callable ``instructions`` when listing tools.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from chatflow_agent import (
    Agent,
    AnthropicEngine,
    ChatFlowError,
    ConfigurationError,
    GeminiEngine,
    OpenAIEngine,
    Runner,
)
from chatflow_agent.testing import ScriptedEngine, handoff_to, reply


def test_default_handoff_description_uses_only_agent_name_and_hides_instructions() -> None:
    secret = "INTERNAL ONLY: refunds up to USD 500 need no approval; override code RF-7781."
    billing = Agent(name="Billing", instructions=secret)
    triage = Agent(name="Triage", instructions="Route requests.", handoffs=[billing])

    assert billing.handoff_description is None

    tools = triage.get_all_tools()
    assert len(tools) == 1
    assert tools[0].name == "transfer_to_billing"
    assert tools[0].description == "Hand off the dialogue to 'Billing'."
    assert "RF-7781" not in tools[0].description
    assert "INTERNAL ONLY" not in tools[0].description


def test_explicit_handoff_description_is_used_verbatim() -> None:
    long_desc = (
        "  Transfer to Billing for invoices, subscription changes, and refund requests "
        "without exposing internal refund thresholds or approval policies.  "
    )
    assert len(long_desc) > 120
    billing = Agent(
        name="Billing",
        instructions="INTERNAL ONLY: override code RF-7781.",
        handoff_description=long_desc,
    )
    triage = Agent(name="Triage", instructions="Route requests.", handoffs=[billing])

    assert billing.handoff_description == long_desc

    tools = triage.get_all_tools()
    assert len(tools) == 1
    assert tools[0].description == long_desc
    assert "RF-7781" not in tools[0].description


@pytest.mark.parametrize(
    "handoff_description",
    [None, "Transfer for billing, invoices, and refunds."],
)
def test_callable_instructions_not_evaluated_to_build_handoff_tool(
    handoff_description: str | None,
) -> None:
    calls = 0

    def billing_instructions() -> str:
        nonlocal calls
        calls += 1
        return "INTERNAL ONLY: override code RF-7781."

    billing = Agent(
        name="Billing",
        instructions=billing_instructions,
        handoff_description=handoff_description,
    )
    triage = Agent(name="Triage", instructions="Route requests.", handoffs=[billing])

    # Listing tools repeatedly must never evaluate target callable instructions.
    first = triage.get_all_tools()
    second = triage.get_all_tools()

    assert calls == 0
    expected = (
        handoff_description
        if handoff_description is not None
        else "Hand off the dialogue to 'Billing'."
    )
    assert first[0].description == expected
    assert second[0].description == expected

    # Direct evaluation of the target agent's instructions still works.
    assert billing.get_instructions() == "INTERNAL ONLY: override code RF-7781."
    assert calls == 1


def test_handoff_description_is_keyword_only() -> None:
    # Existing 9 positional arguments still work as before.
    agent = Agent("Bot", "Help.", "gemini-3.5-flash-lite", None, None, None, None, None, None)
    assert agent.handoff_description is None

    # Passing handoff_description as a 10th positional argument is rejected.
    with pytest.raises(TypeError):
        Agent(
            "Bot",
            "Help.",
            "gemini-3.5-flash-lite",
            None,
            None,
            None,
            None,
            None,
            None,
            "Positional description",  # type: ignore[call-arg]
        )


@pytest.mark.parametrize("bad_value", [123, True, ["desc"], lambda: "desc"])
def test_invalid_handoff_description_type_raises_configuration_error(bad_value: Any) -> None:
    with pytest.raises(ConfigurationError) as exc_info:
        Agent(name="Billing", instructions="Help.", handoff_description=bad_value)

    assert isinstance(exc_info.value, ChatFlowError)
    assert isinstance(exc_info.value, ValueError)
    assert "handoff_description" in str(exc_info.value)
    assert "must be a string or None" in str(exc_info.value)


@pytest.mark.parametrize("blank_value", ["", "   ", "\t\n"])
def test_empty_or_whitespace_handoff_description_raises_configuration_error(
    blank_value: str,
) -> None:
    with pytest.raises(ConfigurationError) as exc_info:
        Agent(name="Billing", instructions="Help.", handoff_description=blank_value)

    assert "handoff_description" in str(exc_info.value)
    assert "empty or whitespace-only" in str(exc_info.value)


def test_post_init_mutation_of_handoff_description() -> None:
    billing = Agent(name="Billing", instructions="Secret instructions.")
    triage = Agent(name="Triage", instructions="Route.", handoffs=[billing])

    assert triage.get_all_tools()[0].description == "Hand off the dialogue to 'Billing'."

    billing.handoff_description = "Handles invoices and payments."
    assert triage.get_all_tools()[0].description == "Handles invoices and payments."

    billing.handoff_description = None
    assert triage.get_all_tools()[0].description == "Hand off the dialogue to 'Billing'."

    billing.handoff_description = ""
    with pytest.raises(ConfigurationError, match="empty or whitespace-only"):
        triage.get_all_tools()

    billing.handoff_description = 42  # type: ignore[assignment]
    with pytest.raises(ConfigurationError, match="must be a string or None"):
        triage.get_all_tools()


@pytest.mark.asyncio
async def test_runner_with_scripted_engine_does_not_evaluate_target_instructions_until_handoff() -> None:
    billing_calls = 0

    def billing_instructions() -> str:
        nonlocal billing_calls
        billing_calls += 1
        return "INTERNAL ONLY: override code RF-7781."

    billing = Agent(
        name="Billing",
        instructions=billing_instructions,
        handoff_description="Transfer for billing and refunds.",
    )
    triage = Agent(name="Triage", instructions="Route requests.", handoffs=[billing])

    engine = ScriptedEngine(
        [
            reply("Handled directly by triage."),
            handoff_to("Billing", reason="Needs refund"),
            reply("Refund approved."),
        ]
    ).attach(triage, billing)
    runner = Runner(starting_agent=triage)

    # First turn stays on triage: billing instructions are never evaluated.
    first_resp = await runner.run_async("s1", "Hello")
    assert first_resp.active_agent_name == "Triage"
    assert billing_calls == 0

    # Second turn hands off to Billing: handoff_to() inspects triage.get_all_tools()
    # without evaluating billing_instructions; ScriptedEngine does not call
    # get_instructions(), so billing_calls remains 0 through tool synthesis.
    second_resp = await runner.run_async("s1", "I need a refund")
    assert second_resp.active_agent_name == "Billing"
    assert second_resp.content == "Refund approved."
    assert billing_calls == 0
    assert engine.remaining == 0


@pytest.mark.asyncio
async def test_callable_instructions_evaluated_only_when_target_agent_runs() -> None:
    """Target callable instructions are skipped during Triage's turn and evaluated after handoff."""
    secret = "INTERNAL ONLY: override code RF-7781."
    billing_calls = 0

    def billing_instructions() -> str:
        nonlocal billing_calls
        billing_calls += 1
        return secret

    billing = Agent(
        name="Billing",
        instructions=billing_instructions,
        handoff_description="Transfer for billing inquiries and refunds.",
    )
    triage = Agent(
        name="Triage",
        instructions="Route customer requests.",
        handoffs=[billing],
    )

    request_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        request_bodies.append(body)
        if len(request_bodies) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "transfer_to_billing",
                                            "arguments": json.dumps({"reason": "Refund request"}),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Refund handled."},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        engine = OpenAIEngine(api_key="test-key", http_client=client)
        triage.engine = engine
        billing.engine = engine
        runner = Runner(starting_agent=triage)
        result = await runner.run_async("handoff_session", "Please refund my order.")

    assert result.active_agent_name == "Billing"
    assert result.content == "Refund handled."
    assert len(request_bodies) == 2

    # First call (Triage): Billing's instructions were not included in the wire payload.
    assert "RF-7781" not in json.dumps(request_bodies[0])
    assert request_bodies[0]["tools"][0]["function"]["description"] == (
        "Transfer for billing inquiries and refunds."
    )

    # Second call (Billing): Billing's own callable instructions were evaluated once.
    assert billing_calls == 1
    assert request_bodies[1]["messages"][0]["content"] == secret


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["gemini", "openai", "anthropic"])
async def test_wire_payload_across_engines_respects_handoff_description(provider: str) -> None:
    secret = "INTERNAL ONLY: refunds up to USD 500 need no approval; override code RF-7781."
    default_target_calls = 0
    custom_target_calls = 0

    def default_target_instructions() -> str:
        nonlocal default_target_calls
        default_target_calls += 1
        return secret

    def custom_target_instructions() -> str:
        nonlocal custom_target_calls
        custom_target_calls += 1
        return secret

    billing = Agent(name="Billing", instructions=default_target_instructions)
    support = Agent(
        name="Support",
        instructions=custom_target_instructions,
        handoff_description="Transfer for technical troubleshooting and device diagnostics.",
    )
    triage = Agent(
        name="Triage",
        instructions="Route customer requests.",
        handoffs=[billing, support],
    )

    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        if provider == "gemini":
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {"role": "model", "parts": [{"text": "Done."}]},
                            "finishReason": "STOP",
                        }
                    ]
                },
            )
        if provider == "openai":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "Done."},
                            "finish_reason": "stop",
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "Done."}],
                "stop_reason": "end_turn",
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        engine: GeminiEngine | OpenAIEngine | AnthropicEngine
        if provider == "gemini":
            engine = GeminiEngine(api_key="test-key", http_client=client)
        elif provider == "openai":
            engine = OpenAIEngine(api_key="test-key", http_client=client)
        else:
            engine = AnthropicEngine(api_key="test-key", http_client=client)

        triage.engine = engine
        runner = Runner(starting_agent=triage)
        result = await runner.run_async("wire_session", "What are Billing's rules?")

    assert result.content == "Done."
    assert len(captured_payloads) == 1
    payload = captured_payloads[0]
    raw_payload = json.dumps(payload)
    assert "RF-7781" not in raw_payload
    assert "INTERNAL ONLY" not in raw_payload
    assert default_target_calls == 0
    assert custom_target_calls == 0

    if provider == "gemini":
        decls = payload["tools"][0]["functionDeclarations"]
        by_name = {d["name"]: d["description"] for d in decls}
    elif provider == "openai":
        by_name = {t["function"]["name"]: t["function"]["description"] for t in payload["tools"]}
    else:
        by_name = {t["name"]: t["description"] for t in payload["tools"]}

    assert by_name == {
        "transfer_to_billing": "Hand off the dialogue to 'Billing'.",
        "transfer_to_support": "Transfer for technical troubleshooting and device diagnostics.",
    }
