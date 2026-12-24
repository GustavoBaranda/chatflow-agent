"""base_url values are shown without credentials in configuration errors, even when malformed."""

from __future__ import annotations

import pytest

from chatflow_agent import Agent, ConfigurationError
from chatflow_agent.core.engines import OpenAIEngine
from chatflow_agent.core.engines.openai_compatible import _redact_url

SECRET = "s3cret-pw"

UNSAFE_URLS = [
    f"user:{SECRET}@host/v1",
    f"https:/user:{SECRET}@host/v1",
    f"https:user:{SECRET}@host/v1",
    f"ftp://user:{SECRET}@host/v1",
    f"file:///user:{SECRET}@host/v1",
    "https://",
]


@pytest.mark.parametrize("url", UNSAFE_URLS)
def test_redact_url_rejects_urls_without_http_scheme_or_host(url: str) -> None:
    assert _redact_url(url) == "<invalid URL>"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (f"https://user:{SECRET}@llm.example.com:8443/v1?key=q-{SECRET}#frag", "https://llm.example.com:8443/v1"),
        ("http://localhost:8000/v1", "http://localhost:8000/v1"),
        ("HTTPS://LLM.EXAMPLE.COM/v1", "https://llm.example.com/v1"),
    ],
)
def test_redact_url_keeps_scheme_host_port_and_path(url: str, expected: str) -> None:
    assert _redact_url(url) == expected


@pytest.mark.parametrize("url", UNSAFE_URLS[:5])
def test_agent_without_model_error_hides_malformed_base_url(url: str) -> None:
    with pytest.raises(ConfigurationError) as exc_info:
        Agent(name="A", instructions="x", base_url=url)

    assert str(exc_info.value) == (
        "Agent 'A' sets base_url '<invalid URL>' but no 'model'. "
        "Pass model='...' with the name of a model that endpoint serves."
    )


@pytest.mark.parametrize("url", UNSAFE_URLS[:3])
def test_openai_engine_missing_key_error_hides_malformed_base_url(url: str) -> None:
    with pytest.raises(ConfigurationError) as exc_info:
        OpenAIEngine(base_url=url)

    message = str(exc_info.value)
    assert message.startswith(
        "A custom or unofficial base_url was provided ('<invalid URL>') without an explicit api_key."
    )
    assert SECRET not in message
