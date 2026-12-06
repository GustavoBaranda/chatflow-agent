"""Constructor validation for GeminiEngine timeout and retry settings."""

from __future__ import annotations

import math

import httpx
import pytest

from chatflow_agent.core.engines.gemini import GeminiEngine
from chatflow_agent.exceptions import ConfigurationError

API_KEY = "gemini-constructor-test"


def test_numeric_settings_keep_their_defaults() -> None:
    engine = GeminiEngine(api_key=API_KEY)
    assert engine.timeout_seconds == 30.0
    assert engine.max_retries == 3
    assert engine.base_delay == 1.0
    assert engine.max_delay == 10.0
    assert isinstance(engine.timeout_seconds, float)
    assert isinstance(engine.base_delay, float)
    assert isinstance(engine.max_delay, float)


async def test_six_positional_arguments_remain_compatible() -> None:
    client = httpx.AsyncClient()
    try:
        engine = GeminiEngine(API_KEY, 1, 0, 0.0, 0.0, client)
        assert engine.api_key == API_KEY
        assert engine.timeout_seconds == 1.0
        assert engine.max_retries == 0
        assert engine.base_delay == 0.0
        assert engine.max_delay == 0.0
        assert engine._external_client is client
        assert engine.api_key_in_query is False
        assert client.is_closed is False
    finally:
        await client.aclose()


def test_zero_retries_and_zero_delays_are_valid() -> None:
    engine = GeminiEngine(
        api_key=API_KEY,
        max_retries=0,
        base_delay=0.0,
        max_delay=0,
    )
    assert engine.max_retries == 0
    assert engine.base_delay == 0.0
    assert engine.max_delay == 0.0


def test_timeout_seconds_int_is_stored_as_float() -> None:
    engine = GeminiEngine(api_key=API_KEY, timeout_seconds=1)
    assert engine.timeout_seconds == 1.0
    assert isinstance(engine.timeout_seconds, float)


def test_max_delay_may_be_lower_than_base_delay() -> None:
    engine = GeminiEngine(api_key=API_KEY, base_delay=5.0, max_delay=0.3)
    assert engine.base_delay == 5.0
    assert engine.max_delay == 0.3


@pytest.mark.parametrize("bad", [True, False, 0, 0.0, -1, -0.5, math.nan, math.inf, -math.inf, "30", None, 10**400])
def test_invalid_timeout_seconds_raise_configuration_error(bad: object) -> None:
    with pytest.raises(ConfigurationError, match="timeout_seconds"):
        GeminiEngine(api_key=API_KEY, timeout_seconds=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [True, False, -1, 1.5, 1.0, "3", None])
def test_invalid_max_retries_raise_configuration_error(bad: object) -> None:
    with pytest.raises(ConfigurationError, match="max_retries"):
        GeminiEngine(api_key=API_KEY, max_retries=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("name", ["base_delay", "max_delay"])
@pytest.mark.parametrize(
    "bad",
    [True, False, -1, -0.1, math.nan, math.inf, -math.inf, "1.0", None, 10**400],
)
def test_invalid_retry_delays_raise_configuration_error(name: str, bad: object) -> None:
    with pytest.raises(ConfigurationError, match=name):
        GeminiEngine(api_key=API_KEY, **{name: bad})
