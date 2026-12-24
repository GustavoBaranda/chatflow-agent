"""Graph API version used for outbound WhatsApp messages (#297)."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

pytest.importorskip("fastapi")

from chatflow_agent.channels.whatsapp import WhatsAppChannel  # noqa: E402


def _channel_capturing_urls(**kwargs: Any) -> tuple[WhatsAppChannel, list[httpx.URL]]:
    seen: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        return httpx.Response(200, json={"messages": [{"id": "wamid.test"}]})

    class _MockHttpx:
        ConnectError = httpx.ConnectError
        ConnectTimeout = httpx.ConnectTimeout
        ReadTimeout = httpx.ReadTimeout
        WriteTimeout = httpx.WriteTimeout

        @staticmethod
        def AsyncClient(*args: Any, **client_kwargs: Any) -> httpx.AsyncClient:  # noqa: N802
            return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    defaults: dict[str, Any] = dict(
        verify_token="tok",
        access_token="test_token",
        phone_number_id="12345",
        verify_signature=False,
        max_outbound_retries=0,
        outbound_base_delay=0.0,
        outbound_max_delay=0.0,
    )
    defaults.update(kwargs)
    channel = WhatsAppChannel(**defaults)
    channel._httpx = _MockHttpx  # type: ignore[assignment]
    return channel, seen


def test_default_api_version_is_v26() -> None:
    channel, _ = _channel_capturing_urls()
    assert channel.api_version == "v26.0"


@pytest.mark.asyncio
async def test_outbound_send_uses_default_graph_api_version() -> None:
    channel, seen = _channel_capturing_urls()

    assert await channel._send_single_outbound_whatsapp("5491112345678", "hello") is True

    assert [str(url) for url in seen] == ["https://graph.facebook.com/v26.0/12345/messages"]


@pytest.mark.asyncio
async def test_explicit_api_version_changes_the_send_url() -> None:
    channel, seen = _channel_capturing_urls(api_version="v27.0")

    assert await channel._send_single_outbound_whatsapp("5491112345678", "hello") is True

    assert [str(url) for url in seen] == ["https://graph.facebook.com/v27.0/12345/messages"]
