"""Tests for WhatsApp webhook security: HMAC signature enforcement and fail-closed behavior."""

import hashlib
import hmac
import json

import pytest
from starlette.testclient import TestClient

from chatflow_agent.channels.whatsapp import WhatsAppChannel
from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engine import EngineTurnResult, GeminiEngine
from chatflow_agent.core.runner import Runner
from chatflow_agent.exceptions import ConfigurationError

APP_SECRET = "test_app_secret_xyz"
VERIFY_TOKEN = "test_verify_token"


class MockEngine(GeminiEngine):
    def __init__(self, reply: str = "ok") -> None:
        super().__init__()
        self.reply = reply

    async def generate_turn_async(self, agent, history):
        return EngineTurnResult(text=self.reply)


def _make_channel(app_secret: str = APP_SECRET) -> WhatsAppChannel:
    agent = Agent(name="Bot", instructions="test")
    runner = Runner(starting_agent=agent, engine=MockEngine())
    ch = WhatsAppChannel(
        verify_token=VERIFY_TOKEN,
        app_secret=app_secret,
        verify_signature=True,
    )
    ch.attach(runner)
    return ch


def _sign(payload_bytes: bytes, secret: str) -> str:
    sig = hmac.new(secret.encode(), payload_bytes, hashlib.sha256).hexdigest()
    return f"sha256={sig}"


SAMPLE_PAYLOAD = {
    "object": "whatsapp_business_account",
    "entry": [
        {
            "changes": [
                {
                    "value": {
                        "messages": [
                            {"id": "wamid.test001", "from": "5491100001111",
                             "type": "text", "text": {"body": "Hola"}}
                        ]
                    }
                }
            ]
        }
    ],
}


# ── SEC-01: Fail-closed: no app_secret raises ConfigurationError (ValueError) ──

def test_fail_closed_raises_without_app_secret() -> None:
    """WhatsAppChannel MUST raise ConfigurationError (and ValueError) without app_secret."""
    with pytest.raises(ConfigurationError, match="app_secret"):
        WhatsAppChannel(verify_token=VERIFY_TOKEN)
    with pytest.raises(ValueError, match="app_secret"):
        WhatsAppChannel(verify_token=VERIFY_TOKEN)


def test_explicit_verify_signature_false_does_not_raise() -> None:
    """verify_signature=False must not raise even without app_secret."""
    # Should not raise
    agent = Agent(name="Bot", instructions="test")
    runner = Runner(starting_agent=agent, engine=MockEngine())
    ch = WhatsAppChannel(verify_token=VERIFY_TOKEN, verify_signature=False)
    ch.attach(runner)
    assert ch.verify_signature is False


# ── SEC-01: HMAC validation ────────────────────────────────────────────────────

def test_valid_signature_accepted() -> None:
    """A POST with a correct HMAC-SHA256 signature is accepted (200)."""
    ch = _make_channel()
    client = TestClient(ch.app)
    body = json.dumps(SAMPLE_PAYLOAD).encode()
    sig = _sign(body, APP_SECRET)
    resp = client.post("/webhook", content=body,
                       headers={"Content-Type": "application/json",
                                "X-Hub-Signature-256": sig})
    assert resp.status_code == 200


def test_missing_signature_rejected() -> None:
    """A POST without X-Hub-Signature-256 must return 403."""
    ch = _make_channel()
    client = TestClient(ch.app)
    body = json.dumps(SAMPLE_PAYLOAD).encode()
    resp = client.post("/webhook", content=body,
                       headers={"Content-Type": "application/json"})
    assert resp.status_code == 403


def test_wrong_signature_rejected() -> None:
    """A POST with a tampered signature must return 403."""
    ch = _make_channel()
    client = TestClient(ch.app)
    body = json.dumps(SAMPLE_PAYLOAD).encode()
    resp = client.post("/webhook", content=body,
                       headers={"Content-Type": "application/json",
                                "X-Hub-Signature-256": "sha256=deadbeef"})
    assert resp.status_code == 403


def test_wrong_secret_rejected() -> None:
    """A POST signed with a different secret must return 403."""
    ch = _make_channel()
    client = TestClient(ch.app)
    body = json.dumps(SAMPLE_PAYLOAD).encode()
    sig = _sign(body, "wrong_secret")
    resp = client.post("/webhook", content=body,
                       headers={"Content-Type": "application/json",
                                "X-Hub-Signature-256": sig})
    assert resp.status_code == 403


# ── SEC-02: Constant-time GET /webhook ────────────────────────────────────────

def test_valid_verify_token_accepted() -> None:
    """GET /webhook with correct verify_token must return 200 and the challenge."""
    ch = _make_channel()
    client = TestClient(ch.app)
    resp = client.get(
        "/webhook",
        params={"hub.mode": "subscribe",
                "hub.verify_token": VERIFY_TOKEN,
                "hub.challenge": "challenge_abc"},
    )
    assert resp.status_code == 200
    assert resp.text == "challenge_abc"


def test_wrong_verify_token_rejected() -> None:
    """GET /webhook with wrong verify_token must return 403."""
    ch = _make_channel()
    client = TestClient(ch.app)
    resp = client.get(
        "/webhook",
        params={"hub.mode": "subscribe",
                "hub.verify_token": "wrong_token",
                "hub.challenge": "x"},
    )
    assert resp.status_code == 403


def test_no_secrets_in_logs(caplog: pytest.LogCaptureFixture) -> None:
    """Ensure credentials (app_secret, access_token) never leak into log messages."""
    import logging
    secret_app = "secret_app_key_sensitive_12345"
    secret_token = "secret_access_token_sensitive_67890"

    with caplog.at_level(logging.DEBUG):
        channel = WhatsAppChannel(
            verify_token="my_verify_tok",
            access_token=secret_token,
            app_secret=secret_app,
            phone_number_id="123456",
            verify_signature=True,
        )
        client = TestClient(channel.app)

        # Trigger invalid signature request (generates warning log)
        client.post(
            "/webhook",
            content=b'{"object":"whatsapp_business_account"}',
            headers={"X-Hub-Signature-256": "sha256=invalid_hash", "Content-Type": "application/json"},
        )

        # Trigger invalid JSON payload (generates error log)
        client.post(
            "/webhook",
            content=b"not_json",
            headers={"Content-Type": "application/json"},
        )

    all_logs = caplog.text
    assert secret_app not in all_logs, "app_secret must never be printed to logs"
    assert secret_token not in all_logs, "access_token must never be printed to logs"



def test_webhook_rejects_payload_exceeding_max_body_size() -> None:
    """Ensure payloads larger than max_body_size return HTTP 413."""
    channel = WhatsAppChannel(
        verify_token="test_token",
        access_token="test_access",
        app_secret="test_secret",
        phone_number_id="123456",
        max_body_size=1024,
    )
    runner = Runner(starting_agent=Agent(name="Echo", instructions="test", model="gemini-2.5-flash"))
    channel.attach(runner)
    client = TestClient(channel.app)

    oversized_content = b"x" * 2048
    resp = client.post("/webhook", content=oversized_content)
    assert resp.status_code == 413
    assert "exceeds maximum limit" in resp.json()["detail"]


def test_webhook_accepts_payload_within_max_body_size() -> None:
    """Ensure payloads within max_body_size are accepted and processed normally."""
    channel = WhatsAppChannel(
        verify_token="test_token",
        access_token="test_access",
        app_secret="test_secret",
        phone_number_id="123456",
        max_body_size=1 * 1024 * 1024,
    )
    runner = Runner(starting_agent=Agent(name="Echo", instructions="test", model="gemini-2.5-flash"))
    channel.attach(runner)
    client = TestClient(channel.app)

    body = json.dumps({
        "object": "whatsapp_business_account",
        "entry": [{
            "changes": [{
                "value": {
                    "messages": [{
                        "id": "wamid_size_ok_1",
                        "from": "5491122334455",
                        "type": "text",
                        "text": {"body": "hola"}
                    }]
                }
            }]
        }]
    }).encode("utf-8")

    sig = "sha256=" + hmac.new(b"test_secret", body, hashlib.sha256).hexdigest()
    resp = client.post(
        "/webhook",
        content=body,
        headers={"X-Hub-Signature-256": sig},
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "success"


def test_webhook_rejects_missing_content_length() -> None:
    """Ensure webhook rejects requests missing Content-Length header with HTTP 411."""
    channel = WhatsAppChannel(verify_token="token", app_secret="secret")
    channel.attach(Runner(starting_agent=Agent(name="Echo", instructions="test", model="gemini-2.5-flash")))
    client = TestClient(channel.app)
    resp = client.post("/webhook", content=b"data", headers={"Content-Length": ""})
    assert resp.status_code == 411
    assert "Missing Content-Length" in resp.json()["detail"]


def test_webhook_rejects_invalid_content_length() -> None:
    """Ensure webhook rejects requests with non-numeric Content-Length with HTTP 400."""
    channel = WhatsAppChannel(verify_token="token", app_secret="secret")
    channel.attach(Runner(starting_agent=Agent(name="Echo", instructions="test", model="gemini-2.5-flash")))
    client = TestClient(channel.app)
    resp = client.post("/webhook", content=b"data", headers={"Content-Length": "invalid_number"})
    assert resp.status_code == 400
    assert "Invalid Content-Length" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_exception_logs_mask_phone_number(caplog: pytest.LogCaptureFixture) -> None:
    """Ensure raw phone number never appears in logs when exceptions or timeouts occur (SEC-03)."""
    import asyncio
    import logging
    from unittest.mock import AsyncMock, patch

    raw_phone = "5491198765432"
    masked_expected = "5491***432"

    class FailingEngine(GeminiEngine):
        async def generate_turn_async(self, agent, history):
            raise RuntimeError("Database connection crashed")

    agent = Agent(name="Bot", instructions="test")
    runner = Runner(starting_agent=agent, engine=FailingEngine())
    ch = WhatsAppChannel(
        verify_token="tok",
        access_token="test_tok",
        phone_number_id="12345",
        verify_signature=False,
    )
    ch.attach(runner)

    # 1. Test dispatch exception masking
    with caplog.at_level(logging.DEBUG, logger="chatflow_agent.whatsapp"):
        await ch._process_message_background(
            wamid="wamid.sec03_test_err",
            sender_phone=raw_phone,
            user_text="Hola que tal",
        )

    assert raw_phone not in caplog.text
    assert masked_expected in caplog.text

    # 2. Test timeout exception masking
    class TimeoutEngine(GeminiEngine):
        async def generate_turn_async(self, agent, history):
            await asyncio.sleep(0.5)
            return EngineTurnResult(text="timeout")

    runner_timeout = Runner(starting_agent=agent, engine=TimeoutEngine())
    ch_timeout = WhatsAppChannel(
        verify_token="tok",
        access_token="test_tok",
        phone_number_id="12345",
        verify_signature=False,
        llm_timeout_seconds=0.01,
    )
    ch_timeout.attach(runner_timeout)

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="chatflow_agent.whatsapp"):
        await ch_timeout._process_message_background(
            wamid="wamid.sec03_test_timeout",
            sender_phone=raw_phone,
            user_text="Slow prompt",
        )

    assert raw_phone not in caplog.text
    assert masked_expected in caplog.text

    # 3. Test fallback delivery failure masking
    caplog.clear()
    with patch.object(
        ch,
        "_send_outbound_whatsapp",
        AsyncMock(side_effect=RuntimeError("Outbound network dead")),
    ):
        with patch.object(
            ch,
            "dispatch_async",
            AsyncMock(side_effect=RuntimeError("First failure")),
        ):
            with caplog.at_level(logging.DEBUG, logger="chatflow_agent.whatsapp"):
                await ch._process_message_background(
                    wamid="wamid.sec03_test_fallback",
                    sender_phone=raw_phone,
                    user_text="Trigger fallback error",
                )

    assert raw_phone not in caplog.text
    assert masked_expected in caplog.text


def test_whatsapp_docs_and_openapi_disabled_by_default() -> None:
    """Ensure /docs, /redoc, and /openapi.json return 404 by default (SEC-05)."""
    ch = _make_channel()
    client = TestClient(ch.app)

    assert ch.enable_docs is False
    assert ch.app.docs_url is None
    assert ch.app.redoc_url is None
    assert ch.app.openapi_url is None

    # Test endpoints return 404
    resp_docs = client.get("/docs")
    assert resp_docs.status_code == 404

    resp_redoc = client.get("/redoc")
    assert resp_redoc.status_code == 404

    resp_openapi = client.get("/openapi.json")
    assert resp_openapi.status_code == 404


def test_whatsapp_docs_and_openapi_enabled_explicitly() -> None:
    """Ensure /docs, /redoc, and /openapi.json can be enabled via enable_docs=True."""
    agent = Agent(name="Bot", instructions="test")
    runner = Runner(starting_agent=agent, engine=MockEngine())
    ch = WhatsAppChannel(
        verify_token=VERIFY_TOKEN,
        app_secret=APP_SECRET,
        verify_signature=True,
        enable_docs=True,
    )
    ch.attach(runner)
    client = TestClient(ch.app)

    assert ch.enable_docs is True
    assert ch.app.docs_url == "/docs"
    assert ch.app.redoc_url == "/redoc"
    assert ch.app.openapi_url == "/openapi.json"

    resp_docs = client.get("/docs")
    assert resp_docs.status_code == 200

    resp_redoc = client.get("/redoc")
    assert resp_redoc.status_code == 200

    resp_openapi = client.get("/openapi.json")
    assert resp_openapi.status_code == 200
    assert "paths" in resp_openapi.json()




@pytest.mark.parametrize("cleared_secret", ["", None])
def test_webhook_rejects_when_app_secret_cleared_after_construction(
    cleared_secret, caplog
) -> None:
    ch = _make_channel()
    ch.app_secret = cleared_secret
    client = TestClient(ch.app)
    raw = json.dumps(SAMPLE_PAYLOAD).encode("utf-8")

    caplog.clear()
    with caplog.at_level("WARNING"):
        resp = client.post(
            "/webhook",
            content=raw,
            headers={"Content-Type": "application/json"},
        )

    assert resp.status_code == 403
    assert "app_secret" in caplog.text
    assert APP_SECRET not in caplog.text
    assert ch.runner.session_store.record_processed_message("wamid.test001") is True
