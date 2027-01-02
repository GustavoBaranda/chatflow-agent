"""WhatsApp channel adapter using FastAPI and Meta Cloud API webhooks."""

import asyncio
import functools
import hashlib
import hmac
import inspect
import json
import logging
import math
import numbers
import traceback
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any

from chatflow_agent.channels.base import BaseChannel, split_message
from chatflow_agent.core._redaction import (
    body_excerpt as _body_excerpt,
)
from chatflow_agent.core._redaction import (
    describe_error as _describe_error,
)
from chatflow_agent.core._redaction import (
    is_valid_header_secret as _is_valid_header_secret,
)
from chatflow_agent.core._redaction import (
    is_whatsapp_user_id as _is_whatsapp_user_id,
)
from chatflow_agent.core._redaction import (
    mask_session_id as _mask_session_id,
)
from chatflow_agent.core._redaction import (
    redact_secrets as _redact_secrets,
)
from chatflow_agent.core.memory import _run_blocking
from chatflow_agent.core.runner import (
    _dispatch_limits,
    _DispatchLimits,
    _SessionWaitTimeout,
    _TurnTimeout,
    _within,
)
from chatflow_agent.exceptions import (
    ConfigurationError,
    DependencyError,
    MessageDedupNotSupportedError,
)
from chatflow_agent.types import AgentResponse

logger = logging.getLogger("chatflow_agent.whatsapp")

DEFAULT_MAX_BODY_SIZE = 1 * 1024 * 1024  # 1 MB maximum allowed webhook payload size

# Extra time the background dispatch backstop allows beyond queue + turn limits. The Runner
# enforces both limits; the backstop only bounds a dispatch_async() that never reaches it.
_DISPATCH_BACKSTOP_GRACE_SECONDS = 1.0

# Bound exponential retry calculations well below float overflow. Each computed delay is
# additionally capped by outbound_max_delay.
_MAX_OUTBOUND_RETRIES_LIMIT = 10


def _validate_int_setting(name: str, value: object, *, minimum: int, maximum: int | None) -> None:
    """Raise ConfigurationError unless value is a non-boolean integer within the bounds."""
    valid = False
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        integer = int(value)
        valid = integer >= minimum and (maximum is None or integer <= maximum)
    if not valid:
        bounds = f"between {minimum} and {maximum}" if maximum is not None else f">= {minimum}"
        raise ConfigurationError(
            f"WhatsAppChannel '{name}' must be an integer {bounds} (not a bool), got {value!r}."
        )


def _validate_delay_setting(name: str, value: object) -> None:
    """Raise ConfigurationError unless value is a finite, non-negative real number."""
    valid = False
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        try:
            seconds = float(value)
        except (OverflowError, TypeError, ValueError):
            seconds = math.inf
        valid = math.isfinite(seconds) and seconds >= 0
    if not valid:
        raise ConfigurationError(
            f"WhatsAppChannel '{name}' must be a finite number of seconds >= 0 (not a bool), "
            f"got {value!r}."
        )


class _DispatchBackstopTimeout(asyncio.TimeoutError):
    """dispatch_async() outlived queue + turn limits: it did not apply the Runner's limits."""


def _mask_phone(phone: str) -> str:
    """Mask a sender for GDPR/privacy compliance in logs (e.g. 5491***678).

    The sender is a phone number, or a WhatsApp user ID when Meta sends no number.
    """
    if _is_whatsapp_user_id(phone):
        return _mask_session_id(phone)
    if len(phone) <= 6:
        return "***"
    return f"{phone[:4]}***{phone[-3:]}"


def _wamid_ref(wamid: str) -> str:
    """Use a stable reference in logs only. A raw message ID can encode a phone number."""
    return hashlib.sha256(wamid.encode("utf-8", errors="surrogatepass")).hexdigest()[:12]


def _masked_traceback(err: BaseException, phone: str, wamid: str) -> str:
    """Format ``err`` with its traceback and chained causes, the phone number masked (#312).

    Errors such as ``SessionDeletedError`` carry the session ID, which is the sender's
    phone number, so the text is masked before it is logged instead of passing exc_info.
    """
    text = "".join(traceback.format_exception(type(err), err, err.__traceback__)).rstrip()
    if wamid:
        text = text.replace(wamid, _wamid_ref(wamid))
    return text.replace(phone, _mask_phone(phone)) if phone else text


def _fallback_wamid(msg: dict[str, Any]) -> str:
    """Derive a deterministic fallback wamid from the canonical JSON of a message dict."""
    canonical = json.dumps(
        msg,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"gen_{digest}"


__all__ = ["WhatsAppChannel", "split_message"]


class WhatsAppChannel(BaseChannel):
    """WhatsApp integration supporting Meta Cloud API and generic webhooks with resilience.

    The session ID is the sender's phone number. Meta leaves the number out for some users
    who have a username; their session ID is their business-scoped user ID (for example
    ``US.13491208655302741918``). The turn metadata then has ``user_id`` and no ``phone``, and
    ``on_24h_window_expired`` receives that ID.

    Each message gets two separate limits:

    * ``queue_timeout_seconds`` (default 120) bounds the wait behind earlier turns of the
      same session (turns of one session run one at a time). If the session is still
      busy when it expires, the message is answered with ``fallback_message`` and its
      turn never runs: it is not added to the conversation history.
    * ``llm_timeout_seconds`` (default 120) bounds the turn itself (model calls, tools,
      handoffs) and starts once the turn holds the session. When it expires the turn is
      cancelled and rolled back and ``fallback_message`` is sent. It is a turn deadline,
      not a guarantee that every provider retry fits; pass an explicit value to match
      your provider and workload.

    A message may therefore take up to ``queue_timeout_seconds + llm_timeout_seconds``
    before its reply is sent. Webhook HTTP acknowledgement remains immediate and is
    separate from both limits.

    When one webhook delivery carries messages from several senders,
    ``max_concurrent_senders`` (default 10, keyword-only) bounds how many of them are
    processed at the same time. Messages from one sender run one at a time, in the order
    received. The limit applies to each delivery, not to the whole channel, and neither
    timeout runs while a message waits for its sender's place. ``1`` processes one sender
    after another.

    ``queue_timeout_seconds`` must be a positive finite number. ``llm_timeout_seconds``
    accepts the values it accepted before: ``None`` or ``inf`` set no turn limit, and
    zero or negative values make every turn time out. ``nan`` sets no limit (it used to
    time turns out at once or, on Python 3.13, stop the event loop). A warning is logged
    for zero, negative and ``nan`` values.

    Outbound and payload settings are validated at construction. Invalid values raise
    ``ConfigurationError`` (a ``ValueError``): ``max_outbound_retries`` must be an integer
    from 0 to 10, ``outbound_base_delay`` and ``outbound_max_delay`` must be finite real
    numbers of seconds greater than or equal to zero, ``max_body_size`` must be a
    positive integer number of bytes, and ``max_concurrent_senders`` must be an integer
    greater than or equal to 1. Booleans are rejected for all five settings. The maximum
    delay remains a cap and may therefore be lower than the base delay.

    Message-id deduplication TTL is configured on ``SessionStore`` /
    ``SQLiteSessionStore`` (``dedup_ttl_hours``), not on this channel.

    While the app's lifespan runs (``run()``, or any ASGI server that runs the lifespan),
    the attached runner's connection-pooling scope (``async with runner:``) is open, so
    webhook turns reuse connections. Startup and shutdown handlers on ``self.app`` run
    inside the scope.
    """

    def __init__(
        self,
        verify_token: str,
        access_token: str | None = None,
        phone_number_id: str | None = None,
        app_secret: str | None = None,
        verify_signature: bool = True,
        api_version: str = "v26.0",
        fallback_message: str = (
            "Disculpa, estamos experimentando una demora temporal con nuestro servicio. "
            "Por favor intenta nuevamente en unos momentos."
        ),
        unsupported_media_message: str = ("Por el momento solo puedo procesar mensajes de texto."),
        llm_timeout_seconds: float | None = 120.0,
        max_outbound_retries: int = 3,
        outbound_base_delay: float = 1.0,
        outbound_max_delay: float = 30.0,
        on_24h_window_expired: Any | None = None,
        *,
        max_body_size: int = DEFAULT_MAX_BODY_SIZE,
        enable_docs: bool = False,
        queue_timeout_seconds: float = 120.0,
        max_concurrent_senders: int = 10,
    ) -> None:
        super().__init__()
        if isinstance(queue_timeout_seconds, bool) or not (
            math.isfinite(queue_timeout_seconds) and queue_timeout_seconds > 0
        ):
            raise ValueError(
                f"queue_timeout_seconds must be a positive finite number, got {queue_timeout_seconds!r}"
            )
        _validate_int_setting(
            "max_outbound_retries",
            max_outbound_retries,
            minimum=0,
            maximum=_MAX_OUTBOUND_RETRIES_LIMIT,
        )
        _validate_delay_setting("outbound_base_delay", outbound_base_delay)
        _validate_delay_setting("outbound_max_delay", outbound_max_delay)
        _validate_int_setting("max_body_size", max_body_size, minimum=1, maximum=None)
        _validate_int_setting(
            "max_concurrent_senders", max_concurrent_senders, minimum=1, maximum=None
        )
        # llm_timeout_seconds is not validated, to keep accepting what it accepted before.
        if llm_timeout_seconds is not None and (
            math.isnan(llm_timeout_seconds) or llm_timeout_seconds <= 0
        ):
            logger.warning(
                "llm_timeout_seconds=%r: zero or negative values make every turn time out, "
                "and nan is treated as no limit. Use a positive number, or None for no limit.",
                llm_timeout_seconds,
            )
        # SEC-01: Fail-closed — require app_secret when signature verification is active.
        # BREAKING CHANGE from v0.1.x: app_secret was previously optional and silently ignored.
        if verify_signature and not app_secret:
            raise ConfigurationError(
                "WhatsAppChannel requires 'app_secret' when verify_signature=True (the default). "
                "Provide your Meta app secret via app_secret=os.environ['WHATSAPP_APP_SECRET'], "
                "or explicitly pass verify_signature=False for local development/testing only."
            )
        if not verify_signature:
            logger.warning(
                "SECURITY WARNING: Webhook signature verification is DISABLED "
                "(verify_signature=False). Do NOT use this in production."
            )
        self.verify_token = verify_token
        self.access_token = access_token
        self.phone_number_id = phone_number_id
        if not access_token or not phone_number_id:
            logger.warning(
                "WhatsAppChannel created without outbound credentials "
                "(access_token and/or phone_number_id missing); turns will run "
                "but no WhatsApp replies will be sent."
            )
        self.app_secret = app_secret
        self.verify_signature = verify_signature
        self.api_version = api_version
        self.fallback_message = fallback_message
        self.unsupported_media_message = unsupported_media_message
        self.llm_timeout_seconds: float | None = llm_timeout_seconds
        self.queue_timeout_seconds = queue_timeout_seconds
        self.max_outbound_retries = max_outbound_retries
        self.outbound_base_delay = outbound_base_delay
        self.outbound_max_delay = outbound_max_delay
        self.on_24h_window_expired = on_24h_window_expired
        self.max_body_size = max_body_size
        self.enable_docs = enable_docs
        self.max_concurrent_senders = max_concurrent_senders

        # Verify optional dependencies
        try:
            import httpx
            import uvicorn
            from fastapi import FastAPI
        except ImportError as err:
            raise DependencyError(
                feature="WhatsAppChannel",
                extra_package="whatsapp",
            ) from err

        self._httpx = httpx
        self._uvicorn = uvicorn
        # SEC-05: Disable OpenAPI schema, Swagger UI (/docs) and ReDoc (/redoc) by default in production
        docs_url = "/docs" if enable_docs else None
        redoc_url = "/redoc" if enable_docs else None
        openapi_url = "/openapi.json" if enable_docs else None
        self.app = FastAPI(
            title="ChatFlow WhatsApp Webhook Server",
            docs_url=docs_url,
            redoc_url=redoc_url,
            openapi_url=openapi_url,
        )
        # Wrapped rather than replaced via FastAPI(lifespan=...), which would stop
        # @app.on_event("startup"/"shutdown") handlers from running.
        self.app.router.lifespan_context = self._with_runner_scope(self.app.router.lifespan_context)
        self._setup_routes()

    def _with_runner_scope(
        self, lifespan: Callable[[Any], AbstractAsyncContextManager[Any]]
    ) -> Callable[[Any], AbstractAsyncContextManager[Any]]:
        """Wrap the app's lifespan in the attached runner's ``async with runner:`` scope."""

        @asynccontextmanager
        async def runner_scope_lifespan(app: Any) -> AsyncIterator[Any]:
            # Read at startup, since attach() comes after __init__; the same runner is closed.
            runner = self.runner
            if runner is None:
                async with lifespan(app) as state:
                    yield state
                return
            # Opened first and closed last, so startup and shutdown handlers can use it.
            await runner.__aenter__()
            try:
                async with lifespan(app) as state:
                    yield state
            except BaseException:
                try:
                    await runner.__aexit__(None, None, None)
                except Exception as err:
                    # Keep the error startup or shutdown failed with; report this one.
                    logger.error(f"Failed to close the runner's connection scope: {err!r}")
                raise
            await runner.__aexit__(None, None, None)

        return runner_scope_lifespan

    def _setup_routes(self) -> None:
        """Register webhook endpoints on the FastAPI application."""
        from fastapi import BackgroundTasks, HTTPException, Query, Request, Response, status
        from fastapi.responses import JSONResponse, PlainTextResponse

        def _admission_failed(detail: str, queued_count: int) -> JSONResponse:
            """HTTP 500 that keeps the turns already queued for this delivery."""
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={"detail": detail, "messages_queued": queued_count},
            )

        @self.app.get("/health")
        async def health_check() -> dict[str, str]:
            return {"status": "healthy", "channel": "whatsapp"}

        @self.app.get("/webhook")
        async def verify_webhook(
            request: Request,
            hub_mode: str | None = Query(None, alias="hub.mode"),
            hub_challenge: str | None = Query(None, alias="hub.challenge"),
            hub_verify_token: str | None = Query(None, alias="hub.verify_token"),
        ) -> Response:
            """Meta webhook verification challenge endpoint with constant-time token comparison."""
            # SEC-02: Use constant-time comparison to prevent timing attacks on verify_token
            token_matches = False
            if hub_verify_token and self.verify_token:
                token_matches = hmac.compare_digest(
                    hub_verify_token.encode(), self.verify_token.encode()
                )
            if hub_mode == "subscribe" and token_matches:
                logger.info("WhatsApp webhook verified successfully.")
                return PlainTextResponse(content=hub_challenge or "")
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Verification token mismatch",
            )

        @self.app.post("/webhook")
        async def handle_incoming_message(
            request: Request, background_tasks: BackgroundTasks
        ) -> Response:
            """Validate Content-Length, HMAC, deduplicate by wamid, and dispatch processing to background tasks."""
            # SEC-01: Validate Content-Length before buffering body to prevent OOM DoS
            content_length_header = request.headers.get("Content-Length")
            if not content_length_header:
                raise HTTPException(
                    status_code=status.HTTP_411_LENGTH_REQUIRED,
                    detail="Missing Content-Length header",
                )

            try:
                content_length = int(content_length_header)
            except (ValueError, TypeError) as err:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Invalid Content-Length header",
                ) from err

            status_413 = getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413)

            if content_length < 0 or content_length > self.max_body_size:
                raise HTTPException(
                    status_code=status_413,
                    detail=f"Payload size exceeds maximum limit of {self.max_body_size} bytes",
                )

            raw_body = await request.body()
            if len(raw_body) > self.max_body_size:
                raise HTTPException(
                    status_code=status_413,
                    detail=f"Payload body exceeds maximum limit of {self.max_body_size} bytes",
                )

            # SEC-01: Validate X-Hub-Signature-256 when verify_signature is active
            if self.verify_signature:
                if not self.app_secret:
                    logger.warning(
                        "Rejected webhook: verify_signature is enabled but app_secret is missing."
                    )
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail="Webhook signature verification failed",
                    )
                sig_header = request.headers.get("X-Hub-Signature-256", "")
                if not sig_header.startswith("sha256="):
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail="Missing or malformed X-Hub-Signature-256 header",
                    )
                expected = (
                    "sha256="
                    + hmac.new(self.app_secret.encode(), raw_body, hashlib.sha256).hexdigest()
                )
                if not hmac.compare_digest(sig_header.encode(), expected.encode()):
                    logger.warning("Rejected webhook: X-Hub-Signature-256 mismatch.")
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail="Invalid X-Hub-Signature-256 signature",
                    )

            try:
                payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            except Exception as err:
                logger.error(f"Failed to decode JSON webhook payload: {err}")
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Invalid JSON payload",
                ) from err

            if not isinstance(payload, dict):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="JSON payload must be an object",
                )

            extracted_messages = self._extract_messages(payload)
            if not extracted_messages:
                return JSONResponse(content={"status": "ignored_or_status_update"})

            runner = self.runner
            queued_count = 0
            first_sender = extracted_messages[0][1]
            # Accepted messages by sender, both in arrival order.
            accepted: dict[str, list[tuple[str, str | None]]] = {}

            for wamid, sender_phone, user_text in extracted_messages:
                # BUS-01/ARCH-01: Record wamid atomically BEFORE enqueuing background task.
                # Semantics: at-most-once. If process crashes during BG execution the turn
                # is lost and Meta's retry (up to 7 days) will be discarded. OK with 1 worker.
                # The ACK still waits for this write; with a file-backed SQLiteSessionStore it
                # runs in a worker thread, so other requests and sessions keep going meanwhile.
                # A failed write returns HTTP 500 instead of raising: FastAPI drops the
                # background tasks of a request that raises, and the messages recorded before
                # the failure would then never run. Meta retries the delivery and the retry
                # skips those as duplicates (#309).
                if (
                    runner is not None
                    and hasattr(runner, "session_store")
                    and runner.session_store is not None
                ):
                    store = runner.session_store
                    try:
                        is_new = await _run_blocking(
                            store, functools.partial(store.record_processed_message, wamid)
                        )
                    except MessageDedupNotSupportedError:
                        logger.error(
                            "Refusing WhatsApp admission: %s does not implement "
                            "message deduplication.",
                            type(store).__name__,
                        )
                        return _admission_failed(
                            "Message deduplication is not available", queued_count
                        )
                    except Exception as err:
                        # Class names only: the store's error text is not logged.
                        logger.error(
                            "Refusing WhatsApp admission: %s.record_processed_message raised "
                            "%s; %d earlier message(s) of this delivery stay queued and "
                            "Meta's retry delivers the rest.",
                            type(store).__name__,
                            type(err).__name__,
                            queued_count,
                        )
                        return _admission_failed("Message deduplication failed", queued_count)
                    if not is_new:
                        logger.info(f"Skipping duplicate wamid: {_wamid_ref(wamid)}")
                        continue

                queued_count += 1
                if not accepted:
                    # One task for the whole delivery, added with its first message so that a
                    # later dedup failure still runs what was accepted. It starts after the
                    # response, when ``accepted`` is complete.
                    background_tasks.add_task(self._process_delivery_background, accepted=accepted)
                accepted.setdefault(sender_phone, []).append((wamid, user_text))

            return JSONResponse(
                content={
                    "status": "success",
                    # Mask like logs: response bodies can be captured by proxies/APM (#175).
                    "sender": _mask_phone(first_sender),
                    "messages_queued": queued_count,
                }
            )

    def _extract_messages(self, payload: dict[str, Any]) -> list[tuple[str, str, str | None]]:
        """Extract all (wamid, sender_phone, text_or_None) from a webhook payload.

        Handles Meta Cloud API (entry[].changes[].value.messages[]) and generic formats.
        Returns an empty list for status-update notifications.

        ``reaction`` and ``system`` events are ignored (no outbound reply). Other
        non-text types yield ``text_or_None=None`` so the background worker can
        send the unsupported-media notice. Malformed nested shapes are skipped
        with a warning so a signed webhook never raises into a 500.

        Messages of a change whose ``metadata.phone_number_id`` differs from the
        configured ``phone_number_id`` are skipped with a warning.

        The sender is the ``from`` phone number or, when Meta sends none, the business-scoped
        user ID in ``from_user_id``. A message with neither is skipped with a warning.
        """
        results: list[tuple[str, str, str | None]] = []

        def _warn_malformed(kind: str) -> None:
            logger.warning("Ignoring malformed WhatsApp webhook %s (no content logged).", kind)

        # 1. Standard Meta Cloud API format
        entries = payload.get("entry", [])
        if not isinstance(entries, list):
            _warn_malformed("entry")
            entries = []

        for entry in entries:
            if not isinstance(entry, dict):
                _warn_malformed("entry item")
                continue
            changes = entry.get("changes", [])
            if not isinstance(changes, list):
                _warn_malformed("changes")
                continue
            for change in changes:
                if not isinstance(change, dict):
                    _warn_malformed("changes item")
                    continue
                value = change.get("value", {})
                if value is None:
                    _warn_malformed("value")
                    continue
                if not isinstance(value, dict):
                    _warn_malformed("value")
                    continue
                messages = value.get("messages", [])
                if messages is None:
                    continue
                if not isinstance(messages, list):
                    _warn_malformed("messages")
                    continue
                if messages and self._is_for_another_number(value):
                    # Skipped before deduplication, so that the channel configured for
                    # that number still accepts the same event on a shared store (#370).
                    logger.warning(
                        "Ignoring WhatsApp messages sent to another business number: the "
                        "webhook change does not match the configured phone_number_id."
                    )
                    continue
                for msg in messages:
                    if not isinstance(msg, dict):
                        _warn_malformed("messages item")
                        continue
                    wamid = msg.get("id") or _fallback_wamid(msg)
                    msg_type = msg.get("type", "text")
                    if msg_type in ("reaction", "system"):
                        # Acknowledge silently: no unsupported-media reply.
                        continue
                    sender = msg.get("from")
                    if not sender and _is_whatsapp_user_id(msg.get("from_user_id")):
                        # Meta omits "from" for users who hide their phone number (#369).
                        sender = msg["from_user_id"]
                    if not sender:
                        logger.warning(
                            "Ignoring a WhatsApp message without a sender phone number or "
                            "user ID: no turn runs and the user gets no reply."
                        )
                        continue
                    if msg_type == "text":
                        text_node = msg.get("text", {})
                        if isinstance(text_node, str):
                            _warn_malformed("text")
                            continue
                        if not isinstance(text_node, dict):
                            _warn_malformed("text")
                            continue
                        body = text_node.get("body")
                        results.append((str(wamid), str(sender), str(body) if body else None))
                    else:
                        results.append((str(wamid), str(sender), None))

        # 2. Generic / Evolution API format.
        # Meta Cloud API payloads always carry ``entry``. Never fall through to the
        # generic extractor for them: ignored reaction/system events would otherwise
        # be revived by top-level ``from`` / ``text`` fields.
        if not results and "entry" not in payload:
            sender = payload.get("phone") or payload.get("from") or payload.get("sender")
            if sender:
                wamid = payload.get("id") or payload.get("wamid") or f"gen_{uuid.uuid4().hex}"
                body = payload.get("message") or payload.get("text") or payload.get("body")
                results.append((str(wamid), str(sender), str(body) if body else None))

        return results

    def _is_for_another_number(self, value: dict[str, Any]) -> bool:
        """Whether a change names a business number other than the configured one.

        False when either side has no usable ``phone_number_id``.
        """
        metadata = value.get("metadata")
        received = metadata.get("phone_number_id") if isinstance(metadata, dict) else None
        if isinstance(received, bool) or not isinstance(received, (str, int)):
            return False
        if not self.phone_number_id or received == "":
            return False
        return str(received) != str(self.phone_number_id)

    async def _process_delivery_background(
        self, accepted: dict[str, list[tuple[str, str | None]]]
    ) -> None:
        """Process one delivery: senders concurrently, each sender's messages in order."""
        slots = asyncio.Semaphore(self.max_concurrent_senders)

        async def process_sender(sender_phone: str, messages: list[tuple[str, str | None]]) -> None:
            async with slots:
                for wamid, user_text in messages:
                    await self._process_message_background(
                        wamid=wamid, sender_phone=sender_phone, user_text=user_text
                    )

        # Awaited here, so the server's graceful shutdown still waits for every sender and
        # cancelling this task cancels them all. return_exceptions keeps one sender's
        # cancellation (the only thing _process_message_background lets out) from ending
        # the wait for the others.
        results = await asyncio.gather(
            *(process_sender(phone, messages) for phone, messages in accepted.items()),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def _process_message_background(
        self, wamid: str, sender_phone: str, user_text: str | None
    ) -> None:
        """Process one WhatsApp message asynchronously with full anti-500 error shield."""
        masked_phone = _mask_phone(sender_phone)
        reference = _wamid_ref(wamid)
        try:
            if user_text is None:
                if self.access_token and self.phone_number_id:
                    await self._send_outbound_whatsapp(
                        to_phone=sender_phone, text=self.unsupported_media_message
                    )
                return

            # The Runner applies both limits: the wait for the session lock and, once it is
            # held, the turn itself. They reach it through a context variable so that
            # dispatch_async() keeps its signature.
            loop = asyncio.get_running_loop()
            sender_key = "user_id" if _is_whatsapp_user_id(sender_phone) else "phone"
            turn_limit = self.llm_timeout_seconds
            # No turn limit (None, inf or nan) means no backstop either.
            backstop: float | None = None
            if turn_limit is not None and not math.isnan(turn_limit) and turn_limit != math.inf:
                backstop = (
                    self.queue_timeout_seconds
                    + max(turn_limit, 0.0)
                    + _DISPATCH_BACKSTOP_GRACE_SECONDS
                )
            limits_token = _dispatch_limits.set(
                _DispatchLimits(
                    wait_deadline=loop.time() + self.queue_timeout_seconds,
                    turn_timeout=turn_limit,
                )
            )
            try:
                response: AgentResponse = await _within(
                    backstop,
                    self.dispatch_async(
                        session_id=sender_phone,
                        message=user_text,
                        metadata={
                            "channel": "whatsapp",
                            sender_key: sender_phone,
                            "wamid": wamid,
                        },
                    ),
                    _DispatchBackstopTimeout,
                )
                reply_text = response.content
            except _SessionWaitTimeout:
                logger.error(
                    f"Session busy: wamid={reference} from {masked_phone} waited "
                    f"{self.queue_timeout_seconds}s (queue_timeout_seconds) behind earlier turns "
                    "of the same session; its turn was not run."
                )
                reply_text = self.fallback_message
            except _TurnTimeout:
                logger.error(
                    f"Turn timed out after {turn_limit}s (llm_timeout_seconds) "
                    f"for wamid={reference} from {masked_phone}; the turn was rolled back."
                )
                reply_text = self.fallback_message
            except _DispatchBackstopTimeout:
                logger.error(
                    f"Dispatch backstop expired after {backstop}s for wamid={reference} from "
                    f"{masked_phone}: dispatch_async() did not finish within "
                    "queue_timeout_seconds + llm_timeout_seconds + "
                    f"{_DISPATCH_BACKSTOP_GRACE_SECONDS}s, so the Runner's limits were not "
                    "applied (a dispatch_async() override that does not call Runner.run_async()?)."
                )
                reply_text = self.fallback_message
            except asyncio.TimeoutError as err:
                logger.error(
                    "TimeoutError raised while dispatching wamid=%s from %s "
                    "(not a channel limit):\n%s",
                    reference,
                    masked_phone,
                    _masked_traceback(err, sender_phone, wamid),
                )
                reply_text = self.fallback_message
            except Exception as err:
                logger.error(
                    "Error dispatching wamid=%s from %s (%s):\n%s",
                    reference,
                    masked_phone,
                    type(err).__name__,
                    _masked_traceback(err, sender_phone, wamid),
                )
                reply_text = self.fallback_message
            finally:
                _dispatch_limits.reset(limits_token)

            if self.access_token and self.phone_number_id:
                await self._send_outbound_whatsapp(to_phone=sender_phone, text=reply_text)

        except Exception as unhandled:
            logger.error(
                "Unhandled error in BG task wamid=%s from %s (%s):\n%s",
                reference,
                masked_phone,
                type(unhandled).__name__,
                _masked_traceback(unhandled, sender_phone, wamid),
            )
            if self.access_token and self.phone_number_id:
                try:
                    await self._send_outbound_whatsapp(
                        to_phone=sender_phone, text=self.fallback_message
                    )
                except Exception as fb_err:
                    logger.error(
                        "Failed to deliver fallback to %s (%s):\n%s",
                        masked_phone,
                        type(fb_err).__name__,
                        _masked_traceback(fb_err, sender_phone, wamid),
                    )

    async def _send_outbound_whatsapp(self, to_phone: str, text: str) -> None:
        """Send message back to user via Meta WhatsApp Cloud API, chunking long replies.

        Stops after the first chunk that definitively fails so later chunks are
        not posted with a silent gap. Empty/whitespace-only replies are replaced
        with ``fallback_message`` before splitting (Meta rejects empty bodies).
        """
        if not (text or "").strip():
            text = self.fallback_message
        chunks = split_message(text, max_len=4096)
        for chunk in chunks:
            ok = await self._send_single_outbound_whatsapp(to_phone=to_phone, text=chunk)
            if not ok:
                return

    def _outbound_secrets(self) -> list[str | None]:
        """Secrets to redact from outbound HTTP error bodies and logs."""
        return [self.access_token, self.app_secret, self.verify_token]

    def _redact_outbound(self, text: str, phone: str) -> str:
        """Redact credentials and the recipient before truncating any log excerpt."""
        text = _redact_secrets(text, self._outbound_secrets())
        return text.replace(phone, _mask_phone(phone)) if phone else text

    async def _send_single_outbound_whatsapp(self, to_phone: str, text: str) -> bool:
        """Send a single text message chunk via Meta WhatsApp Cloud API with retries and 24h detection.

        Returns True on success, False when the chunk is abandoned after a
        definitive failure (so the multi-chunk loop can stop).
        """
        import random

        masked = _mask_phone(to_phone)
        if not self.access_token or not _is_valid_header_secret(self.access_token):
            logger.error(
                f"Cannot send outbound WhatsApp message to {masked}: access_token is missing "
                "or contains spaces, control characters, or non-ASCII characters."
            )
            return False

        url = f"https://graph.facebook.com/{self.api_version}/{self.phone_number_id}/messages"
        headers = {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json",
        }
        body = {
            "messaging_product": "whatsapp",
            # Meta takes a user ID in "recipient" and a phone number in "to".
            "recipient" if _is_whatsapp_user_id(to_phone) else "to": to_phone,
            "type": "text",
            "text": {"body": text},
        }

        retries = 0
        while True:
            try:
                async with self._httpx.AsyncClient() as client:
                    res = await client.post(
                        url,
                        json=body,
                        headers=headers,
                        timeout=10.0,
                        follow_redirects=False,
                    )

                    if 200 <= res.status_code < 300:
                        return True

                    if 300 <= res.status_code < 400:
                        logger.error(
                            f"WhatsApp outbound request to {masked} was redirected "
                            f"(HTTP {res.status_code}); redirects are not followed."
                        )
                        return False

                    # Handle 429 Too Many Requests: respect Retry-After header + jitter
                    if res.status_code == 429:
                        if retries < self.max_outbound_retries:
                            retry_after_str = res.headers.get("Retry-After")
                            parsed_retry_after: float | None = None
                            if retry_after_str:
                                try:
                                    parsed_retry_after = float(retry_after_str)
                                except (ValueError, TypeError):
                                    parsed_retry_after = None
                                else:
                                    if not math.isfinite(parsed_retry_after) or parsed_retry_after < 0:
                                        parsed_retry_after = None

                            if parsed_retry_after is not None:
                                base_delay = parsed_retry_after
                            else:
                                base_delay = self.outbound_base_delay * (2**retries)

                            jitter = random.uniform(0.0, 0.25 * base_delay)
                            delay = min(self.outbound_max_delay, base_delay + jitter)

                            logger.warning(
                                f"Rate limited by Meta (HTTP 429) for {masked}. "
                                f"Retrying in {delay:.2f}s (attempt {retries + 1}/{self.max_outbound_retries})..."
                            )
                            await asyncio.sleep(delay)
                            retries += 1
                            continue
                        logger.error(f"Max retries exceeded for {masked} after HTTP 429.")
                        return False

                    # Inspect Meta error payload for 24h window expiration (error code 131047)
                    try:
                        err_data = res.json().get("error", {})
                        err_code = err_data.get("code")
                        if err_code == 131047:
                            logger.warning(
                                f"24h messaging window expired for {masked}. Use template messages."
                            )
                            if self.on_24h_window_expired:
                                try:
                                    # Call, then await any awaitable result: this covers async
                                    # functions, objects with an async __call__, partials and
                                    # sync functions returning a coroutine (#175). Sync hooks
                                    # still run inline on the event loop.
                                    hook_result = self.on_24h_window_expired(to_phone)
                                    if inspect.isawaitable(hook_result):
                                        await hook_result
                                except Exception as hook_err:
                                    logger.error(
                                        f"Error executing on_24h_window_expired hook for {masked}: "
                                        f"{self._redact_outbound(str(hook_err), to_phone)}"
                                    )
                            return False
                    except Exception as parse_err:
                        safe_parse_err = self._redact_outbound(_describe_error(parse_err), to_phone)
                        safe_raw = _body_excerpt(self._redact_outbound(res.text, to_phone), limit=150)
                        logger.warning(
                            f"Unable to parse Meta error payload for {masked}: "
                            f"{safe_parse_err} (raw: {safe_raw})"
                        )

                    # Non-retriable 4xx/5xx: log error with masked phone, redacted & bounded body
                    safe_body = _body_excerpt(self._redact_outbound(res.text, to_phone))
                    logger.error(
                        f"Failed to send outbound WhatsApp message to {masked}: "
                        f"{res.status_code} - {safe_body}"
                    )
                    return False

            # ONLY retry on connect errors (connection failed before request could be accepted by Meta)
            except (self._httpx.ConnectError, self._httpx.ConnectTimeout) as net_err:
                safe_net_err = self._redact_outbound(_describe_error(net_err), to_phone)
                if retries < self.max_outbound_retries:
                    base_delay = self.outbound_base_delay * (2**retries)
                    jitter = random.uniform(0.0, 0.25 * base_delay)
                    delay = min(self.outbound_max_delay, base_delay + jitter)
                    logger.warning(
                        f"Connect error calling WhatsApp API for {masked} "
                        f"({type(net_err).__name__}): {safe_net_err}. "
                        f"Retrying in {delay:.2f}s (attempt {retries + 1}/{self.max_outbound_retries})..."
                    )
                    await asyncio.sleep(delay)
                    retries += 1
                    continue
                logger.error(
                    f"Max retries exceeded for {masked} after connect error "
                    f"({type(net_err).__name__}): {safe_net_err}"
                )
                return False

            # Read/Write timeouts must NOT retry because Meta may have already received and delivered the message
            except (self._httpx.ReadTimeout, self._httpx.WriteTimeout) as timeout_err:
                safe_timeout_err = self._redact_outbound(_describe_error(timeout_err), to_phone)
                logger.error(
                    f"Read/write timeout sending outbound message to {masked} "
                    f"({type(timeout_err).__name__}): {safe_timeout_err}. "
                    "Not retrying to prevent duplicate message dispatch."
                )
                return False

            except Exception as err:
                safe_err = self._redact_outbound(_describe_error(err), to_phone)
                logger.error(
                    f"Error calling WhatsApp Cloud API for {masked} "
                    f"({type(err).__name__}): {safe_err}"
                )
                return False

    def run(self, host: str = "0.0.0.0", port: int = 8000, **kwargs: Any) -> None:
        """Launch the FastAPI webhook server using uvicorn."""
        self._ensure_runner_attached()
        self._uvicorn.run(self.app, host=host, port=port, **kwargs)
