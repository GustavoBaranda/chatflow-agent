"""Telegram channel adapter using python-telegram-bot."""

import asyncio
import contextlib
import datetime
import logging
import math
import numbers
import warnings
from typing import Any

from chatflow_agent.channels.base import BaseChannel, split_message
from chatflow_agent.exceptions import ConfigurationError, DependencyError
from chatflow_agent.types import AgentResponse

logger = logging.getLogger("chatflow_agent.telegram")

_MAX_OUTBOUND_RETRIES = 3
_DEFAULT_MAX_RETRY_AFTER_SECONDS = 60.0


def _validate_turn_timeout(value: object) -> float | None:
    """Return ``None`` or ``float(value)`` when it is a finite number of seconds > 0.

    Booleans, zero, negatives, non-finite numbers, and non-numeric types raise
    ``ConfigurationError``.
    """
    if value is None:
        return None
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        try:
            seconds = float(value)
        except (OverflowError, TypeError, ValueError):
            seconds = math.inf
        if math.isfinite(seconds) and seconds > 0.0:
            return seconds
    raise ConfigurationError(
        "TelegramChannel 'turn_timeout' must be a finite number of seconds > 0 "
        f"or None (not a bool), got invalid {type(value).__name__} value."
    )


def _validate_max_retry_after_seconds(value: object) -> float:
    """Return ``float(value)`` if it is a finite non-negative real number (not a bool)."""
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        try:
            seconds = float(value)
        except (OverflowError, TypeError, ValueError):
            seconds = math.inf
        if math.isfinite(seconds) and seconds >= 0.0:
            return seconds
    raise ConfigurationError(
        "TelegramChannel 'max_retry_after_seconds' must be a finite number of seconds >= 0 "
        f"(not a bool), got invalid {type(value).__name__} value."
    )


def _retry_after_seconds(
    err: Any,
    warning_cls: type[Warning] = DeprecationWarning,
) -> float:
    """Extract a non-negative finite delay in seconds from a Telegram ``RetryAfter`` error."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=warning_cls)
        raw: Any = getattr(err, "retry_after", None)
    if isinstance(raw, datetime.timedelta):
        seconds = raw.total_seconds()
    elif isinstance(raw, bool):
        return 0.0
    else:
        try:
            seconds = float(raw)
        except (TypeError, ValueError):
            return 0.0
    if not math.isfinite(seconds) or seconds < 0.0:
        return 0.0
    return seconds


class TelegramChannel(BaseChannel):
    """Telegram bot integration supporting async polling and multi-agent dispatching.

    ``turn_timeout`` (keyword-only, default ``None``) is forwarded to
    ``Runner.run_async()``. ``None`` leaves the turn unbounded, which is the
    previous behavior. Set a positive finite limit in production, especially when
    ``concurrent_updates`` is ``False`` or tools are synchronous: one stalled turn
    otherwise holds every later update. On expiry the turn is rolled back, the user
    receives ``fallback_message``, and the handler returns so the next update can run.
    A synchronous tool that already started keeps running and fences only that chat.
    """

    def __init__(
        self,
        token: str,
        start_message: str = "Hello! I am your AI multi-agent assistant. How can I help you today?",
        fallback_message: str = (
            "Disculpa, ocurrió un inconveniente al procesar tu solicitud. "
            "Por favor intenta nuevamente en unos momentos."
        ),
        allowed_updates: list[str] | None = None,
        *,
        concurrent_updates: bool | int | Any = False,
        max_retry_after_seconds: float = _DEFAULT_MAX_RETRY_AFTER_SECONDS,
        turn_timeout: float | None = None,
        unsupported_media_message: str
        | None = "Por el momento solo puedo procesar mensajes de texto.",
    ) -> None:
        super().__init__()
        self.token = token
        self.start_message = start_message
        self.fallback_message = fallback_message
        self.unsupported_media_message = unsupported_media_message
        self.allowed_updates = allowed_updates
        self.concurrent_updates = concurrent_updates

        # Verify optional dependencies
        try:
            from telegram import Update
            from telegram.constants import ChatAction
            from telegram.error import BadRequest, Forbidden, NetworkError, RetryAfter
            from telegram.ext import Application, BaseUpdateProcessor, filters
            from telegram.warnings import PTBDeprecationWarning
        except ImportError as err:
            raise DependencyError(
                feature="TelegramChannel",
                extra_package="telegram",
            ) from err

        if isinstance(concurrent_updates, bool):
            pass
        elif isinstance(concurrent_updates, int):
            if concurrent_updates < 1:
                raise ConfigurationError(
                    "TelegramChannel 'concurrent_updates' must be a positive integer, "
                    f"a boolean, or a BaseUpdateProcessor instance, got {concurrent_updates!r}."
                )
        elif not isinstance(concurrent_updates, BaseUpdateProcessor):
            raise ConfigurationError(
                "TelegramChannel 'concurrent_updates' must be a boolean, a positive integer, "
                f"or a BaseUpdateProcessor instance, got {type(concurrent_updates).__name__}."
            )

        self.max_retry_after_seconds: float = _validate_max_retry_after_seconds(
            max_retry_after_seconds
        )
        self.turn_timeout: float | None = _validate_turn_timeout(turn_timeout)

        self._update_cls = Update
        self._action_cls = ChatAction
        self._retry_after_cls = RetryAfter
        self._bad_request_cls = BadRequest
        self._forbidden_cls = Forbidden
        self._network_error_cls = NetworkError
        self._ptb_deprecation_warning_cls: type[Warning] = PTBDeprecationWarning
        self._filters = filters

        # Initialize python-telegram-bot application
        self.app = (
            Application.builder()
            .token(self.token)
            .concurrent_updates(self.concurrent_updates)
            .build()
        )
        self._setup_handlers()

    def _setup_handlers(self) -> None:
        """Register Telegram command and message handlers."""
        from telegram.ext import CommandHandler, MessageHandler, filters

        self.app.add_handler(CommandHandler("start", self._handle_start))
        self.app.add_handler(CommandHandler("reset", self._handle_reset))
        self.app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self._handle_message))
        if self.unsupported_media_message is not None:
            self.app.add_handler(
                MessageHandler(filters.ATTACHMENT & ~filters.TEXT, self._handle_media)
            )

    async def _handle_media(self, update: Any, context: Any) -> None:
        """Reply to attachments without dispatching a turn, even if they have a caption."""
        if self.unsupported_media_message is not None and update.effective_chat and update.message:
            await self._send_chunks(update, split_message(self.unsupported_media_message))

    async def _handle_start(self, update: Any, context: Any) -> None:
        """Respond to /start command."""
        if update.message:
            await update.message.reply_text(self.start_message)

    async def _handle_reset(self, update: Any, context: Any) -> None:
        """Clear memory for current chat via /reset command."""
        if not update.effective_chat or not update.message:
            return

        # Restrict /reset in group and supergroup chats to creators and administrators
        if getattr(update.effective_chat, "type", None) in ("group", "supergroup"):
            is_admin = False
            if update.effective_user and hasattr(context, "bot") and context.bot:
                try:
                    member = await context.bot.get_chat_member(
                        chat_id=update.effective_chat.id,
                        user_id=update.effective_user.id,
                    )
                    if getattr(member, "status", None) in ("creator", "administrator"):
                        is_admin = True
                except Exception as err:
                    logger.error(
                        f"Failed to verify chat member permissions for /reset ({type(err).__name__})."
                    )
                    is_admin = False

            if not is_admin:
                await update.message.reply_text("Only group admins can reset the conversation.")
                return

        chat_id = str(update.effective_chat.id)
        if self.runner:
            await self.runner.reset_session_async(chat_id)
        await update.message.reply_text("Conversation memory has been reset.")

    async def _send_fallback(self, update: Any) -> None:
        """Send the configured fallback message without letting a second error escape."""
        try:
            await update.message.reply_text(self.fallback_message)
        except Exception as err:
            logger.error(f"Failed to send Telegram fallback message ({type(err).__name__}).")

    async def _send_chunk(self, update: Any, chunk: str) -> bool:
        """Send one reply chunk, waiting and retrying on bounded ``RetryAfter`` errors."""
        retries = 0
        while True:
            try:
                await update.message.reply_text(chunk)
                return True
            except self._retry_after_cls as err:
                delay = _retry_after_seconds(err, self._ptb_deprecation_warning_cls)
                if delay > self.max_retry_after_seconds:
                    logger.error(
                        f"Telegram flood control: requested retry delay ({delay:.2f}s) exceeds "
                        f"max_retry_after_seconds ({self.max_retry_after_seconds:.2f}s); "
                        f"aborting reply ({type(err).__name__})."
                    )
                    return False
                if retries < _MAX_OUTBOUND_RETRIES:
                    retries += 1
                    logger.warning(
                        f"Telegram flood control: retrying in {delay:.2f}s "
                        f"(attempt {retries}/{_MAX_OUTBOUND_RETRIES})..."
                    )
                    await asyncio.sleep(delay)
                    continue
                logger.error(
                    f"Telegram flood control: max retries ({_MAX_OUTBOUND_RETRIES}) "
                    f"exceeded while sending reply ({type(err).__name__})."
                )
                return False

    async def _handle_reply_error(self, update: Any, err: Exception, *, sent_any: bool) -> None:
        """React to a failed reply chunk (#311). Logs name the class only.

        ``BadRequest`` is checked before ``NetworkError``, its base class in
        python-telegram-bot; ``TimedOut`` is the other ``NetworkError`` subclass.
        """
        name = type(err).__name__
        if isinstance(err, self._bad_request_cls):
            logger.error(f"Telegram rejected the reply ({name}).")
        elif isinstance(err, self._forbidden_cls):
            # Usually the user blocked the bot or left the chat: a fallback would fail too.
            logger.error(f"Telegram refused the reply ({name}); fallback_message is not sent.")
            return
        elif isinstance(err, self._network_error_cls):
            # Delivery is uncertain: the chunk may have reached the chat, so sending the
            # fallback or retrying could duplicate or contradict it.
            logger.error(
                f"Telegram reply delivery is uncertain ({name}); fallback_message is not sent "
                "and the reply is not retried."
            )
            return
        else:
            # Same message as before #311 for errors outside the cases above.
            logger.error(f"Error processing Telegram message ({name}).")
        if not sent_any:
            await self._send_fallback(update)

    async def _handle_message(self, update: Any, context: Any) -> None:
        """Process standard incoming text messages from Telegram with error resilience."""
        if not update.effective_chat or not update.message or not update.message.text:
            return

        chat_id = str(update.effective_chat.id)
        user_text = update.message.text
        user_name = update.effective_user.username if update.effective_user else None

        # Display typing indicator while processing
        try:
            await context.bot.send_chat_action(
                chat_id=update.effective_chat.id,
                action=self._action_cls.TYPING,
            )
        except Exception:
            pass

        try:
            response: AgentResponse = await self.dispatch_async(
                session_id=chat_id,
                message=user_text,
                metadata={
                    "channel": "telegram",
                    "chat_id": chat_id,
                    "username": user_name,
                },
                turn_timeout=self.turn_timeout,
            )
            reply_text = response.content
            if not (reply_text or "").strip():
                reply_text = self.fallback_message
            chunks = split_message(reply_text, max_len=4096)
        except asyncio.TimeoutError:
            # The runner already rolled the turn back. Do not log the user text or the
            # bot token; the handler then returns so the next update can be processed.
            logger.error(
                f"Turn timed out after {self.turn_timeout}s (turn_timeout) "
                f"for chat_id={chat_id}; the turn was rolled back."
            )
            await self._send_fallback(update)
            return
        except Exception as err:
            logger.error(f"Error processing Telegram message ({type(err).__name__}).")
            await self._send_fallback(update)
            return

        await self._send_chunks(update, chunks)

    async def _send_chunks(self, update: Any, chunks: list[str]) -> None:
        """Deliver a reply with bounded retries and at most one fallback."""
        sent_any = False
        for chunk in chunks:
            try:
                if not await self._send_chunk(update, chunk):
                    return
            except Exception as err:
                await self._handle_reply_error(update, err, sent_any=sent_any)
                return
            sent_any = True

    def run(self, **kwargs: Any) -> None:
        """Start polling for Telegram updates.

        The attached runner's connection-pooling scope (``async with runner:``) is open for
        the application's lifetime: it is entered in ``post_init`` and closed in
        ``post_shutdown``, after PTB has finished processing pending updates. Callbacks
        already set on ``self.app.post_init``/``post_shutdown`` run inside the scope and are
        restored when polling ends. If a stop signal interrupts ``post_init``, it is cancelled
        at shutdown before the scope closes. If PTB's shutdown fails or is interrupted before
        ``post_shutdown`` completes, the scope is still closed before the event loop is
        (``close_loop`` keeps its meaning).
        """
        runner = self._ensure_runner_attached()
        user_post_init = self.app.post_init
        user_post_shutdown = self.app.post_shutdown
        close_loop = kwargs.pop("close_loop", True)
        scope = contextlib.AsyncExitStack()
        scope_open = False
        post_init_task: asyncio.Task[Any] | None = None
        post_shutdown_task: asyncio.Task[Any] | None = None

        async def close_scope() -> None:
            nonlocal scope_open
            scope_open = False
            await scope.aclose()  # a no-op if the scope was never opened or is already closed

        async def post_init(app: Any) -> None:
            nonlocal post_init_task, scope_open
            post_init_task = asyncio.current_task()
            # Open first, so a user post_init can already use pooled connections.
            await scope.enter_async_context(runner)
            scope_open = True
            if user_post_init is not None:
                await user_post_init(app)

        async def post_shutdown(app: Any) -> None:
            nonlocal post_shutdown_task
            post_shutdown_task = asyncio.current_task()
            try:
                # A stop signal during post_init makes PTB move on without waiting for it.
                # Cancel it here, as asyncio.run would, instead of leaving it to run on during
                # shutdown and be destroyed pending when PTB closes the loop.
                await _cancel_and_wait(post_init_task)
                if user_post_shutdown is not None:
                    await user_post_shutdown(app)
            finally:
                await close_scope()

        def shutdown_unfinished() -> bool:
            pending = [
                t for t in (post_init_task, post_shutdown_task) if t is not None and not t.done()
            ]
            return scope_open or bool(pending)

        async def finish_shutdown() -> None:
            # PTB raised before post_shutdown, or a second stop signal interrupted it. The
            # user's post_shutdown is not called here: PTB skipped it.
            await _cancel_and_wait(post_init_task)
            await _cancel_and_wait(post_shutdown_task)  # its finally closes the scope
            await close_scope()

        # PTB closes its loop before run_polling returns, which would leave no loop to close
        # the scope on if post_shutdown never completed. So PTB is told not to close it, and
        # it is closed here instead, after that cleanup. The loop is chosen as PTB chooses it;
        # the marker shows whether PTB ran it (it doesn't when it fails before starting),
        # which is exactly when PTB would have closed it.
        loop, loop_created = _polling_event_loop()
        loop_ran: list[bool] = []
        marker = loop.call_soon(loop_ran.append, True)

        def finish_after_polling(polling_failed: bool) -> None:
            try:
                if loop_ran and shutdown_unfinished():
                    try:
                        loop.run_until_complete(finish_shutdown())
                    except Exception as err:
                        if not polling_failed:
                            raise
                        # Keep the error polling failed with; report this one.
                        logger.error(f"Failed to close the runner's connection scope: {err!r}")
            finally:
                if not loop_ran:
                    marker.cancel()
                    if loop_created and not loop.is_running() and not loop.is_closed():
                        # PTB failed before using the loop this call created for it: undo
                        # that, so no loop is left open and set as the thread's current one.
                        asyncio.set_event_loop(None)
                        loop.close()
                elif close_loop:
                    loop.close()

        self.app.post_init = post_init
        self.app.post_shutdown = post_shutdown
        logger.info("Starting Telegram bot polling...")
        try:
            try:
                self.app.run_polling(
                    allowed_updates=self.allowed_updates, close_loop=False, **kwargs
                )
            except BaseException:
                finish_after_polling(polling_failed=True)
                raise
            finish_after_polling(polling_failed=False)
        finally:
            self.app.post_init = user_post_init
            self.app.post_shutdown = user_post_shutdown


def _polling_event_loop() -> tuple[asyncio.AbstractEventLoop, bool]:
    """The event loop ``Application.run_polling`` will use, chosen as PTB 22.8 chooses it, and
    whether it was created here (there was no current loop, so this call owns it)."""
    try:
        return asyncio.get_event_loop(), False
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        return loop, True


async def _cancel_and_wait(task: "asyncio.Task[Any] | None") -> None:
    """Cancel a still-pending lifecycle hook task and wait until it has finished."""
    if task is None or task.done():
        return
    task.cancel()
    await asyncio.wait([task])
    if not task.cancelled() and task.exception() is not None:
        logger.error(f"Telegram lifecycle hook failed after it was cancelled: {task.exception()!r}")
