🌐 Language: **English** | [Español](es/MIGRATION_0.5.md)

# Migrating to 0.5.0

> This guide covers the upgrade from `0.4.x` to `0.5.0`. The later `0.5.x` releases are
> described in the [changelog](../CHANGELOG.md): `0.5.1` requires `model` on an `Agent` with a
> non-Gemini `provider` or a `base_url`, `0.5.2` changes several failure paths, and `0.5.3`
> makes `Runner.run()` wait for the turns queued with `spawn_turn()`. None of them removes or
> renames any public API.

## Exhausted tool iterations raise `MaxIterationsError`

In 0.4.x, reaching `max_tool_iterations` saved an internal fallback as a model
reply and returned it in `AgentResponse.content`. In 0.5.0, this outcome raises
`MaxIterationsError` after restoring the session's pre-turn history, active agent,
and metadata. Side effects from tools that have already run persist.

Replace comparisons against the old fallback text with an exception handler.
`agent_name`, `max_tool_iterations`, and `tool_calls_executed` identify the agent,
limit, and executed tool names.

```python
from chatflow_agent import MaxIterationsError

try:
    reply = (await runner.run_async(session_id, text)).content
except MaxIterationsError:
    reply = "I could not finish that request. Please try again."
```

Use an integer of at least 1 for `max_tool_iterations` and at least 0 for
`max_handoffs_per_turn`. Boolean values and non-integers raise
`ConfigurationError`. A handoff limit of 0 disables handoffs.

Telegram and WhatsApp handle the error with their configured
`fallback_message`. The CLI prints the error and continues reading input.

## Deprecated `webhook` extra

The optional `webhook` extra is deprecated in `0.5.0` and scheduled for removal
in `0.6.0`. Throughout `0.5.x`, `pip install "chatflow-agent[webhook]"` continues
to install the same `fastapi` and `uvicorn` dependencies as before, and
`chatflow-agent[all]` (now defined as `chatflow-agent[telegram,whatsapp]`)
installs the exact same package set.

This deprecation affects only the `webhook` packaging extra, not webhook
functionality (`WhatsAppChannel` is unchanged). Update your installation command
before upgrading to `0.6.0`:

- For `WhatsAppChannel`: `pip install "chatflow-agent[whatsapp]"`
- For a custom FastAPI service: `pip install chatflow-agent fastapi uvicorn`
- For `examples/webhook_api_service.py`: `pip install chatflow-agent starlette uvicorn`

## Non-finite numbers in SQLite session metadata

In 0.4.x, `SQLiteSessionStore` stored `float("nan")`, `float("inf")`, and
`float("-inf")` in session metadata as `NaN`, `Infinity`, and `-Infinity`. Those
tokens are not valid JSON (RFC 8259), so strict parsers that read the
`metadata_json` column rejected the row. In 0.5.0, writing a non-finite number
to SQLite session metadata raises `JsonCodecError`, at the top level or nested
in lists and dicts:

- `store.get_or_create(..., metadata=...)` raises before the session is created.
- `session.update_metadata(...)` and `session.set_active_agent(agent, context_updates)`
  called outside a turn raise and leave memory and the database unchanged.
- During a `Runner` turn, the `metadata` argument of `run_async()` / `run()`, handoff
  `context_updates`, and direct changes to `session.metadata` are checked when the
  turn commits. The turn raises `JsonCodecError` and its history, active agent,
  and metadata are rolled back.

Rows written by earlier releases keep loading. A stored non-finite value is
kept while no write replaces its top-level key; writing that key again requires
a finite value. The in-memory `SessionStore` does not encode metadata as JSON
and is unchanged.

Store a finite number, `None`, or a string instead:

```python
import math

score = compute_score()
await runner.run_async(
    session_id,
    text,
    metadata={"score": score if math.isfinite(score) else None},
)
```

## Message deduplication in custom session stores

In 0.4.x, a custom store built on `BaseSessionStore` inherited
`is_message_processed()`, which always returned `False`, and
`record_processed_message()`, which always returned `True`. Every message id was
treated as new, so `WhatsAppChannel` never skipped a duplicate delivery from Meta.
In 0.5.0 ([#261](https://github.com/GustavoBaranda/chatflow-agent/issues/261)),
both inherited methods raise `MessageDedupNotSupportedError` and do not store the
id, and `BaseSessionStore.supports_message_dedup` is `False`.

`SessionStore`, `SQLiteSessionStore`, and subclasses that inherit their
implementations already record ids and need no change. A custom store that
never calls these methods (for example, one used only with `CLIChannel` or
`TelegramChannel`) also needs no change.

A custom store used with `WhatsAppChannel` must implement deduplication:
otherwise the webhook returns HTTP 500 with `detail`
`Message deduplication is not available`, does not queue the message, and does
not record the id. To implement it, override both methods and set the flag.
Setting `supports_message_dedup = True` without the overrides still raises, and
overriding only one method leaves the other one raising.
`record_processed_message()` must check and record the id atomically and return
`True` only for a new id:

```python
import threading
from typing import ClassVar

from chatflow_agent import BaseSessionStore


class MyStore(BaseSessionStore):
    supports_message_dedup: ClassVar[bool] = True

    def __init__(self) -> None:
        self._seen: set[str] = set()
        self._seen_lock = threading.Lock()

    def is_message_processed(self, message_id: str) -> bool:
        with self._seen_lock:
            return message_id in self._seen

    def record_processed_message(self, message_id: str) -> bool:
        with self._seen_lock:
            if message_id in self._seen:
                return False
            self._seen.add(message_id)
            return True

    # get_or_create(), get(), delete(), list_sessions(), and clear() as before.
```

This example keeps ids in one process without expiry. A store shared by several
processes needs an atomic check-and-record in its backend, such as a unique
key with insert-if-absent, and a retention policy for old ids.
