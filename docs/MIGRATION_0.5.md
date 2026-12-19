🌐 Language: **English** | [Español](es/MIGRATION_0.5.md)

# Migrating exhausted turns to 0.5.0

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
