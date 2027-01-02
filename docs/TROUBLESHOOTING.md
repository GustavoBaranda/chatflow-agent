# Troubleshooting

🌐 **Language:** **English** | [Español](es/TROUBLESHOOTING.md)

Common problems when installing and running `chatflow-agent`, with the exact messages the library produces and how to fix them. For design details see the [Architecture Guide](ARCHITECTURE.md); for upgrading from `0.4.x` see the [0.5 migration guide](MIGRATION_0.5.md), and from `0.3.x` start with the [0.4 migration guide](MIGRATION_0.4.md).

- [Installation](#installation)
- [API keys and provider configuration](#api-keys-and-provider-configuration)
- [WhatsApp webhook](#whatsapp-webhook)
- [Timeouts](#timeouts)
- [SQLite session stores](#sqlite-session-stores)
- [Turn observability (`turn_id`)](#turn-observability-turn_id)
- [HTTP dependency logs (`httpx` and `httpcore`)](#http-dependency-logs-httpx-and-httpcore)

---

## Installation

### A documented API does not exist after `pip install chatflow-agent`

**Cause:** an older `0.3.x` release is installed in the active environment and does not include every `0.4.0` API.

**Fix:** upgrade to the latest release, as shown in the README's [Installation & Requirements](../README.md#installation--requirements) section:

```bash
pip install --upgrade chatflow-agent
pip install --upgrade "chatflow-agent[whatsapp]"   # with an optional extra
```

### `DependencyError` when using a channel

```text
The feature '<feature>' requires optional dependencies from '<extra>'. Please install them using: pip install "chatflow-agent[<extra>]"
```

**Cause:** the core package does not install channel dependencies. `WhatsAppChannel` needs the `whatsapp` extra (FastAPI, Uvicorn) and `TelegramChannel` needs the `telegram` extra (`python-telegram-bot`).

**Fix:** run the command shown in the message (for example, `pip install "chatflow-agent[all]"` installs every extra).

---

## API keys and provider configuration

### `ProviderError: Gemini API client is not configured`

```text
Gemini API client is not configured. Set GEMINI_API_KEY environment variable or pass api_key to Runner.
```

**Cause:** no key was found in `api_key` (on the `Runner` or the `Agent`), `GEMINI_API_KEY` or `GOOGLE_API_KEY`. The error is raised when the first turn calls Gemini, not when the `Runner` is created.

**Fix:** set `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), or pass `api_key` to `Runner` or to the `Agent`. Vertex AI and Application Default Credentials are not supported.

### `ProviderError: Gemini API key is invalid`

**Cause:** the key contains spaces, control characters or non-ASCII characters. Surrounding whitespace, such as the trailing newline of a secrets file, is already stripped.

**Fix:** check the value of `GEMINI_API_KEY` or of the `api_key` you pass.

### `ProviderError: Anthropic API key is not configured`

**Cause:** `AnthropicEngine` found no key in `api_key` or `ANTHROPIC_API_KEY`.

**Fix:** set `ANTHROPIC_API_KEY` or pass `api_key`. Passing `api_key=""` deliberately sends no credential (for example, to an unauthenticated gateway).

### `ProviderError: OPENAI API key is not configured`

The same message names `XAI`, `GROQ`, or `DEEPSEEK`, with the matching variable, for those providers.

**Cause:** `OpenAIEngine` targets the provider's official endpoint, and found no key in `api_key` or in the provider's environment variable (`OPENAI_API_KEY`, `XAI_API_KEY`, `DEEPSEEK_API_KEY`, or `GROQ_API_KEY`). The engine raises before sending the request.

**Fix:** set the variable named in the message or pass `api_key`. Passing `api_key=""` deliberately sends no credential. Ollama and other local endpoints do not need a key.

### `ConfigurationError` when creating an `Agent` or the `Runner`

Invalid provider settings fail when the `Agent` is created. The `Runner` also validates every agent's engine configuration when it is created. Common messages:

| Message (beginning) | Raised by | Cause | Fix |
|---|---|---|---|
| `Unsupported provider '...'. Supported providers are: ...` | `Agent(...)` | `provider` is not a supported provider name. | Use one of the listed names, or omit `provider` and rely on `base_url` or the model name. |
| `Provider '...' does not support a custom 'base_url'.` | `Agent(...)` | `provider="gemini"` (or `"google"`) was combined with `base_url`. | Remove `base_url`. For a custom Gemini endpoint, set the `GOOGLE_GEMINI_BASE_URL` environment variable. |
| `A custom or unofficial base_url was provided (...) without an explicit api_key.` | `Runner(...)` | An environment key (for example `OPENAI_API_KEY`) is only sent to its provider's official endpoint, never to a custom `base_url`. | Pass `api_key` explicitly, or `api_key=""` if the endpoint needs no authentication. |

`ConfigurationError` also subclasses `ValueError`.

---

## WhatsApp webhook

### `ConfigurationError` when creating `WhatsAppChannel`

```text
WhatsAppChannel requires 'app_secret' when verify_signature=True (the default). ...
```

**Cause:** webhook signature verification is on by default and fails closed without the Meta app secret.

**Fix:** pass `app_secret` (for example from `WHATSAPP_APP_SECRET`). Only for local development or tests, pass `verify_signature=False`, which logs:

```text
SECURITY WARNING: Webhook signature verification is DISABLED (verify_signature=False). Do NOT use this in production.
```

### Webhook requests are rejected

| Status | `detail` | Cause |
|---|---|---|
| 403 | `Verification token mismatch` | The `hub.verify_token` sent by Meta during webhook verification does not match `verify_token`. |
| 403 | `Missing or malformed X-Hub-Signature-256 header` | The request has no `X-Hub-Signature-256: sha256=...` header. |
| 403 | `Invalid X-Hub-Signature-256 signature` | The HMAC-SHA256 of the raw body does not match; usually a wrong `app_secret`, or a proxy that changes the body before it reaches the app. |
| 411 | `Missing Content-Length header` | The request has no `Content-Length`. |
| 400 | `Invalid Content-Length header` | `Content-Length` is not a valid number. |
| 413 | `Payload size exceeds maximum limit of ... bytes` / `Payload body exceeds maximum limit of ... bytes` | The body is larger than `max_body_size` (1 MiB by default). |
| 400 | `Invalid JSON payload` / `JSON payload must be an object` | The body is not valid JSON, or is not a JSON object. |
| 500 | `Message deduplication is not available` | The attached `BaseSessionStore` does not record message ids. `supports_message_dedup` is `False` unless the store overrides `is_message_processed()` and `record_processed_message()` and sets `supports_message_dedup = True`. Setting the flag alone still raises `MessageDedupNotSupportedError`. `SessionStore` and `SQLiteSessionStore` already record ids. The webhook does not queue the message and does not store the id, so a retry is not treated as a duplicate. |
| 500 | `Message deduplication failed` | The store raised an error while recording a message id, for example a SQLite database locked past `busy_timeout`. That message and the later ones of the same delivery are not queued and their ids are not stored. Messages of the delivery recorded before the failure still run; `messages_queued` in the body counts them. Meta's retry processes only the missing ones. The log names the store class and the error class, not the error text. |

### Turns run but no replies are sent

```text
WhatsAppChannel created without outbound credentials (access_token and/or phone_number_id missing); turns will run but no WhatsApp replies will be sent.
```

**Fix:** pass both `access_token` and `phone_number_id`.

### Messages to one of several business numbers get no reply

**Log:** `Ignoring WhatsApp messages sent to another business number`

**Cause:** the channel has a `phone_number_id`, and the webhook change names a different one in
`metadata.phone_number_id`. The channel ignores those messages, because it would answer them
from the wrong number. Sample events sent from the Meta dashboard may carry a placeholder number
ID and are ignored for the same reason.

**Solution:** check that `phone_number_id` is the ID of the number that receives the messages,
not the phone number itself. To serve several numbers, create one channel, `Runner`, and session
store per number, and deliver each number's events to its own channel. Meta allows a
[callback URL per number](https://developers.facebook.com/documentation/business-messaging/whatsapp/webhooks/override/).
With a single URL and a single channel, the other numbers are not answered.

### A user without a visible phone number starts a new conversation

**Cause:** Meta leaves out the `from` field when a user has adopted a username and their phone
number is not available. The channel then uses the business-scoped user ID in `from_user_id`, for
example `US.13491208655302741918`, as the session ID, and sends the reply to that ID. The metadata
has `user_id` instead of `phone`, and `on_24h_window_expired` receives the same ID. The channel does
not link that ID with a phone number, so if Meta stops or starts sending the number of a user, that
user gets a new session. Meta also changes the ID when the user changes their phone number.

**Solution:** if your code reads `phone` from the metadata, or treats the session ID as a phone
number, handle both kinds of sender. To keep one history per person, link the two IDs in your
application.

### A WhatsApp message gets no reply

**Log:** `Ignoring a WhatsApp message without a sender phone number or user ID`

**Cause:** the message has no `from` and no valid `from_user_id`, so there is nobody to answer. No
turn runs and the webhook answers HTTP 200.

**Solution:** check the payload that reaches your webhook, and anything between Meta and your server
that rewrites it.

### A recorded WhatsApp message never gets a reply after a restart

**Cause:** admission is at-most-once when a `Runner` is attached. The channel calls `record_processed_message(wamid)` before the background turn and then returns HTTP 200. If the process stops after that record and before the turn finishes, the id stays stored. A later delivery of the same `wamid` is skipped, and the turn is not run again. This is not exactly-once delivery.

**Fix:** treat the missing reply as a lost turn. Do not expect Meta's retry of that `wamid` to run it. Provider failures during the background turn are a different case: the HTTP response was already 200, and the user receives `fallback_message`. HTTP 500 from a store that does not implement deduplication, or from a SQLite lock that outlasts `busy_timeout`, means the id was not stored, so the retry is not skipped. See [Scope and limits](ARCHITECTURE.md#scope-and-limits).

---

## Timeouts

### WhatsApp messages answered with `fallback_message`

Each WhatsApp message has two separate limits, and each logs a distinct error:

| Log (beginning) | Limit | Meaning |
|---|---|---|
| `Session busy: wamid=... waited ...s (queue_timeout_seconds) behind earlier turns of the same session; its turn was not run.` | `queue_timeout_seconds` (default 120) | The message waited too long behind earlier turns of the same user. Its turn never ran and nothing was added to the history. |
| `Turn timed out after ...s (llm_timeout_seconds) ...; the turn was rolled back.` | `llm_timeout_seconds` (default 120) | The turn itself (model calls, tools, handoffs) took too long. It was cancelled and its changes to the session were rolled back. |
| `Dispatch backstop expired after ...s ...` | `queue_timeout_seconds + llm_timeout_seconds` plus a grace period | `dispatch_async()` did not finish in time; usually an override that does not call `Runner.run_async()`. |

Waiting in the queue does not consume `llm_timeout_seconds`, so a message can take up to `queue_timeout_seconds + llm_timeout_seconds` before its reply. Raise the limit that matches the log. `llm_timeout_seconds=None` or `inf` sets no turn limit.

### `TimeoutError` from `Runner.run_async(..., turn_timeout=...)` or `Runner.run(..., *, turn_timeout=...)`

**Cause:** the turn exceeded `turn_timeout` seconds and raised `asyncio.TimeoutError` (the built-in `TimeoutError` on Python 3.11+). `Runner.run()` forwards the same keyword-only value and raises the same error. The limit starts once the turn holds its session, so waiting behind other turns of the same session does not count. The turn is cancelled and the session (history, active agent, metadata) is restored before the error is raised.

**Fix:** raise `turn_timeout`, or pass `None` (the default) for no limit. A synchronous (`def`) tool that was already running keeps running in its worker thread after the timeout (and in `Runner.run()`, closing the private event loop waits for that thread in the default executor before raising `TimeoutError`, for at most 300 seconds on Python 3.12+); see [Production Resilience & Concurrency](../README.md#production-resilience--concurrency) in the README.

### The next turn of the same session waits after a synchronous tool

**Cause:** a `def` tool that has already started runs on a worker thread. `turn_timeout`, WhatsApp `llm_timeout_seconds`, and cancellation do not stop it. `Runner` fences that session until the callable returns or raises. Other sessions are not fenced by that work. `TimeoutError` or `fallback_message` can be returned while the tool is still running.

**Fix:** put timeouts on the tool's own I/O, and make external side effects idempotent. The conversational rollback does not undo them. On `Runner.run()`, Python 3.12+ stops the executor wait after 300 seconds; the session stays fenced until the callable finishes. See [Scope and limits](ARCHITECTURE.md#scope-and-limits).

### An engine call takes longer than `timeout`

**Cause:** `GeminiEngine(timeout_seconds=...)` (default `30.0`) bounds each HTTP attempt in total with `asyncio.wait_for`. `OpenAIEngine(timeout=...)` and `AnthropicEngine(timeout=...)` (default `60.0`) pass that number to `httpx`, which applies it separately to connect, read, write, and pool. A provider that keeps sending the body a little at a time can stay inside every read window and finish after more wall-clock time than `timeout`. That failure is a `ProviderError` whose message includes the underlying type name (`ReadTimeout`, `WriteTimeout`, `PoolTimeout`, or `TimeoutError` for `GeminiEngine` or `attempt_timeout_seconds`). Read, write, pool, and `attempt_timeout_seconds` timeouts are not retried. `ConnectError` and `ConnectTimeout` are. With the default `max_retries` of 3, one shared counter allows at most 3 retries after the first attempt (4 attempts). `GeminiEngine`, `OpenAIEngine`, and `AnthropicEngine` raise `ConfigurationError` when `max_retries`, `base_delay`, or `max_delay` is a boolean, negative, or non-finite (`0` stays valid; `max_retries` must be an exact integer). `GeminiEngine` also raises `ConfigurationError` when `timeout_seconds` is a boolean, `0`, negative, `None`, or non-finite. `OpenAIEngine` and `AnthropicEngine` take the retry settings only as keywords (defaults 3, `1.0`, and `10.0`). The sleep between attempts is outside the engine timeout and never exceeds `max_delay`. Gemini retries a total-attempt timeout only when the trace shows the request had not started to be sent.

**Fix:** to bound each individual HTTP attempt of `OpenAIEngine` or `AnthropicEngine` in total (excluding retry backoff), pass keyword-only `attempt_timeout_seconds=...` (default `None`). To cancel the entire turn's async work (engine attempts, the backoff between them, async tools, and handoffs), pass `turn_timeout` to `Runner.run_async()` or `Runner.run(..., *, turn_timeout=...)`, or set `WhatsAppChannel(llm_timeout_seconds=...)` (`None` or `inf` sets no WhatsApp turn limit). Waiting for the session lock does not consume that limit. On expiry the session is restored and `TimeoutError` is raised. A synchronous (`def`) tool that has already started is not stopped; the session stays fenced until it returns. `CLIChannel(turn_timeout=None)` is unbounded by default; set keyword-only `turn_timeout` to forward a limit to `run()` for each turn. On expiry the CLI prints the timeout and reads the next line. `TelegramChannel(turn_timeout=None)` is also unbounded until you set a positive finite limit; on expiry the bot sends `fallback_message` and keeps polling. Set it in production when `concurrent_updates` is `False` or tools are synchronous. An `http_client` you pass in keeps the timeout configured on that client: OpenAI and Anthropic then ignore their `timeout` parameter for the request (while `attempt_timeout_seconds`, if set, still bounds each attempt), and Gemini still applies `timeout_seconds` as a total bound and can also be cut earlier by the client's own timeout.

---

## SQLite session stores

### `sqlite3.OperationalError: database is locked`

**Cause:** every SQLite connection waits up to 10 seconds (`busy_timeout`) for another writer, such as another process or an external tool holding a write transaction. After that, the operation fails.

- In a `Runner` turn, the error propagates from `run_async()`.
- Since `0.6.0` the error is a `SessionStorageError`, which is also a `sqlite3.OperationalError`: catch either one.
- In the WhatsApp webhook, the deduplication write fails and the request ends with HTTP 500 (`Message deduplication failed`). That message and the later ones of the delivery are not recorded; earlier messages of the same delivery still run, and Meta's retry processes only the missing ones.

**Fix:** avoid long write transactions from other tools on the same database file. `SQLiteSessionStore` serializes turns of a session within one store and event loop; it does not coordinate several processes. Multi-process or multi-node deployments need an external store provided by the application.

### Sessions disappear after a restart

**Cause:** `SQLiteSessionStore(":memory:")` keeps data in a shared-cache in-memory database. It does not use WAL, and its data is lost when the store is closed or the process exits.

**Fix:** use a file path, such as `SQLiteSessionStore("sessions.db")`, for persistence. File-backed stores use WAL.

### A crash during a turn left the previous conversation

**Cause:** a `Runner` turn on `SQLiteSessionStore` buffers history, the active agent, and metadata, and writes them once in `commit_turn()` when the turn is about to return. A crash before that commit leaves the previous committed turn. Writes made outside a turn still commit immediately. `:memory:` data is also lost when the process exits, including after a commit inside that process.

**Fix:** use a file path when the conversation must survive a restart. Do not expect several processes on one SQLite file to serialize sessions. `busy_timeout` waits 10 seconds for one operation and is not a distributed lock. See [Scope and limits](ARCHITECTURE.md#scope-and-limits).

### Worker threads or files stay open after shutdown

**Fix:** close stores deterministically with `with SQLiteSessionStore(...) as store:` or `store.close()`.

---

## Turn observability (`turn_id`)

### How to trace a single turn across logs

Every active turn executed by `Runner` is assigned a unique UUIDv4 `turn_id` on the `chatflow_agent.runner` logger. The ID is created once the session lock is held (after any queue wait), and `duration_ms` measures only active turn execution, not queue wait.

All turn-level log records include `[turn_id: <uuid>]` in the formatted message and structured attributes in `LogRecord` (`extra`):

- `event`: `turn.start` (`INFO`), `turn.handoff` (`INFO`, with `target_agent_name`), `turn.end` (`INFO` on `success`, `WARNING` on `timeout` / `cancelled`, `ERROR` on `error`, with `outcome` and `duration_ms`), `turn.llm_call` (`DEBUG`, including optional `TurnUsage` fields `input_tokens`, `output_tokens`, `total_tokens`, `reasoning_tokens` only when reported by the provider), `turn.tool_call` (`DEBUG`, with `tool_name`), `turn.tool_validation_error` (`WARNING`), `turn.tool_error` (`ERROR`), and `turn.rollback_error` (`ERROR`).
- `turn_id`, `session_id`, and `agent_name` on every event.
- `error_type` (the exception class name) on failure, timeout, cancellation, and rollback-error records.

To reconstruct a turn in your logs, enable `INFO` (or `DEBUG` for per-LLM-call token usage and tool execution events) on `chatflow_agent.runner` and filter by `turn_id`:

```python
import logging

logging.getLogger("chatflow_agent.runner").setLevel(logging.INFO)
```

When a tool fails with an unhandled exception, the `[trace_id: <uuid>]` returned to the model in the tool error message reuses the exact same UUID as the turn's `turn_id`, so you can search logs for either `turn_id` or `trace_id`.

> [!NOTE]
> `turn_id` is not added to `AgentResponse` or persisted in session history. New turn-level logs never emit user messages, model replies, tool arguments, API keys, raw exception messages, or tracebacks. Automatic masking applies only to numeric phone-number-like `session_id` values (7–15 digits, with an optional leading `+`, such as WhatsApp sender IDs; for example `5491***432`). Other formats — such as formatted or prefixed phone numbers, email addresses, or arbitrary tokens — are not masked automatically.

---

## HTTP dependency logs (`httpx` and `httpcore`)

### Bot tokens or API keys appear in `INFO` or `DEBUG` logs

**Cause:** `chatflow-agent` does not alter global logging levels for third-party libraries. When an application configures root logging at `INFO` (e.g. `logging.basicConfig(level=logging.INFO)`), `httpx` logs every request URL, which exposes credentials placed in URLs — notably Telegram Bot API URLs in `TelegramChannel` (`/bot<TOKEN>/...`), `GeminiEngine(..., api_key_in_query=True)` (`?key=...`), or custom `base_url` values with embedded credentials. Enabling `DEBUG` on `httpcore` emits low-level connection and transport lifecycle events and may include response headers or metadata that can be sensitive depending on the upstream service and dependency version.

**Fix:** raise the `httpx` and `httpcore` logger levels in your application's startup code:

```python
import logging

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
```

For `GeminiEngine`, keep `api_key_in_query=False` (the default) whenever your provider or proxy supports the `x-goog-api-key` header.

**Limitations:** this setting suppresses `httpx`/`httpcore` request logs in your Python process, but does not redact secrets from reverse-proxy access logs, custom `httpx` event hooks, APM stack-frame variable capture (`locals()`), or other third-party loggers.
