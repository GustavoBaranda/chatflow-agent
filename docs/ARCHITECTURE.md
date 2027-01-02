🌐 Language: **English** | [Español](es/ARCHITECTURE.md)

# Architecture Overview — `chatflow-agent`

`chatflow-agent` is an async-first, multi-provider Python framework for building conversational AI systems with multi-agent handoffs, tool schema generation and wrapped tool execution, transactional session persistence, and messaging channels with built-in safeguards.

This document describes the internal architecture, runtime invariants, concurrency model, and subsystem boundaries implemented in `src/chatflow_agent/`.

---

## Scope and limits

`chatflow-agent` 0.5.3 guarantees one complete turn inside one process. The items below are limits of this implementation. They are not a list of work committed for a later version. The README states the same contract in [Scope and limits](../README.md#scope-and-limits). Later sections describe the mechanisms; this section is the boundary.

### Complete turns

`Runner.run_async()` runs the turn until it can return `AgentResponse`, or it restores the checkpoint and raises. The only provider method is [`BaseEngine.generate_turn_async()`](../src/chatflow_agent/core/engines/base.py). It returns one [`EngineTurnResult`](../src/chatflow_agent/core/engines/base.py) with `text`, `tool_calls`, `raw_response`, and optional `usage` ([`TurnUsage`](../src/chatflow_agent/core/engines/base.py) or `None`) after the HTTP response is complete. Engines do not take a streaming flag, do not yield tokens, and do not expose a partial-result callback. The sequence is in [section 3](#3-turn-lifecycle--execution-flow).

### Concurrency

A session lock covers one store instance and one running event loop. Turns of other sessions are not held by that lock. `SessionStore` raises [`CrossLoopTurnError`](../src/chatflow_agent/exceptions.py) when the same session is already in use on another loop, and it drops the idle lock when the last turn on that loop finishes. `SQLiteSessionStore` keeps one lock per `(event loop, session_id)` and does not raise `CrossLoopTurnError`; turns from different loops can interleave. Neither store serializes separate processes or separate store instances. SQLite's `busy_timeout` of 10 seconds waits for one database operation. It is not a distributed lock. A tool, or a task or thread that tool starts, cannot start another turn of the same session: `run_async()` and `run()` raise `ReentrantTurnError`. `spawn_turn()` queues a follow-up after the current turn. Detail is in [section 4.2](#42-orchestration-concurrency--turn-lifecycle-corerunnerpy) and [Lock Scope](#46-session-stores-sqlite-concurrency--worker-offloading-corememorypy).

### SQLite

During a `Runner` turn, `SQLiteSessionContext` changes memory only. `commit_turn()` writes history, the active agent, and metadata once, in one `BEGIN IMMEDIATE` transaction, when the turn is about to return. A crash before that commit leaves the previous committed turn. `add_message()`, `update_metadata()`, and `set_active_agent()` outside a turn still commit immediately. A file-backed store uses WAL and `synchronous=NORMAL` and keeps that file across process restarts. `SQLiteSessionStore(":memory:")` uses a shared cache, does not enable WAL, and loses its data when the store is closed or the process exits. Only an exact file-backed `SQLiteSessionStore` (`type(store) is SQLiteSessionStore`) offloads those calls to its four worker threads. Subclasses, custom stores, and `:memory:` stores are not offloaded. The journal is in [section 4.3](#43-checkpoints-failure-atomicity--rollback-corerunnerpy-corememorypy).

Agent names stored in SQLite are resolved per load, not through a single store-wide callback. `Runner` passes its own agent graph to `SQLiteSessionStore.get()` and `get_or_create()` (keyword-only `agent_resolver`), and the context keeps that resolver for later `refresh()` calls. So several runners with different graphs can share one store without changing each other's active agents. A stored name that the calling runner cannot resolve is logged as a warning with a masked session ID. `get_or_create()` and `refresh()` then use the default agent; `get()` returns a placeholder agent with the stored name and no instructions. `set_agent_resolver()` remains as a store-level fallback for direct store calls that pass no resolver.

### Synchronous tools

A `def` tool runs on a worker thread. Cancelling the awaiting task, `turn_timeout`, or WhatsApp `llm_timeout_seconds` does not stop that callable after it has started. `Runner` fences the same `(store, session_id)` until the callable returns or raises, including after the timeout has already been reported. Other sessions are not fenced by that work. `Runner.run()` then waits for its private loop's default executor before raising `TimeoutError`; on Python 3.12+ that wait stops after 300 seconds and can raise while the callable is still running. The session stays fenced until the callable finishes. See [Synchronous Tool Cancellation Barrier](#42-orchestration-concurrency--turn-lifecycle-corerunnerpy).

### WhatsApp admission

With an attached `Runner`, `WhatsAppChannel` calls `store.record_processed_message(wamid)` before it enqueues the background turn, then returns HTTP 200. `Runner` always has a session store. If the process stops after that record and before the background turn finishes, the id remains stored. A later delivery of the same `wamid` is skipped and the turn is not run again. That is at-most-once admission, not exactly-once delivery. Provider failures inside the background turn are caught, answered to the user with `fallback_message`, and do not change the HTTP 200 already returned. Admission failures are different: `MessageDedupNotSupportedError` returns HTTP 500 with `detail` `Message deduplication is not available`, and any other exception from the deduplication write, such as a write that stays locked past `busy_timeout`, returns HTTP 500 with `detail` `Message deduplication failed`. In both cases the failing id and the later ones of the same delivery are not recorded, so a later retry is not skipped as a duplicate for them. Messages of that delivery recorded before the failure stay queued and run once; the retry skips them as duplicates. The response body also carries `messages_queued`. See [section 4.7](#47-channels--webhook-security-channels). The channel logs only the first 12 hexadecimal characters of the SHA-256 digest of each `wamid`. Deduplication and message metadata still use the original ID.

### Custom session stores

`BaseSessionStore.supports_message_dedup` is `False`. The inherited `is_message_processed()` and `record_processed_message()` raise [`MessageDedupNotSupportedError`](../src/chatflow_agent/exceptions.py) and do not accept the id. A custom store that records ids overrides both methods and sets `supports_message_dedup = True`. Setting the flag without overriding the methods still raises. Overriding only one method leaves the other one raising. A store that never calls the methods can leave the flag `False`; constructing it does not require a dedup implementation. `SessionStore`, `SQLiteSessionStore`, and subclasses that inherit those methods already set the flag and keep their current TTL and SQL. The dedup paragraph in [section 4.6](#46-session-stores-sqlite-concurrency--worker-offloading-corememorypy) is the same contract.

### Speech and audio

The package has no speech-to-text, text-to-speech, or audio API. Channels do not transcribe audio. A WhatsApp `messages` item whose `type` is not `text` is not sent to the engine. When `access_token` and `phone_number_id` are set, the background task sends `unsupported_media_message`. `reaction` and `system` events are acknowledged and ignored.

---

## 1. Architectural Principles

1. **Async-First Execution with Event-Loop Protection:** Core evaluation (`Runner.run_async`, engines, tools, and channels) runs natively on `asyncio`. Blocking disk I/O is offloaded to a dedicated worker thread pool only for an exact, file-backed `SQLiteSessionStore` instance (`type(store) is SQLiteSessionStore`); subclasses and custom stores are not automatically offloaded.
2. **Multi-Engine Agnosticism (Zero Lock-In):** Each `Agent` resolves its LLM engine independently. A triage agent running on Gemini REST can hand off mid-conversation to a specialist running on Claude (Anthropic REST), GPT/o-series (OpenAI), Grok (xAI), DeepSeek, Groq, or a local model via Ollama/vLLM.
3. **JSON-serializable tool results and metadata:** Tool return values and session metadata must be JSON-friendly. `datetime`/`date`/`time` become ISO-8601 strings and Pydantic models use `model_dump(mode="json")`. Session metadata persistence is strict: unsupported objects raise `JsonCodecError` (a `ChatFlowError`) instead of being stored as strings, and `SQLiteSessionStore` rejects `NaN`, `Infinity`, and `-Infinity` in the metadata it writes (rows stored by earlier releases still load). Tool wire encoding may still coerce remaining leaf values with `str(...)` so providers receive JSON. A tool result that still cannot be encoded, such as one with a circular reference or a non-string dict key, becomes an error `ToolResult` with the turn's `trace_id`, like other tool failures, and the turn continues; the raw value is neither logged nor sent to the model. Engines share this codec so OpenAI-compatible, Anthropic, and Gemini encode the same payload the same way.
4. **Turn Checkpoints and Conflict-Aware Rollback:** Before evaluating a turn, `Runner` snapshots the session's message history, active agent, and metadata. If an unhandled exception or `asyncio.CancelledError` occurs mid-turn, `Runner` requests rollback through `session.restore_history(...)`. In SQLite, restoration is complete when no concurrent external writer changed the session; otherwise the conflict-aware rules in section 4.3 preserve external changes and may produce a partial restoration.
5. **Per-Session Serialization & Deadlock Prevention:** Concurrent messages for the same `session_id` serialize in arrival order through a per-session `asyncio.Lock` within one store instance and running event loop. This is not a cross-process or cross-event-loop lock. On `SessionStore`, `Runner.run_async()` and `Runner.reset_session_async()` raise [`CrossLoopTurnError`](../src/chatflow_agent/exceptions.py) when that session is already in use on another event loop, instead of waiting on the shared lock (a wait that can hang on Python 3.13). When the last turn on that loop finishes, the store drops the idle lock so a later loop creates a new one. `SQLiteSessionStore` keeps one lock per `(event loop, session_id)` and still does not serialize turns across loops. Inline re-entry into the same session from inside a tool is detected immediately via `ContextVar` lineage tracking and rejected with `ReentrantTurnError`.
6. **Secure Boundaries Where They Apply:** `WhatsAppChannel` enforces fail-closed signature validation by default, constant-time token comparisons, payload size limits, atomic message deduplication, and privacy-preserving phone masking. Provider engines separately enforce credential isolation; these WhatsApp-specific guarantees do not apply automatically to every channel.

---

## 2. System Component Diagram

```mermaid
flowchart TD
    subgraph Channels["Communication Channels (channels/)"]
        CLI["CLIChannel<br/>Interactive Terminal"]
        WA["WhatsAppChannel<br/>FastAPI Webhook + HMAC-SHA256"]
        TG["TelegramChannel<br/>Async Polling & Group Admin Guards"]
    end

    subgraph Orchestration["Core Orchestration (core/runner.py)"]
        Runner["Runner<br/>Turn Loop, Timeouts & Rollback"]
        Pool["_ClientPool<br/>Per-Loop HTTP Pool (async with runner)"]
        Registry["Agent Registry<br/>Tree Discovery & Handoff Auth"]
    end

    subgraph Memory["Session Persistence (core/memory.py)"]
        MemStore["SessionStore / SessionContext<br/>In-Memory RAM + asyncio.Lock"]
        SQLStore["SQLiteSessionStore / SQLiteSessionContext<br/>File WAL / Shared-Cache Memory + Turn Journaling"]
    end

    subgraph Agents["Agents & Tools (core/agent.py, core/tools.py)"]
        Agent["Agent<br/>Instructions, Model & Config"]
        Tool["Tool / @agent.tool<br/>Schema Generation & Wrapped Execution"]
        Handoff["Synthetic Handoff Tool<br/>transfer_to_&lt;agent_name&gt;"]
    end

    subgraph Engines["LLM Engine Layer (core/engines/)"]
        Factory["resolve_engine()<br/>7-Step Precedence Resolver"]
        Gemini["GeminiEngine<br/>Gemini REST API (httpx)"]
        OpenAI["OpenAIEngine<br/>OpenAI-Compatible REST API (httpx)"]
        Anthropic["AnthropicEngine<br/>Anthropic Messages REST API (httpx)"]
    end

    CLI --> Runner
    WA --> Runner
    TG --> Runner

    Runner --> Pool
    Runner --> Registry
    Runner --> MemStore
    Runner --> SQLStore
    Runner --> Agent

    Agent --> Tool
    Agent --> Handoff
    Runner --> Factory

    Factory --> Gemini
    Factory --> OpenAI
    Factory --> Anthropic
    Pool -.->|"Lends shared httpx.AsyncClient"| Gemini
```

---

## 3. Turn Lifecycle & Execution Flow

The following sequence diagram illustrates the exact execution path of `Runner.run_async(session_id, user_message)` from entry to completion or rollback:

```mermaid
sequenceDiagram
    autonumber
    participant Caller as Channel / Caller
    participant Runner as Runner
    participant Store as SessionStore / SQLiteSessionStore
    participant Session as SessionContext / SQLiteSessionContext
    participant Engine as BaseEngine (Gemini / OpenAI / Anthropic)
    participant Tool as Tool / Handoff

    Caller->>Runner: await run_async(session_id, user_message, metadata, turn_timeout)
    Runner->>Runner: Check _turn_lineage ContextVar (raise ReentrantTurnError if active)

    alt type(store) is SQLiteSessionStore and store is file-backed
        Runner->>Store: Acquire shared loop lock via _session_lock(session_id) (with optional queue_timeout)
        Runner->>Store: get_or_create(session_id, starting_agent, metadata) via _run_blocking
        Store-->>Runner: session
    else in-memory or custom store
        Runner->>Store: get_or_create(session_id, starting_agent, metadata)
        Store-->>Runner: session
        Runner->>Session: Acquire session.lock (with optional queue_timeout)
    end

    Runner->>Runner: Wait for residual synchronous tool work for this session (within queue deadline)

    opt session supports refresh() (SQLiteSessionContext)
        Runner->>Session: session.refresh() (via _run_blocking)
    end

    Runner->>Runner: Capture checkpoint (history, active_agent, metadata)
    Note over Session: SQLiteSessionContext keeps turn writes in memory until commit_turn()
    Runner->>Session: add_message(Message(role=USER, content=user_message))

    loop Up to max_tool_iterations (default 10)
        Runner->>Engine: resolve_engine(current_agent) & await generate_turn_async(current_agent, session.history)
        Engine-->>Runner: EngineTurnResult(text, tool_calls)

        alt No tool_calls returned
            Runner->>Session: add_message(Message(role=MODEL, content=text))
            Runner-->>Caller: Return AgentResponse
        else Has tool_calls
            Runner->>Session: add_message(Message(role=MODEL, content=text, tool_calls=tool_calls))
            loop For each tool_call in batch
                Runner->>Tool: await tool.execute_async(**args)
                alt Result is Handoff(target_agent_name)
                    Runner->>Runner: _resolve_handoff_target(current_agent, target_agent_name)
                    alt Target not declared in current_agent.handoffs
                        Runner-->>Runner: Raise AgentHandoffError (triggers rollback, before the limit check)
                    else Target authorized
                        Runner->>Runner: handoff_counter += 1
                        alt handoff_counter > max_handoffs_per_turn
                            Runner-->>Runner: tool_results.append(ToolResult(is_error=True,<br/>content="Maximum agent transfers exceeded..."))
                            Note over Runner: Remaining tool_calls in the batch get skipped error ToolResults (loop exits)
                        else Within the handoff limit
                            Runner->>Session: set_active_agent(target_agent, raw_output.context_updates)
                            Runner-->>Runner: tool_results.append(ToolResult({status: HANDOFF_SUCCESS,<br/>transferred_to: target_agent.name,<br/>reason: raw_output.reason or "Specialist routing"}))
                            Note over Runner: Remaining tool_calls in the response get skipped error ToolResults (loop exits); the new agent answers on the next iteration
                        end
                    end
                else Standard tool result
                    Runner-->>Runner: content = to_jsonable(raw_output, max_bytes=max_tool_output_bytes)
                    Runner-->>Runner: tool_results.append(ToolResult(content=content))
                end
            end
            Runner->>Session: add_message(Message(role=TOOL, tool_results=tool_results))
        end
    end

    opt Unhandled Exception or asyncio.CancelledError at any step after checkpoint
        Runner->>Session: restore_history(checkpoint_history, active_agent=checkpoint_agent, metadata=checkpoint_metadata)
        Runner-->>Caller: Re-raise Exception / CancelledError / TimeoutError
    end
```

---

## 4. Core Subsystems Deep Dive

### 4.1. Agents & Capability Registration (`core/agent.py`)

[`Agent`](../src/chatflow_agent/core/agent.py) is a lightweight, composable entity representing a persona or specialist skill:

- **Configuration Parameters:** `name` (required and validated as non-empty), `instructions` (a string or zero-argument callable), `model` (optional only for Gemini: without `provider` and `base_url`, or with `provider="gemini"`/`"google"`, it defaults to the internal `DEFAULT_GEMINI_MODEL`, `"gemini-3.5-flash-lite"`; with any other `provider` or with a `base_url`, omitting it raises `ConfigurationError` when the agent is created, [#296](https://github.com/GustavoBaranda/chatflow-agent/issues/296)), `tools`, `handoffs`, `provider`, `base_url`, `api_key`, `engine`, and keyword-only `handoff_description` (optional non-empty, non-whitespace string or `None`; invalid values raise `ConfigurationError`). The constructor does not expose `temperature` or `timeout` parameters and does not validate `model` as non-empty.
- **Tool Registration:** Tools can be passed to `Agent(tools=[...])` as [`Tool`](../src/chatflow_agent/core/tools.py) instances or plain Python functions (automatically wrapped in `Tool(fn)`), or registered declaratively via the `@agent.tool` decorator (`@agent.tool` or `@agent.tool(name="...", description="...")`).
- **Synthetic Handoff Tools (`get_all_tools`, `_create_handoff_tool`):** For every target [`Agent`](../src/chatflow_agent/core/agent.py) listed in `agent.handoffs`, the agent synthesizes a dedicated [`Tool`](../src/chatflow_agent/core/tools.py) named `transfer_to_<sanitized_target_name>` (with deterministic disambiguation on collisions). When `target_agent.handoff_description` is set, it is used verbatim as the tool description; when it is `None`, the tool description uses only the target agent's name (`Hand off the dialogue to '<target_agent.name>'.`) without reading `target_agent.instructions` or evaluating callable instructions. Invoking it returns a [`Handoff`](../src/chatflow_agent/types.py) value without mutating shared state.

### 4.2. Orchestration, Concurrency & Turn Lifecycle (`core/runner.py`)

[`Runner`](../src/chatflow_agent/core/runner.py) coordinates sessions, engines, tool execution, and multi-agent transitions:

- **Agent Graph Registration & Integrity (`_register_agent_tree`, `_resolve_handoff_target`):**
  - At initialization, `Runner` traverses and registers the graph reachable from `starting_agent`. A handoff target added later is authorized only when it is declared on the current agent; its graph is validated and registered when that handoff is resolved.
  - **Duplicate Name Rejection:** If two distinct reachable `Agent` instances share a `name`, registration or late handoff resolution raises `ValueError` without partially updating the registry.
  - **Manual Registry Protection:** Names registered through `runner.register_agent(agent)` are tracked in `_manual_agent_names` and cannot be silently replaced by a late handoff mutation.
- **Reentrancy Detection (`_turn_lineage`) & Deferred Turns (`spawn_turn`):**
  - `Runner` tracks active `(session_store, session_id)` pairs in the `_turn_lineage` `ContextVar`.
  - If a tool or callback invokes `await runner.run_async(session_id, ...)` for a session that is already executing in the current call chain, `Runner` raises [`ReentrantTurnError`](../src/chatflow_agent/exceptions.py) immediately rather than deadlocking on `session.lock`. On `SessionStore`, a call that comes from another event loop while the session is in use raises [`CrossLoopTurnError`](../src/chatflow_agent/exceptions.py) instead; `turn_timeout` does not apply to that rejection, and the same loop still queues on `session.lock` under `queue_timeout`.
  - Tools that need to schedule a follow-up turn for the same session can call `runner.spawn_turn(session_id, user_message, metadata=...)`. `spawn_turn` resets `_turn_lineage` and `_dispatch_limits` in a copied context and schedules an independent `asyncio.Task` (tracked in `runner._spawned_turns`) that waits for the current turn to release `session.lock`.
  - `Runner.run()` owns its event loop, so it waits for every turn queued on that loop with `spawn_turn()`, including those queued by another follow-up, before it closes the loop. It returns the response of the first turn. `turn_timeout`, when set, also bounds that wait as a whole. `run()` stops waiting when that time expires, when the first turn fails (it was rolled back, and its error should reach the caller without delay), or when it is interrupted: it cancels and rolls back the follow-ups still unfinished, and counts them by reason in a `WARNING` without session IDs. Without `turn_timeout`, follow-ups that never stop queueing others keep `run()` waiting indefinitely. Other background tasks are still cancelled when the turns end, and `run()` waits for their cleanup. In a normal close, a turn queued by such a cleanup completes only if it ends during that wait, for example because the cleanup awaits it; otherwise it is cancelled and counted in the same `WARNING`. After an interrupt, it can be cancelled before it starts. `CLIChannel` dispatches through `run()`, so the same applies. `run_async()` does not wait for follow-ups.
- **Queue Timeout vs. Turn Execution Timeout:**
  - `Runner` distinguishes between waiting for a busy session and executing the turn itself:
    - **Queue Timeout (`_SessionWaitTimeout`):** Caps how long a caller waits to acquire the session lock and, after acquiring it, for residual synchronous tool work from a prior cancelled/timed-out turn (configured via channel `_dispatch_limits`).
    - **Turn Timeout (`_TurnTimeout`):** Caps the execution of `_execute_turn()` once `session.lock` is held (configured via `run_async(..., turn_timeout=...)`, `TelegramChannel(turn_timeout=...)`, or WhatsApp `llm_timeout_seconds`). Both raise `TimeoutError` on expiration.
- **Synchronous Tool Cancellation Barrier:** Synchronous tools run in worker threads and cannot be forcibly stopped by cancelling their awaiting task. `Runner` tracks their real lifetime per `(session_store, session_id)` and prevents the next turn for that session from starting until residual synchronous work finishes. This barrier is independent of the session's `asyncio.Lock` and does not serialize different sessions.
- **Tool output size.** `Runner(agent, max_tool_output_bytes=4096)` measures each return value during JSON conversion, including the quotes, spaces and non-ASCII escapes produced by `json.dumps`. If it exceeds the limit, only `{"truncated": true}` enters history and reaches the model. The tool has already succeeded. The 19-byte minimum fits this marker. Invalid settings raise `ConfigurationError`. Handoffs, framework errors and existing history are unaffected.
- **Handoff Verification & Loop Guards (`_resolve_handoff_target`):**
  - When a tool returns a [`Handoff`](../src/chatflow_agent/types.py), `Runner` verifies that its target is currently declared in `current_agent.handoffs` and matches the authorized instance. Unauthorized or unknown targets raise [`AgentHandoffError`](../src/chatflow_agent/exceptions.py).
  - If a turn exceeds `max_handoffs_per_turn` (default `5`), `Runner` records an error [`ToolResult`](../src/chatflow_agent/types.py), **skips any remaining tool calls in that batch** while preserving call/result parity, and lets the current agent produce a final response.
  - After a successful handoff, the remaining tool calls of the same model response are not run, neither with the previous agent nor with the new one. Each gets an error `ToolResult` saying it was skipped because of the transfer, preserving call/result parity, and the new agent decides on its next iteration. With two handoffs in one response, only the first applies.
  - If `max_tool_iterations` (default `10`) is exhausted before a final text response, `Runner` raises `MaxIterationsError` and restores the pre-turn session state. The error exposes the active agent, limit, and executed tool names. Tool side effects persist.
- **Turn Observability (`turn_id`):** Once the session lock is held, `run_async()` creates a UUIDv4 `turn_id` and logs `turn.start`; `turn.end` follows with `outcome` (`success`, `timeout`, `cancelled`, or `error`) and `duration_ms`, measured with `time.monotonic()` around the turn only, so queue wait is excluded. Inside `_execute_turn()`, `turn.llm_call` (`DEBUG`) follows each engine call with the provider's [`TurnUsage`](../src/chatflow_agent/core/engines/base.py) counts that are not `None`; `turn.tool_call`, `turn.tool_validation_error`, `turn.tool_error`, and `turn.handoff` follow tool execution; `turn.rollback_error` reports a failed restoration. Every event goes to the `chatflow_agent.runner` logger through `_log_turn_event()`, which adds `event`, `turn_id`, `session_id`, and `agent_name` as `LogRecord` attributes, masks phone-number-like session IDs, and swallows logging failures so logging cannot break a turn. Events carry exception class names, never exception messages, tracebacks, message contents, or tool arguments. A tool error's `[trace_id: ...]` is the same UUID as the `turn_id`. `turn_id` is not part of `AgentResponse` or the stored history. The event table is in the README ([Turn Logging & Token Usage](../README.md#turn-logging--token-usage)) and in [Troubleshooting](TROUBLESHOOTING.md#turn-observability-turn_id).

### 4.3. Checkpoints, Failure Atomicity & Rollback (`core/runner.py`, `core/memory.py`)

`Runner` checkpoints every turn and attempts rollback on failure as follows:

1. **Pre-Turn Refresh & Checkpoint:** After acquiring `session.lock` (and calling `session.refresh()` on `SQLiteSessionContext`), `Runner._execute_turn()` captures:
   - `checkpoint_history = list(session.history)`
   - `checkpoint_agent = session.active_agent`
   - `checkpoint_metadata = copy.deepcopy(session.metadata)`
2. **Automatic Rollback via `session.restore_history(...)`:**
   - If an unhandled `Exception` (such as [`ProviderError`](../src/chatflow_agent/exceptions.py), [`AgentHandoffError`](../src/chatflow_agent/exceptions.py), or [`SessionDeletedError`](../src/chatflow_agent/exceptions.py)), `asyncio.CancelledError`, or another `BaseException` such as `SystemExit` or `KeyboardInterrupt` raised by a tool leaves the turn body, `_execute_turn()` catches it, calls `Runner._roll_back()`, and then re-raises it. When the configured turn timeout expires, `_within()` cancels `_execute_turn()`; that internal `CancelledError` path performs the rollback before `_within()` raises `TimeoutError` to the caller. `GeneratorExit` is the only exception re-raised without a rollback, because a coroutine being closed cannot await the restore.
     ```python
     session.restore_history(
         checkpoint_history,
         active_agent=checkpoint_agent,
         metadata=checkpoint_metadata,
     )
     ```
   - Rollback executes with `must_run=True` inside `_run_blocking()`, shielding the restoration until completion even if the awaiting task is cancelled mid-rollback. If `restore_history` itself fails, its exception is logged and raised so a turn is never reported as rolled back when its stored state remains dirty.
   - Tool-call failures are normally caught inside the turn, logged with a trace ID, and returned to the model as error `ToolResult` values. Rollback restores framework-managed session state, but it cannot undo external side effects already performed by a tool.
   - *(Note: `SessionContext.rollback_to(checkpoint_len)` and `SQLiteSessionContext.rollback_to(checkpoint_len)` also exist on the session classes to truncate message history by length, but `Runner._roll_back()` calls `session.restore_history(...)` to request restoration of messages pruned by `max_turns`, `active_agent`, and `metadata` together. `SessionContext` replaces the snapshot; SQLite follows the complete or conflict-aware paths below.)*
3. **Turn Journaling in `SQLiteSessionContext`:**
   - During a `Runner` turn, `add_message()`, `update_metadata()`, `set_active_agent()`, and `clear_history()` change memory only. `max_turns` pruning, which keeps every `Role.SYSTEM` message, also stays in memory. The file is not updated, and no write transaction is held across the provider call or the tools. `get()` and a new `get_or_create()` during the turn load the previous commit, not this buffer. In-memory `SessionStore` is unchanged: it has no file to tear.
   - When the turn returns a final text response, `commit_turn()` writes that memory in one `BEGIN IMMEDIATE` transaction. It updates `chatflow_sessions` first and raises `SessionDeletedError` if that row is gone, before changing any `chatflow_messages` row. If the turn did not call `clear_history()`, it inserts only the messages added during the turn and applies the same `max_turns` prune as `add_message()` (every `Role.SYSTEM` row stays), so earlier rows keep their `id` and `created_at`. If the turn did call `clear_history()`, it deletes the previous messages and inserts the history written after that clear. A crash before this commit leaves the previous committed turn: history, active agent, and metadata. Direct calls outside a turn still commit immediately.
   - If `commit_turn()` raises (`SessionDeletedError`, `OperationalError`, `CancelledError`, or anything else), that transaction rolls back, `restore_history()` returns memory to the checkpoint, and a `finally` block leaves the journal inactive.
   - `restore_history()` still checks for another writer inside `BEGIN IMMEDIATE`. A turn that has not committed does not rewrite a checkpoint that still matches, so row ids and `created_at` stay put. If another writer changed the session, only this turn's own on-disk changes are reverted (there are none until `commit_turn()`), the same warning is logged, and a deleted session is not recreated.
   - Rows this turn would have pruned are still on disk until `commit_turn()`. A failed turn therefore does not have to put them back. The conflict path below still applies when a turn did write rows:
     - **No concurrent external writes:** Replaces the session's rows with `checkpoint_history` and restores `active_agent` and `metadata`.
     - **Concurrent external writes detected:** Deletes the turn's `_turn_inserted_ids` that are still present. It re-inserts `_turn_pruned_rows` with their original row IDs (their `created_at` is regenerated by `DEFAULT CURRENT_TIMESTAMP`, not restored) only when `removed_by_others` is empty; if another writer removed checkpoint rows, it leaves those pruned rows unrestored. It restores the active agent or metadata only when the current stored value still equals this turn's last written value, and it does not recreate a session deleted by another writer. This conflict-aware path prioritizes preserving external changes rather than guaranteeing a complete checkpoint restoration.

**The first turn's metadata is stored before that checkpoint.** `Runner.run_async()` passes `metadata` to `get_or_create()` before `_execute_turn()` takes the snapshot above. When the session does not exist yet, that call stores the supplied metadata and the starting agent, and the checkpoint copies both. Those values therefore remain if that first turn fails, is cancelled, or exceeds `turn_timeout`: the session stays, with that initial metadata, the starting agent, and an empty history. `run_async()` merges the same metadata again inside the turn; that second merge adds nothing beyond the checkpoint. Keys that appear only after the checkpoint — handoff `context_updates`, or metadata passed to a later `run_async()` — are removed when that turn rolls back. A later turn that fails, is cancelled, or times out restores the metadata, history, and active agent captured at its own checkpoint.

`WhatsAppChannel` and `TelegramChannel` send channel metadata on every dispatch (`channel`, `phone`, and `wamid`; `channel`, `chat_id`, and `username`). A new correspondent whose first turn does not finish keeps those values. On a file-backed `SQLiteSessionStore` they remain in `chatflow_sessions` after the store is closed and reopened, with no rows in `chatflow_messages`. An application that must not keep that session calls `store.delete(session_id)`.

### 4.4. Multi-Provider Engine Resolution & Execution (`core/engines/`)

All LLM integrations implement [`BaseEngine`](../src/chatflow_agent/core/engines/base.py) (`async def generate_turn_async(agent, history) -> EngineTurnResult`).

> [!NOTE]
> `Agent(engine=...)` and `Runner(engine=...)` are annotated as `BaseEngine | None`. At runtime they check `isinstance(engine, BaseEngine)`, so an engine registered virtually with `BaseEngine.register()` is accepted. Static type checkers such as Mypy do not recognize virtual subclasses and report an `arg-type` error for it. Inherit explicitly from `BaseEngine` (recommended), or pass `cast(BaseEngine, engine)`.

#### 7-Step Engine Resolution Precedence (`resolve_engine`)

When `Runner` evaluates a turn for `current_agent`, [`resolve_engine()`](../src/chatflow_agent/core/engines/factory.py) selects the engine using the following strict order, validated early at `Agent` and `Runner` initialization:

1. **Explicit Agent Engine (`agent.engine`):** Uses the `BaseEngine` instance attached directly to the agent (must be an instance of `BaseEngine`, otherwise raises [`ConfigurationError`](../src/chatflow_agent/exceptions.py)).
2. **Explicit Provider Name (`agent.provider`):** Validated strictly against supported providers (`gemini`, `google`, `openai`, `grok`, `xai`, `deepseek`, `groq`, `ollama`, `gemma`, `anthropic`, `claude`). Unsupported providers raise [`ConfigurationError`](../src/chatflow_agent/exceptions.py) immediately and never fall through to model-prefix heuristics.
   - `"gemini"`, `"google"` → [`GeminiEngine`](../src/chatflow_agent/core/engines/gemini.py). Combining with a custom `base_url` raises `ConfigurationError` (use `GOOGLE_GEMINI_BASE_URL` instead).
   - `"openai"`, `"grok"`, `"xai"`, `"deepseek"`, `"groq"`, `"ollama"`, `"gemma"` → [`OpenAIEngine`](../src/chatflow_agent/core/engines/openai_compatible.py)
   - `"anthropic"`, `"claude"` → [`AnthropicEngine`](../src/chatflow_agent/core/engines/anthropic.py)
3. **Custom Base URL (`agent.base_url`):** When `provider` is omitted but `base_url` is set, routes to [`OpenAIEngine`](../src/chatflow_agent/core/engines/openai_compatible.py). Non-local custom endpoints require an explicit `api_key` and raise `ConfigurationError` fast during Runner initialization if omitted.
4. **Explicit Runner Default Engine (`Runner(engine=...)` with `prefer_default_engine=True`):** Overrides model-prefix heuristics when the agent did not specify an explicit `engine`, `provider`, or `base_url`.
5. **Model Prefix Heuristics (`agent.model`):**
   - literal prefix `claude-` → [`AnthropicEngine`](../src/chatflow_agent/core/engines/anthropic.py)
   - `gpt-*`, `o1*`, `o3*`, `chatgpt-*`, `text-embedding-*`, `dall-e*` → [`OpenAIEngine`](../src/chatflow_agent/core/engines/openai_compatible.py) (`provider="openai"`)
   - `grok*` → [`OpenAIEngine`](../src/chatflow_agent/core/engines/openai_compatible.py) (`provider="grok"`)
   - literal prefix `deepseek-` → [`OpenAIEngine`](../src/chatflow_agent/core/engines/openai_compatible.py) (`provider="deepseek"`)
   - `gemma*`, `llama*`, `mistral*`, `qwen*`, `phi*` → [`OpenAIEngine`](../src/chatflow_agent/core/engines/openai_compatible.py) (`provider="ollama"`)
6. **Fallback Engine:** Uses `default_engine` when one was supplied and no earlier rule matched. Applies to Gemini models and to models without a recognized provider prefix (e.g. `o4-mini`, which intentionally falls back to the default engine). If `agent.api_key` is set and `default_engine` is a plain [`GeminiEngine`](../src/chatflow_agent/core/engines/gemini.py) (such as the one `Runner` builds when no `engine` is passed), a copy of it that uses the agent's key is used instead of the `Runner` or environment credentials; the provider stays Gemini. Any other `default_engine` (a subclass or a custom engine) is used unchanged.
7. **Ultimate Default:** Instantiates [`GeminiEngine`](../src/chatflow_agent/core/engines/gemini.py).

#### Engine Implementations & Cross-Provider Normalization

- **[`GeminiEngine`](../src/chatflow_agent/core/engines/gemini.py):** Calls the Google Gemini REST API (`https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent`) directly via `httpx.AsyncClient` without requiring the `google-genai` SDK. Supports `GEMINI_API_KEY` / `GOOGLE_API_KEY`. Each history message becomes its own `Content` entry (user text and tool results as `user`, model text and tool calls as `model`); consecutive turns are not merged. The agent instructions, plus any `Role.SYSTEM` history messages, are sent as `systemInstruction`. From each `functionCall` part in the response, `id`, `name`, `args`, and the part's `thoughtSignature` are kept (`ToolCall.thought_signature`, stored with the session, including SQLite). On the next request each signature is sent back unchanged in the same part, as Gemini requires during tool calls and handoffs. A model message whose calls carry no signature (sessions from earlier versions, or calls produced by another provider) gets Google's documented placeholder `skip_thought_signature_validator` on its first call only. `OpenAIEngine` and `AnthropicEngine` never send the signature, and it is not logged ([#306](https://github.com/GustavoBaranda/chatflow-agent/issues/306)). It reads `candidates[0].finishReason`: `MAX_TOKENS` and `CONTINUATION` raise `ProviderError` when the response contains function calls (no tool runs) or no text, and keep truncated text with a `WARNING`; blocked reasons (`SAFETY`, `RECITATION`, `BLOCKLIST`, `PROHIBITED_CONTENT`, `SPII`, and the others Google documents) and malformed ones (`MALFORMED_FUNCTION_CALL`, `MISSING_THOUGHT_SIGNATURE`, and the others) raise `ProviderError`; other unexpected values are logged. Messages name the reason, never conversation content or `finishMessage`.
- **[`OpenAIEngine`](../src/chatflow_agent/core/engines/openai_compatible.py):** Calls OpenAI-compatible `/chat/completions` REST endpoints directly via `httpx.AsyncClient` without requiring the `openai` SDK package. Supports OpenAI (`OPENAI_API_KEY`), xAI Grok (`XAI_API_KEY`), DeepSeek (`DEEPSEEK_API_KEY`), Groq (`GROQ_API_KEY`), Ollama (`http://localhost:11434/v1`), vLLM, and custom OpenAI-compatible endpoints. Enforces strict credential isolation via `_resolve_api_key()` and `_is_official_endpoint()`: environment API keys are sent only to their provider's official HTTPS endpoint and never leaked to local loopback servers or custom third-party `base_url` endpoints. It reads `choices[0].finish_reason`: `length`, and DeepSeek's `insufficient_system_resource` and `aborted`, raise `ProviderError` when the response contains tool calls (no tool runs) or no text, and keep truncated text with a `WARNING`; `content_filter` raises `ProviderError`; other unexpected values are logged. Messages name the provider and the reason, never conversation content.
- **[`AnthropicEngine`](../src/chatflow_agent/core/engines/anthropic.py):** Calls the Anthropic Messages REST API (`https://api.anthropic.com/v1/messages`, `anthropic-version: 2023-06-01`) directly via `httpx.AsyncClient` using `ANTHROPIC_API_KEY`. It reads `stop_reason`: a response cut off by `max_tokens` or `model_context_window_exceeded` raises `ProviderError` when it contains tool calls (no tool runs) or no text, and keeps truncated text with a `WARNING`; `refusal` and `schema_enforcement_failed` raise `ProviderError`; other unexpected values are logged. Messages name the reason, never conversation content.
- **[`ScriptedEngine`](../src/chatflow_agent/testing.py) (`chatflow_agent.testing`):** A public test double, not a provider. It replays a fixed script of model turns (`reply`, `call_tool`, `call_tools`, `handoff_to`, `fail`, or a callable), so tests exercise the real `Runner`, tools, handoffs, and rollback offline. `attach(*agents)` sets it as `agent.engine`, rule 1 above, so it wins over `provider`, `base_url`, and the `Runner` engine. Handoff tool names are resolved at call time by pairing `agent.handoffs` with the handoff tools that `Agent.get_all_tools()` lists after the agent's own tools.
- **System Prompt Normalization (`system_prompt`):** For providers with a top-level system field (`GeminiEngine` and `AnthropicEngine`), [`system_prompt()`](../src/chatflow_agent/core/engines/base.py) receives the resolved value of `agent.get_instructions()` and concatenates it with any `Role.SYSTEM` messages present in the session history.
- **Deterministic Tool-Call ID Normalization (`replacement_tool_call_id`):** When a conversation hands off between providers with incompatible tool-call ID rules (e.g., OpenAI's 40-character limit or Anthropic's `^[a-zA-Z0-9_-]{1,64}$` pattern), [`replacement_tool_call_id()`](../src/chatflow_agent/core/engines/base.py) maps non-conforming IDs deterministically to `"call_" + sha256(id)[:24]` in the outbound request while keeping the original ID intact in `session.history`.
- **Optional Provider Usage Metadata (`TurnUsage`):** Each [`EngineTurnResult`](../src/chatflow_agent/core/engines/base.py) exposes an optional `usage: TurnUsage | None` attribute representing token counts reported by the provider for that single engine call (`input_tokens`, `output_tokens`, `total_tokens`, `reasoning_tokens`, and a recursively immutable defensive copy of the provider's usage payload in `raw`). Access it directly from `result = await engine.generate_turn_async(agent, history)` via `result.usage`.
  - `GeminiEngine` reads `usageMetadata` (`promptTokenCount`, `candidatesTokenCount`, `totalTokenCount`, `thoughtsTokenCount`).
  - `OpenAIEngine` reads `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`, and `completion_tokens_details.reasoning_tokens`).
  - `AnthropicEngine` reads `usage` (`input_tokens`, `output_tokens`); Anthropic does not report `total_tokens` or a separate `reasoning_tokens` counter, so those fields remain `None` (never synthesized or estimated).
  - Usage metadata is optional and not guaranteed for every engine or provider (for example, `ScriptedEngine`, custom `BaseEngine` subclasses, or OpenAI-compatible servers that omit `usage` return `usage=None`). Missing or invalid fields remain `None` without raising `ProviderError` or inventing zeros. `AgentResponse` and persisted session history are unchanged.
- **Retries & Rate-Limit Backoff:** All three engines retry transient failures (`429`, `500`, `502`, `503`, `504`, plus `529` on Anthropic) and connection-establishment failures (`ConnectError`, `ConnectTimeout`). One counter starts at 0 and is shared by those statuses and connect failures. While it is below `max_retries`, the engine waits and tries again. `max_retries`, `base_delay`, and `max_delay` default to 3, `1.0`, and `10.0`. `GeminiEngine` accepts them as ordinary constructor arguments. `OpenAIEngine` and `AnthropicEngine` accept the same three only as keyword arguments (`OpenAIEngine(api_key=..., max_retries=1, base_delay=0.5, max_delay=4.0)`). On all three engines a boolean, a negative value, or a non-finite number raises `ConfigurationError`, and `0` is allowed. `max_retries` must be an exact integer. `GeminiEngine(timeout_seconds=30.0)` must be a finite number greater than 0; `0`, a boolean, `None`, or a non-finite number raises `ConfigurationError`. It remains the total bound for that attempt. The defaults are one initial attempt plus at most 3 retries (4 attempts). Delays use exponential backoff plus jitter, with `base_delay` as the exponential base. On a status retry, a valid numeric `Retry-After` replaces that base; Gemini also accepts an HTTP-date. Invalid, negative, and non-finite `Retry-After` values are ignored. Connect retries do not read `Retry-After`. The sleep is capped by `max_delay` and never exceeds it. Other request, read, write, and pool failures are not retried, because the request may have reached the provider. Non-retryable errors or exhausted retries raise [`ProviderError`](../src/chatflow_agent/exceptions.py).
- **Per-attempt timeouts differ by engine.** `GeminiEngine(timeout_seconds=30.0)` wraps each POST in `asyncio.wait_for`, so `timeout_seconds` is a total bound for that attempt; a trickling body cannot outlast it. The retry sleep is outside that wait. A client the engine opens for one attempt is constructed with that `httpx` timeout. Inside `async with runner:`, the shared pool has no client-wide timeout and each request passes `timeout=timeout_seconds`. `OpenAIEngine(timeout=60.0, *, attempt_timeout_seconds=None)` and `AnthropicEngine(timeout=60.0, *, attempt_timeout_seconds=None)` pass `timeout` to `httpx.AsyncClient`, which applies it separately to connect, read, write, and pool; a body that arrives inside each read window can take longer than `timeout`. Passing a positive finite `attempt_timeout_seconds` wraps each single POST in `asyncio.wait_for` (excluding retry backoff), cancelling the attempt and raising `ProviderError` without retrying on expiry; invalid values (including booleans, zero, negative, `nan`, and `inf`) raise `ConfigurationError`. Read, write, and pool timeouts are not retried. On Gemini, a total-attempt `asyncio.TimeoutError` is retried only when the trace shows the attempt was still connecting and had not started sending the request. `Runner.run_async(..., turn_timeout=...)` is keyword-only. It bounds the turn's async work, including every attempt and its backoff, and starts only after the session lock is held. Queue wait does not count. It must be a positive finite number; `None` sets no limit. On expiry the async work is cancelled, the session is restored, and `TimeoutError` is raised. A synchronous tool that has already started in its worker thread is not stopped; the session stays fenced until it returns. `WhatsAppChannel(llm_timeout_seconds=120.0)` applies that value as this turn limit after the lock is held; `None` or `inf` sets no limit, and `queue_timeout_seconds` bounds only the wait. `Runner.run(..., *, turn_timeout=None)` forwards that same keyword-only limit to `run_async()`. `CLIChannel(..., *, turn_timeout=None)` forwards it to `run()` for each turn it dispatches. With their default `None`, `CLIChannel` and `TelegramChannel` set no turn limit. An injected `http_client` keeps its own timeout and is never closed: OpenAI and Anthropic then do not apply `timeout` to the request (while `attempt_timeout_seconds`, if set, still wraps each attempt in `asyncio.wait_for`), and Gemini still enforces `timeout_seconds` with `asyncio.wait_for` without overriding the client's timeout.

### 4.5. Tool Introspection, Schema Generation & Validation (`core/tools.py`)

[`Tool`](../src/chatflow_agent/core/tools.py) bridges Python callables and LLM function-calling declarations:

- **Signature Introspection:** Resolves postponed annotations (`from __future__ import annotations`) via `inspect.signature(fn, eval_str=True)`. If resolution fails, it logs a warning, retains the unresolved signature, and uses the compatibility `STRING` fallback. `typing.Annotated[T, ...]` metadata is ignored for schema mapping; `functools.partial` and callable instances are supported by normal signature inspection and async-callable detection. The callable's docstring becomes the tool description, but parameter descriptions are not parsed from it.
- **Supported Type Annotations:**
  - Primitives: `str`, `int`, `float`, `bool`
  - Collections: `list[T]`, `tuple[T, ...]`, homogeneous fixed tuples such as `tuple[float, float]`, `set[T]`, `frozenset[T]`, `Sequence[T]`, `dict[K, V]`, and `Mapping[K, V]`. Unparameterized collections use `STRING` array items; heterogeneous tuples omit `items` and emit a warning.
  - Unions & Optionals: `T | None` (`nullable: True`) and multi-type `Union[A, B]` (`anyOf`)
  - Unknown non-union annotations (including `Literal`, `Enum`, `TypedDict`, dataclasses, and Pydantic models) preserve backward compatibility by mapping to `STRING`; they are not expanded into structured schemas.
- **Schema Validation & Compatibility Fallbacks (`ToolSchemaError`):** If a union contains an unsupported member (for example `int | Callable`), [`Tool`](../src/chatflow_agent/core/tools.py) raises [`ToolSchemaError`](../src/chatflow_agent/exceptions.py) at registration time because that union cannot be represented safely. Unknown non-union and unresolved annotations retain the `STRING` fallback.
- **Dual Schema Output:**
  - `to_gemini_declaration()`: Produces OpenAPI 3.0 declarations with uppercase type names (`OBJECT`, `STRING`, `INTEGER`, `NUMBER`, `BOOLEAN`, `ARRAY`).
  - `to_openai_parameters()`: Converts the canonical schema into standard JSON Schema with lowercase type names, converting `nullable: True` into type unions or `anyOf` branches. `AnthropicEngine` reuses this JSON Schema conversion via `to_anthropic_tool()`.
- **Runtime Execution & Validation (`Tool.execute_async`, `Tool.execute`, `Tool.__call__`):** Runtime argument validation is enabled by default via `validate_args=True`. Before the tool is invoked, it validates required arguments, rejects unexpected arguments when `**kwargs` is absent, coerces numeric strings to numbers (while rejecting booleans, NaN, and infinity), coerces numbers to strings for `str` parameters (while rejecting booleans and collections), supports parameters with leading underscores or named `model_config`, and preserves the backward-compatible schema/validation fallback (`STRING` / `Any`) for annotations not expressible in schema. When arguments fail validation, it raises [`ToolArgumentValidationError`](../src/chatflow_agent/exceptions.py) with redacted inputs, without invoking the underlying function or dispatching a worker thread. Omitted parameters preserve native Python default binding and mutable default semantics. With `validate_args=False`, arguments are passed through unchanged and ordinary Python call binding still rejects missing or unexpected arguments. `Tool.execute_async()` invokes `async def` callables directly and dispatches synchronous callables to a worker thread. The return value is not serialized. In `Tool.execute_async()` and `Tool.execute()`, ordinary invocation or execution exceptions derived from `Exception` are wrapped in [`ToolExecutionError`](../src/chatflow_agent/exceptions.py); `Tool.__call__` calls the function directly and does not add that wrapper. `asyncio.CancelledError`, `KeyboardInterrupt`, and `SystemExit` derive directly from `BaseException` and propagate without that wrapper.

### 4.6. Session Stores, SQLite Concurrency & Worker Offloading (`core/memory.py`)

`chatflow-agent` provides two session storage backends sharing the [`SessionContext`](../src/chatflow_agent/core/memory.py) interface:

| Feature | `SessionStore` / `SessionContext` | `SQLiteSessionStore` / `SQLiteSessionContext` |
| :--- | :--- | :--- |
| **Storage Medium** | Ephemeral in-memory RAM | SQLite database (file on disk or `:memory:`) |
| **Tables** | Python dicts (`_sessions`, `_processed_ids`) | `chatflow_sessions`, `chatflow_messages`, `chatflow_processed_messages` |
| **SQLite Pragmas** | N/A | All connections: `busy_timeout=10000` ms. File-backed only: `journal_mode=WAL`, `synchronous=NORMAL`. Shared-cache memory does not enable WAL. The implementation does not set `foreign_keys=ON`. |
| **Event-Loop I/O Model** | Direct in-memory execution on event loop | Exact file-backed `SQLiteSessionStore` instance only: offloaded to 4-thread `ThreadPoolExecutor` (`_run_blocking`)<br>Subclasses, custom stores, and `:memory:`: not automatically offloaded; `:memory:` uses a shared-cache keeper connection with `threading.RLock` on the event loop |
| **Lock Coordination** | Per-context `asyncio.Lock`, dropped when the session is idle. A second event loop raises `CrossLoopTurnError` | Shared weak lock registry (`_SessionLockRegistry`) per `(event_loop, session_id)` + `session.refresh()` |
| **Rollback Mechanism** | Snapshot replacement via `restore_history()` | A `Runner` turn buffers file writes and commits them once in `commit_turn()` (`BEGIN IMMEDIATE`, session row before messages). Failure restores memory and leaves the journal inactive; disk is rewritten only if this turn committed rows or another writer changed the session |

- **Lock Scope:** Store-managed locks serialize a session only within one store instance and running event loop. They do not serialize separate store instances, processes, or threads with different event loops; SQLite transactions still protect individual database operations in those cases. `SessionStore` does not wait across loops: the second loop gets `CrossLoopTurnError`, and the idle `asyncio.Lock` is discarded so the next loop is not bound to a closed one. `SQLiteSessionStore` does not raise that error and still lets turns from different loops interleave.
- **Non-Blocking File I/O (`_offloads_blocking_io` & `_run_blocking`):**
  - Only an exact, file-backed `SQLiteSessionStore` instance (`type(store) is SQLiteSessionStore`) lazily creates a 4-worker `ThreadPoolExecutor` (`thread_name_prefix="chatflow-sqlite"`). Subclasses and custom stores are not automatically offloaded.
  - For that exact-store case, `Runner` wraps store and session calls in `_run_blocking()`. If the awaiting task is cancelled while a worker-thread call is already running, `_run_blocking()` shields (`asyncio.shield`) and awaits the worker until the SQLite operation finishes so its effects are recorded in the rollback journal before re-raising `CancelledError`.
- **Concurrent Session Deletion (`SessionDeletedError`):**
  - This guard is specific to [`SQLiteSessionStore`](../src/chatflow_agent/core/memory.py) and `SQLiteSessionContext`. If `store.delete(session_id)` or `store.clear()` removes a SQLite session while a turn is running, `commit_turn()` updates `chatflow_sessions` before inserting messages. A zero-row update raises [`SessionDeletedError`](../src/chatflow_agent/exceptions.py) and that transaction rolls back, so the turn does not leave orphaned `chatflow_messages` rows or resurrect the session. Direct `add_message()`, `update_metadata()`, and `set_active_agent()` outside a turn raise `SessionDeletedError` when the session row is already gone, before memory changes. `update_metadata({})` still returns without touching the database. The in-memory `SessionStore` does not provide this deletion guard.
- **Message Deduplication:** `SessionStore` protects its monotonic-time TTL map with a private thread lock. `SQLiteSessionStore.record_processed_message()` uses one atomic SQLite upsert for check-and-record, then purges expired IDs in the same connection transaction. Each store's `dedup_ttl_hours` controls expiration. `BaseSessionStore.supports_message_dedup` is `False`. Its `is_message_processed()` and `record_processed_message()` raise [`MessageDedupNotSupportedError`](../src/chatflow_agent/exceptions.py) and do not accept the id. A custom store that records ids overrides both methods and sets `supports_message_dedup = True`. Setting the flag without those overrides still raises. A store that never calls the methods can leave the flag `False`; constructing it is unchanged. `SessionStore`, `SQLiteSessionStore`, and their subclasses already set the flag and keep their current implementations.

### 4.7. Channels & Webhook Security (`channels/`)

The provided channels inherit from [`BaseChannel`](../src/chatflow_agent/channels/base.py) (`attach(runner)`, `dispatch(session_id, message, metadata)`, `dispatch_async(session_id, message, metadata, *, turn_timeout=None)`, and abstract `run(**kwargs)`) and raise [`ChannelError`](../src/chatflow_agent/channels/base.py) if dispatched before a `Runner` is attached. `turn_timeout` is keyword-only and defaults to `None`, so existing callers and overrides that do not pass it stay unbounded unless they set a limit another way. Telegram and WhatsApp use `split_message(text, max_len=4096)` to chunk long outbound replies along paragraph/line/sentence/word boundaries:

- **[`CLIChannel`](../src/chatflow_agent/channels/cli.py):** Interactive terminal channel (`run()` and `send_message()`). Keyword-only `turn_timeout` (default `None`) bounds each dispatched turn; on expiry `run()` prints the timeout and reads the next line. Supports `/reset` to clear conversation memory, displays `[Transferred to <agent>]` handoff indicators, and exits cleanly on `exit`/`quit`/`salir` or `EOFError`/`KeyboardInterrupt`.
- **[`TelegramChannel`](../src/chatflow_agent/channels/telegram.py):**
  - **Async Polling (`run()`):** Built on `python-telegram-bot` (`chatflow-agent[telegram]`, raising [`DependencyError`](../src/chatflow_agent/exceptions.py) if not installed). Handles `/start`, `/reset`, and text updates with `ChatAction.TYPING` indicators and 4,096-character message chunking. Supports optional keyword-only `concurrent_updates` (`False` by default for sequential processing; accepts `bool`, a positive `int`, or a `BaseUpdateProcessor` instance, raising [`ConfigurationError`](../src/chatflow_agent/exceptions.py) on invalid values) so updates across distinct chats can run concurrently while per-session serialization remains governed by `Runner`. When a successful turn's reply cannot be sent, `TimedOut` and other `NetworkError`s (uncertain delivery) and `Forbidden` send no `fallback_message`; `BadRequest` and other errors send it if no chunk was delivered yet.
  - **Optional turn timeout:** Keyword-only `turn_timeout` (default `None`) is forwarded by `_handle_message()` through `dispatch_async(..., turn_timeout=...)` to `Runner.run_async()`. `None` keeps the previous unbounded dispatch. A positive finite number of seconds (not a `bool`) is required otherwise; `0`, negatives, `nan`, `inf`, and non-numeric values raise `ConfigurationError`. On expiry the runner rolls the session back, the handler logs `turn_timeout` and `chat_id` without the user text or the bot token, sends `fallback_message`, and returns, so the next update is processed even when `concurrent_updates` is `False`. A synchronous tool that has already started is not stopped; `_sync_work` fences that chat only, and another chat still receives a reply. Set `turn_timeout` in production, especially with `concurrent_updates=False` and synchronous tools, so one stalled turn cannot hold every later update.
  - **Group Chat Reset Protection & Session-Safe Reset:** Restricts `/reset` in `group` and `supergroup` chats to group `creator` and `administrator` members via `get_chat_member` (failing closed on API errors), then delegates history clearing to `await runner.reset_session_async(chat_id)`, which coordinates with the session's turn lock and sync-work barrier and offloads `get_session` / `clear_history` via `_run_blocking()` when backed by an exact, file-backed `SQLiteSessionStore` instance (`type(store) is SQLiteSessionStore`).
- **[`WhatsAppChannel`](../src/chatflow_agent/channels/whatsapp.py):**
  - **Fail-Closed Signature & Token Verification:** Built on FastAPI and Uvicorn (`chatflow-agent[whatsapp]`, with OpenAPI `/docs` and `/redoc` disabled by default via `enable_docs=False`). Requires `app_secret` when `verify_signature=True` (the default, raising `ConfigurationError` (a `ValueError` subclass) at initialization if omitted). Validates `hub.verify_token` on `GET /webhook` and `X-Hub-Signature-256` (`sha256=...`) on `POST /webhook` using constant-time `hmac.compare_digest`.
  - **Payload Size Guard:** Validates `Content-Length` before buffering the body (returning HTTP `411` if missing and HTTP `413` if either `Content-Length` or the raw body exceeds `max_body_size=1_048_576` bytes / 1 MiB).
  - **Atomic Deduplication & Background Dispatch:** Atomically records each incoming `wamid` via `store.record_processed_message(wamid)` before enqueuing `BackgroundTasks`, returning an immediate HTTP `200 OK` acknowledgement. If that call raises `MessageDedupNotSupportedError`, the webhook returns HTTP `500` with `detail` `Message deduplication is not available`; any other exception from that call returns HTTP `500` with `detail` `Message deduplication failed`. Either way the failing message and the later ones of the delivery are not queued, the messages recorded before it still run, and the body includes `messages_queued`. The endpoint returns that response instead of raising, because FastAPI drops the background tasks of a request that raises. The log names the store class and, for other exceptions, the error class; it omits the error text, the `wamid`, the phone number, and the message text. This store call is offloaded via `_run_blocking()` only for an exact, file-backed `SQLiteSessionStore` instance (`type(store) is SQLiteSessionStore`); subclasses and custom stores are not automatically offloaded. This is at-most-once admission: a process crash after recording but before/during background processing can leave the message acknowledged but unprocessed. The channel enforces `queue_timeout_seconds` (default `120.0`) and `llm_timeout_seconds` (default `120.0`) via `_dispatch_limits` plus a `_DispatchBackstopTimeout` (`queue + turn + 1.0s`), sending `fallback_message` on timeout or error while masking phone numbers (`_mask_phone`) in logs, including the traceback and chained causes of a background turn's error. Each delivery runs as one background task (`_process_delivery_background()`) that groups the accepted messages by sender: different senders run concurrently, at most `max_concurrent_senders` (default `10`) per delivery, and each sender's messages run one at a time in the order received. Neither timeout runs while a message waits for its sender's place. The server's graceful shutdown waits for that task, and cancelling it cancels every sender in the delivery.
  - **Resilient Outbound Delivery:** Chunks replies with `split_message(..., max_len=4096)` and retries HTTP `429` (honoring `Retry-After`) and connection errors (`ConnectError`, `ConnectTimeout`) with exponential backoff + jitter up to `max_outbound_retries=3` (without retrying `ReadTimeout`/`WriteTimeout` to avoid duplicate messages), while detecting 24-hour window expiration (Meta error code `131047`, triggering `on_24h_window_expired`).

### 4.8. Resource Lifecycle & Cleanup

- **Runner Connection Pooling (`async with runner:`):**
  - Entering `async with runner:` opens a reference-counted [`_ClientPool`](../src/chatflow_agent/core/engines/_http_pool.py) scoped to the running event loop.
  - While open, `Runner` lends this pool via the `_lent_pool` `ContextVar` to `GeminiEngine`, `OpenAIEngine`, and `AnthropicEngine` turns that do not have a custom `http_client`, reusing TCP/TLS connections across turns.
  - Exiting the outermost `async with runner:` block on that loop calls `pool.stop_lending()` and `await pool.aclose()`, waiting for any in-flight requests to finish before closing the underlying `httpx.AsyncClient`.
- **Synchronous Wrapper (`Runner.run()`):**
  - Runs one turn, and then the turns it queued with `spawn_turn()`, on its own event loop inside an `async with runner:` scope.
  - Before closing the connection pool scope, `run()` cancels and awaits any other pending background tasks created on that loop (`_cancel_other_tasks`) so no task attempts to use the pooled client after closure.
  - Keyword-only `turn_timeout` (default `None`) is passed to `run_async()` and is not validated again in `run()`. On expiry, the turn is cancelled and rolled back inside `run_async()`, then closing the private event loop shuts down its default executor — so if a synchronous (`def`) tool started by that call is still running, `Runner.run()` waits for that thread to finish before raising `TimeoutError`, so it can return well after the limit. On Python 3.12+ asyncio stops that wait after 300 seconds with a `RuntimeWarning`; the session stays fenced until the tool returns.
  - Calling `Runner.run()` from inside an already running event loop raises `RuntimeError` immediately.
- **SQLite Store Closure (`SQLiteSessionStore.close()`):**
  - `store.close()` (or exiting `with SQLiteSessionStore(...) as store:`) is idempotent: it shuts down the worker `ThreadPoolExecutor` (`wait=False`) and closes the `:memory:` keeper connection. Subsequent store/context operations routed through it raise `RuntimeError` indicating that the store is closed.
- **Channel Scope Integration:**
  - `WhatsAppChannel` wraps its FastAPI `lifespan_context` (`_with_runner_scope`) in the attached runner's `async with runner:` scope so all webhook turns and startup/shutdown handlers reuse pooled connections.
  - `TelegramChannel.run()` enters `async with runner:` inside `post_init` and closes it in `post_shutdown` (or in `finish_after_polling` if interrupted by a signal before `post_shutdown` completes).

---

## 5. Exception Hierarchy (`exceptions.py`, `channels/base.py`)

All custom framework errors inherit from [`ChatFlowError`](../src/chatflow_agent/exceptions.py) and are exported at the top level of `chatflow_agent`:

```text
Exception
 └── ChatFlowError
      ├── ConfigurationError        (also subclasses ValueError; raised on invalid agent/engine/provider configuration)
      ├── MaxIterationsError        (.agent_name, .max_tool_iterations, .tool_calls_executed; tool iteration limit reached, turn rolled back)
      ├── ProviderError             (raised when communication with an LLM provider fails)
      ├── DependencyError           (.feature, .extra_package; raised when an optional extra is missing)
      ├── ToolExecutionError        (.tool_name, .original_error; raised when a tool fails at runtime)
      │    └── ToolArgumentValidationError (model-supplied arguments failed validation before the tool ran)
      ├── ToolSchemaError           (raised at tool registration for an unrepresentable union schema)
      ├── AgentHandoffError         (raised on unauthorized, unknown, or mismatched handoff targets)
      ├── CrossLoopTurnError        (also subclasses RuntimeError; SessionStore turn already running on another event loop)
      ├── ReentrantTurnError        (also subclasses RuntimeError; raised on same-session inline re-entry)
      ├── SessionDeletedError       (SQLite only: raised when a stored session is deleted concurrently mid-turn)
      ├── SessionStorageError       (SQLite only: a database operation failed; also subclasses the original sqlite3 error class)
      ├── MessageDedupNotSupportedError (raised when a store is asked to record an id it does not persist)
      ├── JsonCodecError            (raised when a value cannot be prepared for JSON encoding)
      └── ChannelError              (channels/base.py; raised when a channel operation fails or has no Runner attached)
```

---

## 6. Package Layout (`src/chatflow_agent/`)

```text
src/chatflow_agent/
├── __init__.py                 # Public API exports (__all__)
├── memory.py                   # Public compatibility re-exports for session-store classes
├── types.py                    # Domain models: Role, Message, ToolCall, ToolResult, Handoff, AgentResponse
├── exceptions.py               # Exception hierarchy rooted at ChatFlowError
├── core/
│   ├── __init__.py
│   ├── agent.py                # Agent definition, @agent.tool decorator, synthetic handoff tools
│   ├── engine.py               # Backward-compatible engine re-exports
│   ├── runner.py               # Runner orchestration, concurrency locks, timeouts, rollback, connection pooling
│   ├── tools.py                # Tool signature introspection, schema generation, wrapped execution
│   ├── memory.py               # SessionContext, SessionStore, SQLiteSessionContext, SQLiteSessionStore, worker pool
│   └── engines/
│       ├── __init__.py
│       ├── base.py             # BaseEngine ABC, EngineTurnResult, TurnUsage, system_prompt(), replacement_tool_call_id()
│       ├── factory.py          # 7-step resolve_engine() provider resolution
│       ├── _http_pool.py       # Shared per-loop _ClientPool & _lent_pool ContextVar
│       ├── gemini.py           # GeminiEngine (httpx REST client)
│       ├── openai_compatible.py# OpenAIEngine (OpenAI, Grok, DeepSeek, Groq, Ollama, vLLM, custom base_url)
│       └── anthropic.py        # AnthropicEngine (httpx REST client for Anthropic Messages API)
└── channels/
    ├── __init__.py
    ├── base.py                 # BaseChannel abstract interface
    ├── cli.py                  # Interactive terminal channel
    ├── telegram.py             # Telegram Bot API channel (long polling)
    └── whatsapp.py             # Meta WhatsApp Cloud API channel (ASGI Webhook, HMAC-SHA256, deduplication)
```
