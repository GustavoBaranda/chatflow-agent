<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/GustavoBaranda/chatflow-agent/main/docs/assets/logo-full-dark.svg">
    <img src="https://raw.githubusercontent.com/GustavoBaranda/chatflow-agent/main/docs/assets/logo-full-light.svg" alt="Chatflow-Agent" width="520">
  </picture>
</p>

# chatflow-agent

[![CI](https://github.com/GustavoBaranda/chatflow-agent/actions/workflows/test.yml/badge.svg)](https://github.com/GustavoBaranda/chatflow-agent/actions/workflows/test.yml)
[![PyPI version](https://img.shields.io/pypi/v/chatflow-agent.svg)](https://pypi.org/project/chatflow-agent/)
[![Status: Beta](https://img.shields.io/badge/status-beta-orange.svg)](#scope-and-limits)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-checked-blue.svg)](https://mypy-lang.org/)

🌐 **Language:** **English** | [Español](README.es.md) · [Scope and limits](#scope-and-limits) · [Architecture](docs/ARCHITECTURE.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Changelog](CHANGELOG.md) · [Contributing](#-contributing) · [PyPI Package](https://pypi.org/project/chatflow-agent/) · [Discussions](https://github.com/GustavoBaranda/chatflow-agent/discussions) · [Report Issue](https://github.com/GustavoBaranda/chatflow-agent/issues)

> **Build autonomous multi-agent swarms for WhatsApp, Telegram, custom webhook applications, and CLI in Python with a lightweight, provider-agnostic core.**

```bash
pip install chatflow-agent
```

`chatflow-agent` is an async-first Python framework for orchestrating multi-agent conversational workflows across real-world messaging channels. Inspired by lightweight agent handoff patterns, it combines provider-agnostic LLM engines with built-in concurrency locks, transactional turn rollbacks, SQLite persistence, and turnkey channel adapters for **WhatsApp (Meta Cloud API)**, **Telegram**, and **CLI**, plus a custom webhook example application.

> [!NOTE]
> **What's New in `0.5.3` (Beta, 2026-12-29):** Fixes for the `0.5` Beta. `Runner.run()` now completes the follow-up turns queued with `spawn_turn()` instead of cancelling them, so it can take longer to return. The model can call tools with positional-only parameters, any failure while encoding a tool result becomes a tool error instead of failing the turn, and a failed SQLite commit restores the session once. `WhatsAppChannel` rejects webhooks when `app_secret` becomes empty after construction, and its logs no longer contain raw message IDs. No public API was removed or renamed. See the [0.5.3 changelog](CHANGELOG.md#053---2026-12-29). Upgrading from `0.4.x` still requires the [0.5 migration guide](docs/MIGRATION_0.5.md).

![chatflow-agent Architecture: Input Channels (WhatsApp, Telegram, Webhook, CLI) connected to Runner and Session Memory, orchestrating a Triage Agent and a Specialist Agent with autonomous peer handoff and @agent.tool actions](https://raw.githubusercontent.com/GustavoBaranda/chatflow-agent/main/docs/images/architecture-en.png)

---

## Table of Contents

1. [Key Features](#key-features)
2. [Scope and limits](#scope-and-limits)
3. [Installation & Requirements](#installation--requirements)
4. [Quickstart](#quickstart)
5. [Our Contributors](#our-contributors)
6. [Supported Providers & Configuration](#supported-providers--configuration)
7. [Agents, Tools & Handoffs](#agents-tools--handoffs)
8. [Sessions, Persistence & Concurrency](#sessions-persistence--concurrency)
9. [Tool Idempotency & Side-Effect Handling](#tool-idempotency--side-effect-handling)
10. [Available Channels](#available-channels)
11. [Testing your agents](#testing-your-agents)
12. [Usage Examples](#usage-examples)
13. [Technical Documentation](#technical-documentation)
14. [Contributing](#-contributing)
15. [Support the Project](#-support-the-project)
16. [License](#license)

---

## Key Features

* **Ultra-Lightweight Core:** Only 2 core runtime dependencies (`pydantic>=2.6.0`, `httpx>=0.27.0,<1.0`). All LLM engines (**Google Gemini**, **OpenAI**, **Anthropic Claude**, **xAI Grok**, **DeepSeek**, **Groq**, **Ollama**, and **vLLM**) work out of the box over native `httpx` REST without heavy SDK chains; optional channel dependencies are installed only when needed.
* **Omnichannel Connectors:** Built-in adapters for **WhatsApp (Meta Cloud API)**, **Telegram**, and interactive **CLI**, plus an example custom webhook application built with Starlette.
* **Multi-Provider Freedom:** Run agents on **Google Gemini**, **OpenAI**, **Anthropic Claude**, **xAI Grok**, **DeepSeek**, **Groq**, or local models via **Ollama** (**Google Gemma**, Llama, Mistral, Qwen, Phi) and **vLLM**—even mixing different providers within the same multi-agent swarm.
* **Autonomous Peer Handoffs:** Agents delegate conversations to specialist peers dynamically based on user intent, persisting the active specialist and session metadata across turns and server restarts.
* **Built-in Resilience:** Per-session `asyncio.Lock` serialization, non-blocking worker-thread offloading for file-backed SQLite stores, automatic history/agent/metadata rollback on mid-turn failures or timeouts, and an anti-500 webhook shield for Meta Cloud API.

---

## Scope and limits

`chatflow-agent` 0.5.3 runs one complete turn inside one process. The list below is that contract. It is not a schedule of later features. Mechanisms are in [Scope and limits](docs/ARCHITECTURE.md#scope-and-limits). What you see when a limit is hit is in [Troubleshooting](docs/TROUBLESHOOTING.md).

* **Complete turns.** `Runner.run_async()` finishes a turn and returns one `AgentResponse`, or restores the checkpoint and raises. `BaseEngine.generate_turn_async()` returns one `EngineTurnResult` (`text`, `tool_calls`, `raw_response`, and optional `usage`) after the provider response is complete. There is no token-streaming method.
* **Concurrency.** Turns of one session take an `asyncio.Lock` for one store instance and one running event loop. Other sessions can proceed. `SessionStore` raises `CrossLoopTurnError` when that session is already in use on another loop. `SQLiteSessionStore` does not raise that error, and turns from different loops can interleave. Separate processes and store instances are not coordinated.
* **SQLite.** A `Runner` turn on `SQLiteSessionStore` keeps history, the active agent, and metadata in memory and writes them once, at the end, in `commit_turn()`. A crash before that commit leaves the previous committed turn. Writes made outside a turn still commit immediately. A file-backed store persists with that file. `SQLiteSessionStore(":memory:")` is lost when the store is closed or the process exits. `busy_timeout` is 10 seconds per operation. This is not a distributed lock.
* **Synchronous tools.** A `def` tool runs on a worker thread. A turn timeout or cancellation does not stop it after it has started. That session stays fenced until the callable returns or raises. Other sessions continue.
* **WhatsApp admission.** With an attached `Runner`, the channel records the `wamid`, queues the background turn, and returns HTTP 200. If the process stops after that record and before the turn finishes, the id stays stored and a later delivery of the same `wamid` is skipped. That is at-most-once, not exactly-once. A provider failure during the background turn does not change that HTTP 200; the user receives `fallback_message`. A store that does not implement deduplication, and a deduplication write that fails (for example, one that stays locked past `busy_timeout`), are different: the request returns HTTP 500, and the failing id and the later ones of the same delivery are not recorded. Messages of that delivery recorded before the failure still run once, and Meta's retry processes only the missing ones. The channel logs only the first 12 hexadecimal characters of the SHA-256 digest of each `wamid`. Deduplication and message metadata still use the original ID.
* **Custom stores.** `BaseSessionStore.supports_message_dedup` is `False`. The inherited `is_message_processed()` and `record_processed_message()` raise `MessageDedupNotSupportedError` and do not store the id. A store that records ids overrides both methods and sets `supports_message_dedup = True`. Setting the flag without those overrides still raises. `SessionStore` and `SQLiteSessionStore` already record ids. A store that never calls the methods can leave the flag `False`.
* **Speech and audio.** There is no speech-to-text, text-to-speech, or audio API. A WhatsApp message whose type is not text, including a voice note, is not transcribed. When outbound credentials are set, the channel sends `unsupported_media_message`. Speech is not planned for the core install: convert audio to text before `Runner.run_async()` and the reply back to audio after it, in application code or a separate package ([#269](https://github.com/GustavoBaranda/chatflow-agent/issues/269)).

---

## Installation & Requirements

* **Python:** `3.10`, `3.11`, `3.12`, or `3.13`
* **Core dependencies:** `pydantic>=2.6.0`, `httpx>=0.27.0,<1.0`

Install only the extras your deployment requires:

```bash
# Core framework (all LLM engines via HTTPX, SQLite & in-memory stores, CLI channel)
pip install chatflow-agent

# With WhatsApp Webhook connector (FastAPI + Uvicorn)
pip install "chatflow-agent[whatsapp]"

# With Telegram Bot connector (python-telegram-bot)
pip install "chatflow-agent[telegram]"

# Complete channel bundle (telegram and whatsapp extras)
pip install "chatflow-agent[all]"
```

> [!NOTE]
> The `webhook` extra, deprecated in `0.5.0`, is removed in `0.6.0`. Only the installation shortcut goes away: `WhatsAppChannel` and your own webhooks keep working. For your own FastAPI service, use `pip install chatflow-agent fastapi uvicorn`; to run [`examples/webhook_api_service.py`](examples/webhook_api_service.py), use `pip install chatflow-agent starlette uvicorn`. See the [0.6 migration guide](docs/MIGRATION_0.6.md).

### Version status

`chatflow-agent` is in **Beta**, and there is no stable release line today. `pip install chatflow-agent` installs the latest `0.5.x` release, the only one that receives fixes.

| Version | Published as | Status today |
| :--- | :--- | :--- |
| `0.5.x` | Beta | Current line. Only its latest release is supported. |
| `0.4.0`, `0.4.1` | Production/Stable | Unsupported. The project moved to the Beta label in `0.5.0` ([#262](https://github.com/GustavoBaranda/chatflow-agent/issues/262)). |
| `0.3.x` and earlier | Alpha | Unsupported. |

A Beta release can change behavior. In a deployed application, pin the exact version you tested and read the [changelog](CHANGELOG.md) before upgrading. The support policy is in [SECURITY.md](SECURITY.md).

---

## Quickstart

### Async Multi-Agent Quickstart (Recommended for Webhooks & Bots)

```python
import asyncio
from chatflow_agent import Agent, Runner

# 1. Define specialist agents
tech_agent = Agent(
    name="TechSupport",
    model="gemini-3.5-flash-lite",
    instructions="Help customers troubleshoot technical issues.",
)
billing_agent = Agent(
    name="Billing",
    model="gemini-3.5-flash-lite",
    instructions="Help customers with invoices, subscriptions, and payments.",
)

# 2. Frontline agent with autonomous peer handoffs
receptionist = Agent(
    name="Receptionist",
    model="gemini-3.5-flash-lite",
    instructions="Greet the customer and transfer them to TechSupport or Billing.",
    handoffs=[tech_agent, billing_agent],
)

async def main() -> None:
    # Using 'async with Runner(...)' pools HTTP connections across turns for GeminiEngine
    async with Runner(starting_agent=receptionist) as runner:
        result = await runner.run_async(
            session_id="user_whatsapp_1",
            user_message="Hi! I need help with an invoice error on my account.",
        )
        print(f"[{result.active_agent_name}]: {result.content}")
        # Output: [Billing]: I would be glad to help check your invoice. Could you share your account ID?

if __name__ == "__main__":
    asyncio.run(main())
```

### Synchronous Quickstart (`runner.run()`)

For CLI scripts, cron jobs, or synchronous applications where no event loop is running, call `runner.run()` directly:

```python
from chatflow_agent import Agent, Runner

agent = Agent(
    name="Assistant",
    model="gemini-3.5-flash-lite",
    instructions="Answer concisely.",
)

runner = Runner(starting_agent=agent)
response = runner.run(session_id="sync_user_1", user_message="Hello!")
print(f"[{response.active_agent_name}]: {response.content}")
```

> [!NOTE]
> `runner.run()` manages its own event loop via `asyncio.run()`. Calling `runner.run()` from inside an already running event loop (such as a FastAPI endpoint or an `async def` function) raises a `RuntimeError` directing you to `await runner.run_async(...)` instead. Optional keyword-only `turn_timeout` is forwarded to `run_async()`; omit it, or pass `None`, for no limit.

---

## Our Contributors

`chatflow-agent` is built with the help of an international community of developers who contribute code, bug fixes, security hardening, test coverage, and documentation improvements. Every contribution—large or small—helps keep the framework reliable and accessible.

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/GustavoBaranda">
          <img src="https://avatars.githubusercontent.com/u/99224470?v=4&s=100" width="64" height="64" alt="@GustavoBaranda" /><br />
          <sub><b>@GustavoBaranda</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/KeuqS">
          <img src="https://avatars.githubusercontent.com/u/50778230?v=4&s=100" width="64" height="64" alt="@KeuqS" /><br />
          <sub><b>@KeuqS</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/mehdimirzafaruk">
          <img src="https://avatars.githubusercontent.com/u/78604694?v=4&s=100" width="64" height="64" alt="@mehdimirzafaruk" /><br />
          <sub><b>@mehdimirzafaruk</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/wzd8888">
          <img src="https://avatars.githubusercontent.com/u/324454403?v=4&s=100" width="64" height="64" alt="@wzd8888" /><br />
          <sub><b>@wzd8888</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/kudala-bharani">
          <img src="https://avatars.githubusercontent.com/u/121555407?v=4&s=100" width="64" height="64" alt="@kudala-bharani" /><br />
          <sub><b>@kudala-bharani</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/mikemikimike">
          <img src="https://avatars.githubusercontent.com/u/186855910?v=4&s=100" width="64" height="64" alt="@mikemikimike" /><br />
          <sub><b>@mikemikimike</b></sub>
        </a>
      </td>
    </tr>
    <tr>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/ganeshmshetty">
          <img src="https://avatars.githubusercontent.com/u/174030451?v=4&s=100" width="64" height="64" alt="@ganeshmshetty" /><br />
          <sub><b>@ganeshmshetty</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/krishna2707">
          <img src="https://avatars.githubusercontent.com/u/104905235?v=4&s=100" width="64" height="64" alt="@krishna2707" /><br />
          <sub><b>@krishna2707</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/jsdhwfmax">
          <img src="https://avatars.githubusercontent.com/u/185589469?v=4&s=100" width="64" height="64" alt="@jsdhwfmax" /><br />
          <sub><b>@jsdhwfmax</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/aazminu">
          <img src="https://avatars.githubusercontent.com/u/203570326?v=4&s=100" width="64" height="64" alt="@aazminu" /><br />
          <sub><b>@aazminu</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/ompatil1906">
          <img src="https://avatars.githubusercontent.com/u/162890913?v=4&s=100" width="64" height="64" alt="@ompatil1906" /><br />
          <sub><b>@ompatil1906</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/sarantez">
          <img src="https://avatars.githubusercontent.com/u/219886830?v=4&s=100" width="64" height="64" alt="@sarantez" /><br />
          <sub><b>@sarantez</b></sub>
        </a>
      </td>
    </tr>
    <tr>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/hyverysmart">
          <img src="https://avatars.githubusercontent.com/u/174257490?v=4&s=100" width="64" height="64" alt="@hyverysmart" /><br />
          <sub><b>@hyverysmart</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/Aaqibhafeezkhan">
          <img src="https://avatars.githubusercontent.com/u/292322256?v=4&s=100" width="64" height="64" alt="@Aaqibhafeezkhan" /><br />
          <sub><b>@Aaqibhafeezkhan</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/SumiRann1">
          <img src="https://avatars.githubusercontent.com/u/183981948?v=4&s=100" width="64" height="64" alt="@SumiRann1" /><br />
          <sub><b>@SumiRann1</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/jay23606">
          <img src="https://avatars.githubusercontent.com/u/4602056?v=4&s=100" width="64" height="64" alt="@jay23606" /><br />
          <sub><b>@jay23606</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/Iqranawaz-debug">
          <img src="https://avatars.githubusercontent.com/u/189026955?v=4&s=100" width="64" height="64" alt="@Iqranawaz-debug" /><br />
          <sub><b>@Iqranawaz-debug</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/dbdefault">
          <img src="https://avatars.githubusercontent.com/u/246079841?v=4&s=100" width="64" height="64" alt="@dbdefault" /><br />
          <sub><b>@dbdefault</b></sub>
        </a>
      </td>
    </tr>
    <tr>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/Erfouni">
          <img src="https://avatars.githubusercontent.com/u/232311059?v=4&s=100" width="64" height="64" alt="@Erfouni" /><br />
          <sub><b>@Erfouni</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/bercedev">
          <img src="https://avatars.githubusercontent.com/u/75228263?v=4&s=100" width="64" height="64" alt="@bercedev" /><br />
          <sub><b>@bercedev</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/Gokulnaath07">
          <img src="https://avatars.githubusercontent.com/u/69805954?v=4&s=100" width="64" height="64" alt="@Gokulnaath07" /><br />
          <sub><b>@Gokulnaath07</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/tyza66">
          <img src="https://avatars.githubusercontent.com/u/83948628?v=4&s=100" width="64" height="64" alt="@tyza66" /><br />
          <sub><b>@tyza66</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/rahul05ranjan">
          <img src="https://avatars.githubusercontent.com/u/11793455?v=4&s=100" width="64" height="64" alt="@rahul05ranjan" /><br />
          <sub><b>@rahul05ranjan</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/MbappeWU">
          <img src="https://avatars.githubusercontent.com/u/41976297?v=4&s=100" width="64" height="64" alt="@MbappeWU" /><br />
          <sub><b>@MbappeWU</b></sub>
        </a>
      </td>
    </tr>
    <tr>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/madhavidayma21">
          <img src="https://avatars.githubusercontent.com/u/98448374?v=4&s=100" width="64" height="64" alt="@madhavidayma21" /><br />
          <sub><b>@madhavidayma21</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/dannyward630">
          <img src="https://avatars.githubusercontent.com/u/71604164?v=4&s=100" width="64" height="64" alt="@dannyward630" /><br />
          <sub><b>@dannyward630</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/IENVYshanks">
          <img src="https://avatars.githubusercontent.com/u/139435017?v=4&s=100" width="64" height="64" alt="@IENVYshanks" /><br />
          <sub><b>@IENVYshanks</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/jamesyshd19-cmyk">
          <img src="https://avatars.githubusercontent.com/u/335269212?v=4&s=100" width="64" height="64" alt="@jamesyshd19-cmyk" /><br />
          <sub><b>@jamesyshd19-cmyk</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/jwalith4418-Mj">
          <img src="https://avatars.githubusercontent.com/u/232281058?v=4&s=100" width="64" height="64" alt="@jwalith4418-Mj" /><br />
          <sub><b>@jwalith4418-Mj</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/helmipradita">
          <img src="https://avatars.githubusercontent.com/u/50313181?v=4&s=100" width="64" height="64" alt="@helmipradita" /><br />
          <sub><b>@helmipradita</b></sub>
        </a>
      </td>
    </tr>
    <tr>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/curforever">
          <img src="https://avatars.githubusercontent.com/u/77817413?v=4&s=100" width="64" height="64" alt="@curforever" /><br />
          <sub><b>@curforever</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/pranaykhodade1922-dot">
          <img src="https://avatars.githubusercontent.com/u/230861847?v=4&s=100" width="64" height="64" alt="@pranaykhodade1922-dot" /><br />
          <sub><b>@pranaykhodade1922-dot</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/saifofficial0778-svg">
          <img src="https://avatars.githubusercontent.com/u/243795448?v=4&s=100" width="64" height="64" alt="@saifofficial0778-svg" /><br />
          <sub><b>@saifofficial0778-svg</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/volkan-creator">
          <img src="https://avatars.githubusercontent.com/u/79569887?v=4&s=100" width="64" height="64" alt="@volkan-creator" /><br />
          <sub><b>@volkan-creator</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/loaff123">
          <img src="https://avatars.githubusercontent.com/u/133622825?v=4&s=100" width="64" height="64" alt="@loaff123" /><br />
          <sub><b>@loaff123</b></sub>
        </a>
      </td>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/DX39062">
          <img src="https://avatars.githubusercontent.com/u/87467200?v=4&s=100" width="64" height="64" alt="@DX39062" /><br />
          <sub><b>@DX39062</b></sub>
        </a>
      </td>
    </tr>
    <tr>
      <td align="center" valign="top" width="16.66%">
        <a href="https://github.com/alarape64">
          <img src="https://avatars.githubusercontent.com/u/323359519?v=4&s=100" width="64" height="64" alt="@alarape64" /><br />
          <sub><b>@alarape64</b></sub>
        </a>
      </td>
    </tr>
  </tbody>
</table>
<!-- ALL-CONTRIBUTORS-LIST:END -->

Earlier contributors whose GitHub accounts are no longer available: HarshRajSinghania, bfs2021.

See the [full contributor graph on GitHub](https://github.com/GustavoBaranda/chatflow-agent/graphs/contributors) or check the [Contributing](#-contributing) section to join the project.

---

## Supported Providers & Configuration

### Configuring API Keys

You can supply credentials using any of the following three methods:

#### 1. Direct in Python Code

Pass `api_key` to `Runner` (shared with the default engine) or directly to an individual `Agent`:

```python
# Pass to Runner (used by the default GeminiEngine)
runner = Runner(starting_agent=my_agent, api_key="AIzaSyYourGeminiKey")

# Or pass directly to a specific Agent
grok_agent = Agent(
    name="GrokSpecialist",
    provider="grok",
    model="grok-4.7",
    api_key="xai-your-key-here",
    instructions="You are a research specialist.",
)
```

#### 2. Using a `.env` File

Create a `.env` file in your project root and load it with `python-dotenv` (optional external package: `pip install python-dotenv`):

```env
GEMINI_API_KEY="AIzaSy..."
OPENAI_API_KEY="sk-..."
ANTHROPIC_API_KEY="sk-ant-..."
XAI_API_KEY="xai-..."
DEEPSEEK_API_KEY="sk-..."
GROQ_API_KEY="gsk_..."
```

```python
from dotenv import load_dotenv

load_dotenv()
```

#### 3. Via Terminal Environment Variables

* **Windows (PowerShell):**
  ```powershell
  $env:GEMINI_API_KEY="AIzaSy..."
  ```
* **Linux / macOS (Bash/Zsh):**
  ```bash
  export GEMINI_API_KEY="AIzaSy..."
  ```

### Provider Reference Table

| Provider | Engine | Environment Variable | `Agent` Configuration |
| :--- | :--- | :--- | :--- |
| **Google Gemini** | `GeminiEngine` | `GEMINI_API_KEY` | `model="gemini-3.5-flash-lite"` |
| **OpenAI** | `OpenAIEngine` | `OPENAI_API_KEY` | `provider="openai"`, `model="gpt-5.4-mini"` |
| **Anthropic Claude** | `AnthropicEngine` | `ANTHROPIC_API_KEY` | `provider="anthropic"`, `model="claude-sonnet-4-6"` |
| **xAI Grok** | `OpenAIEngine` | `XAI_API_KEY` | `provider="grok"`, `model="grok-4.7"` |
| **DeepSeek** | `OpenAIEngine` | `DEEPSEEK_API_KEY` | `provider="deepseek"`, `model="deepseek-chat"` |
| **Groq** | `OpenAIEngine` | `GROQ_API_KEY` | `provider="groq"`, `model="llama-3.3-70b-versatile"` |
| **Ollama (Local)** | `OpenAIEngine` | *None required* | `provider="ollama"`, `model="gemma2:9b"` |
| **vLLM / Local Server** | `OpenAIEngine` | *None on `localhost`* | `base_url="http://localhost:8000/v1"`, `model="..."` |

> [!NOTE]
> **Tools with reasoning models.**
> * [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna) and [GPT-6 Sol](https://developers.openai.com/api/docs/models/gpt-6-sol) require `reasoning_effort="none"` for function calling in Chat Completions. For tools and handoffs, pass the model and engine to `Agent`, for example `model="gpt-6-luna"` and `engine=OpenAIEngine(reasoning_effort="none")`. [#302](https://github.com/GustavoBaranda/chatflow-agent/issues/302#issuecomment-8079077981) cites user reports that this also works with GPT-5.6.
> * [GPT-6 Astra, GPT-6.1 Sol and GPT-6.1 Terra](https://developers.openai.com/api/docs/guides/latest-model?model=gpt-6-astra) require the Responses API for tool calling. [GPT-6.2 Astra and GPT-6.2 Sol](https://developers.openai.com/api/docs/guides/reasoning) reject `"none"`.
> * `AnthropicEngine` does not keep Claude's thinking blocks between tool calls ([#303](https://github.com/GustavoBaranda/chatflow-agent/issues/303)). With models that think by default, such as Claude Sonnet 5.5 and 5.6, the reasoning is lost between calls, and the API can answer HTTP 400. According to Anthropic's documentation, `claude-sonnet-4-6` runs without thinking unless a request enables it.
>
> Recommended today for tools, according to each provider's documentation: `gemini-3.5-flash-lite`, `gpt-5.4-mini`, `claude-sonnet-4-6`, and `grok-4.7`.

* **Built-in HTTPX Engines:** All engines (`GeminiEngine`, `OpenAIEngine`, and `AnthropicEngine`) are included out of the box with `pip install chatflow-agent`—no extra provider SDKs required.
* **Additional Environment Variables:** `GeminiEngine` also accepts `GOOGLE_API_KEY` as a fallback and `GOOGLE_GEMINI_BASE_URL` for custom endpoints. `Ollama` optionally reads `OLLAMA_API_KEY`, and any `OpenAIEngine` preset honors `<PROVIDER>_BASE_URL` (e.g., `OPENAI_BASE_URL`, `OLLAMA_BASE_URL`).
* **Model Prefix Auto-Detection:** When `provider` is omitted on `Agent`, `resolve_engine()` automatically selects the engine from `agent.model`:
  * **Google Gemini (`GeminiEngine`):** `gemini-*` (or default fallback)
  * **OpenAI (`OpenAIEngine`):** `gpt-*`, `o1*`, `o3*`, `chatgpt-*`
  * **Anthropic Claude (`AnthropicEngine`):** `claude-*`
  * **xAI Grok (`OpenAIEngine`):** `grok*`
  * **DeepSeek (`OpenAIEngine`):** `deepseek-*`
  * **Ollama Local (`OpenAIEngine`):** `gemma*`, `llama*`, `mistral*`, `qwen*`, `phi*`
  * **Groq & vLLM / Local Servers (`OpenAIEngine`):** Selected explicitly via `provider="groq"` or `base_url="http://localhost:8000/v1"`.

### Reasoning effort for Chat Completions

`reasoning_effort` is a keyword-only argument to `OpenAIEngine`. Omit it or pass Python `None` to leave the field out of requests. Pass a string such as `"none"` to send it on every request from that engine, even without tools.

The constructor validates the value by `provider`, even if you override `base_url`. With `provider="openai"` (the default), it accepts the [Chat Completions values](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) `"none"`, `"minimal"`, `"low"`, `"medium"`, `"high"`, `"xhigh"` and `"max"`. For other providers, the engine forwards any non-empty string without leading or trailing whitespace. Invalid values raise `ConfigurationError` at construction. Check which values your endpoint and model support.

### Engine request timeouts

These limits apply to one HTTP attempt. They are separate from a turn limit. The sleep between retries is outside the attempt timeout.

* **`GeminiEngine(timeout_seconds=30.0)` bounds each attempt in total.** `generate_turn_async()` wraps the POST in `asyncio.wait_for(..., timeout=timeout_seconds)`. A slow or trickling response cannot outlast that value. The value must be a finite number of seconds greater than 0; a boolean, `0`, a negative number, `None`, or a non-finite number raises `ConfigurationError`. A client the engine opens for that attempt is constructed with the same `httpx` timeout. Inside `async with runner:`, the shared pool has no client-wide timeout; each request passes `timeout=timeout_seconds`.
* **`OpenAIEngine(timeout=60.0)` and `AnthropicEngine(timeout=60.0)` bound each HTTP operation, not the whole attempt.** The number is passed to `httpx.AsyncClient`, which applies it separately to connect, read, write, and pool. A response that keeps delivering bytes inside each read window can take longer than `timeout`. To bound the total duration of each single HTTP attempt (excluding retry backoff), pass the optional keyword-only `attempt_timeout_seconds` (positive finite number; default `None` preserves existing behavior). When it expires, the attempt is cancelled, `ProviderError` is raised, and the attempt is not retried.
* **What is retried.** A read, write, or pool timeout raises `ProviderError` and is not retried. An `attempt_timeout_seconds` expiry on `OpenAIEngine` or `AnthropicEngine` also raises `ProviderError` and is not retried. `ConnectError` and `ConnectTimeout` are retried. On Gemini, a total-attempt `asyncio.TimeoutError` is retried only when the attempt trace shows the connection was still opening and the request had not started to be sent. Retriable HTTP statuses are `429`, `500`, `502`, `503`, and `504`, plus `529` on Anthropic. One counter starts at 0 and is shared by those connect failures and statuses. While it is below `max_retries`, the engine waits and tries again. `max_retries` defaults to 3: one initial attempt plus at most 3 retries (4 attempts). `GeminiEngine` takes it as a normal constructor argument. `OpenAIEngine` and `AnthropicEngine` take it only as a keyword argument, for example `OpenAIEngine(api_key=..., max_retries=1)`. A boolean, a negative number, or a non-integer raises `ConfigurationError`; `0` is allowed.
* **The wait between attempts** is exponential backoff plus jitter. The exponential base is `base_delay` (default `1.0` seconds) and the sleep is capped by `max_delay` (default `10.0` seconds), so it never exceeds `max_delay`. `GeminiEngine` takes both as normal constructor arguments. On `OpenAIEngine` and `AnthropicEngine` both are keyword-only, for example `AnthropicEngine(api_key=..., base_delay=0.5, max_delay=4.0)`. A boolean, a negative number, or a non-finite number raises `ConfigurationError`; `0` is allowed. `max_delay` may be lower than `base_delay`. On a status retry, a valid numeric `Retry-After` replaces the exponential base; Gemini also accepts an HTTP-date. An invalid, negative, or non-finite `Retry-After` is ignored. Connect retries do not read `Retry-After`. This sleep is not part of `timeout`, `attempt_timeout_seconds`, or `timeout_seconds`.
* **A whole turn** is bounded by keyword-only `Runner.run_async(..., turn_timeout=...)`. The limit starts once the turn holds the session lock, so queue wait does not count. It must be a positive finite number; `None` (the default) sets no limit. On expiry the turn's async work is cancelled, the session is restored, and `TimeoutError` is raised. It does not stop a synchronous (`def`) tool that has already started in its worker thread; the session stays fenced until that tool returns. See [Production Resilience & Concurrency](#production-resilience--concurrency). `Runner.run(..., *, turn_timeout=None)` forwards that same keyword-only limit to `run_async()`; the rollback happens on time, but `run()` can return later than the limit while an already-running synchronous tool finishes. `CLIChannel(..., *, turn_timeout=None)` forwards that keyword-only value to `run()` for every turn it dispatches, from the interactive loop and from `send_message()` ([#266](https://github.com/GustavoBaranda/chatflow-agent/issues/266)). `None`, the default, keeps the unbounded CLI turn. On expiry the CLI prints the timeout to stderr and reads the next line; the runner has already rolled the session back. A synchronous tool that already started keeps running, and `run()` waits for it as described for `Runner.run()` below. `TelegramChannel(..., *, turn_timeout=None)` forwards that keyword-only value to `run_async()` ([#239](https://github.com/GustavoBaranda/chatflow-agent/issues/239)). `None`, the default, keeps the previous unbounded dispatch. A positive finite value rolls the turn back on expiry and the bot sends `fallback_message`. Set it in production when `concurrent_updates` is `False` or tools are synchronous, so one stalled turn does not hold later updates; a synchronous tool that already started still fences only that chat. `WhatsAppChannel(llm_timeout_seconds=120.0)` applies that value as the turn limit after the lock is held; `None` or `inf` sets no limit, and `queue_timeout_seconds` bounds only the wait for the session.
* **An injected `http_client` keeps its own `httpx` timeout, and the engine never closes it.** `OpenAIEngine` and `AnthropicEngine` then do not apply their `timeout` parameter to the request, while `attempt_timeout_seconds` (if set) still wraps each attempt in `asyncio.wait_for`. `GeminiEngine` still wraps the attempt in `asyncio.wait_for(..., timeout=timeout_seconds)` and does not replace the timeout configured on that client, so the client's own limit can fire first.

In short: `timeout` is `httpx`'s per-operation limit, `attempt_timeout_seconds` bounds a single HTTP attempt in total (without including backoff or retries), and `Runner.run_async(..., turn_timeout=...)` / `Runner.run(..., *, turn_timeout=...)` bounds the turn's async work across attempts, backoff, tools, and handoffs.

### Truncated and refused responses

The engines read why a response ended before it becomes a turn. Errors and logs name the provider and the reason, never conversation content.

* **`AnthropicEngine` reads `stop_reason`.** `max_tokens` and `model_context_window_exceeded` mean the response was cut off. If it contains tool calls, the engine raises `ProviderError` and no tool runs. If it has no text, it raises `ProviderError` instead of returning an empty reply. Truncated text without tool calls is kept and logged at `WARNING`. `refusal` and `schema_enforcement_failed` raise `ProviderError` and the response is discarded; for `refusal` the message includes `stop_details.category` when it is a short identifier such as `cyber`, never the explanation. `end_turn`, `stop_sequence`, `tool_use`, and a missing `stop_reason` are unchanged. Any other value, such as `pause_turn`, is logged at `WARNING` and the response is used as returned.
* **`OpenAIEngine` reads `choices[0].finish_reason`.** `length` means the response was cut off; DeepSeek's `insufficient_system_resource` and `aborted` mean the generation was interrupted, and are handled the same way. If such a response contains tool calls, the engine raises `ProviderError` and no tool runs. If it has no text, it raises `ProviderError` instead of returning an empty reply. Truncated text without tool calls is kept and logged at `WARNING`. `content_filter` raises `ProviderError` and the response is discarded. `stop`, `tool_calls`, and a missing `finish_reason` are unchanged, as is a response with no `choices`. Any other value is logged at `WARNING` and the response is used as returned. Errors name the configured provider, for example `DEEPSEEK`.
* **`GeminiEngine` reads `candidates[0].finishReason`.** `MAX_TOKENS` and `CONTINUATION` mean the response was cut off. If such a response contains function calls, the engine raises `ProviderError` and no tool runs. If it has no text, it raises `ProviderError` instead of returning an empty reply. Truncated text without function calls is kept and logged at `WARNING`. Blocked output (`SAFETY`, `RECITATION`, `LANGUAGE`, `BLOCKLIST`, `PROHIBITED_CONTENT`, `SPII`, `ESCALATION`, `PUP_LIMITED_DISABLED`, and the `IMAGE_*` equivalents) and malformed output (`MALFORMED_FUNCTION_CALL`, `UNEXPECTED_TOOL_CALL`, `TOO_MANY_TOOL_CALLS`, `MISSING_THOUGHT_SIGNATURE`, `MALFORMED_RESPONSE`) raise `ProviderError` and the response is discarded; `finishMessage` is not included. `STOP`, `FINISH_REASON_UNSPECIFIED`, and a missing `finishReason` are unchanged, as is a response with no candidates. Any other value, such as `OTHER`, is logged at `WARNING` and the response is used as returned. A blocked prompt (`promptFeedback.blockReason`) already raised `ProviderError` before this change.

A `ProviderError` raised during a turn rolls the turn back. `TelegramChannel` and `WhatsAppChannel` then send `fallback_message`; `CLIChannel` prints the error.

### Engine Resolution Precedence (`resolve_engine`)

When executing a turn for an `Agent`, the `Runner` resolves the LLM engine in this exact order:

1. **Agent-level engine (`agent.engine`):** If an explicit `BaseEngine` instance was passed to `Agent(engine=...)`, it is always used.
2. **Explicit Agent provider (`agent.provider`):** Resolved when `agent.provider` is set (`gemini`/`google`, `anthropic`/`claude`, `openai`, `grok`/`xai`, `ollama`/`gemma`, `deepseek`, or `groq`).
3. **Custom Agent endpoint (`agent.base_url`):** If `agent.base_url` is set without an explicit `provider`, routes to `OpenAIEngine` (matching the official provider preset if the URL matches an official endpoint, or requiring an explicit `api_key` unless targeting `localhost`).
4. **Explicit Runner engine (`Runner(engine=...)`):** If a custom `engine` was explicitly passed to `Runner`, it takes precedence over model-name prefix heuristics.
5. **Agent model prefix heuristics (`agent.model`):** Auto-detects `claude-*`, `gpt-*`/`o1*`/`o3*`/`chatgpt-*`, `grok*`, `deepseek-*`, and `gemma*`/`llama*`/`mistral*`/`qwen*`/`phi*`. The `text-embedding-*` and `dall-e*` prefixes also route to `OpenAIEngine`; they match OpenAI model families that are not necessarily conversational models.
6. **Default Runner engine / Gemini fallback:** Uses the runner's default `GeminiEngine` (configured with `Runner(api_key=...)`) or falls back to `GeminiEngine(api_key=agent.api_key)`. If the agent sets its own `api_key`, the runner's default `GeminiEngine` is used with that key instead of the runner's key; the provider stays Gemini. An engine passed explicitly to `Agent(engine=...)` or `Runner(engine=...)` is never changed.

> [!IMPORTANT]
> **Host-Scoped Environment Credentials:** For security, environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `XAI_API_KEY`, `DEEPSEEK_API_KEY`, `GROQ_API_KEY`) are only sent when connecting to their official HTTPS provider endpoints (`api.openai.com`, `api.anthropic.com`, `api.x.ai`, `api.deepseek.com`, `api.groq.com`). They are never forwarded to custom `base_url` endpoints or local Ollama/vLLM servers. To authenticate against a custom OpenAI-compatible proxy, pass `api_key="..."` explicitly on the `Agent` or `OpenAIEngine` (or `api_key=""` if no authentication is required). On an official endpoint, an `OpenAIEngine` with no `api_key` and no environment variable raises `ProviderError` naming the variable before sending anything; `api_key=""` still sends no credential.

> [!WARNING]
> **Vertex AI is not supported.** `GeminiEngine` calls only the Gemini Developer API (Google AI Studio) with an API key. Application Default Credentials (ADC) and the `GOOGLE_GENAI_USE_VERTEXAI`, `GOOGLE_CLOUD_PROJECT`, and `GOOGLE_CLOUD_LOCATION` variables are not used, so setups that relied on them fail with `ProviderError("Gemini API client is not configured. ...")`. Use a Gemini API key, or provide your own engine through `Runner(engine=...)`.
>
> **`GeminiEngine.client` was removed in v0.4.0.** It held the `google-genai` client, which is no longer a dependency. Assigning a fake to it no longer mocks anything. To call the SDK directly, install `google-genai` and create your own client. To mock Gemini in tests or customize HTTP, pass an `httpx.AsyncClient` with `GeminiEngine(http_client=...)`; it stays owned by you and must be used on one event loop only. See the [CHANGELOG](CHANGELOG.md) for the migration steps.
>
> **Prefer header authentication (`api_key_in_query=False`).** By default, `GeminiEngine` sends the API key in the `x-goog-api-key` header. Keep `api_key_in_query=False` whenever compatible with your endpoint: `api_key_in_query=True` places the key in the request URL (`?key=...`), which `httpx` logs at `INFO` level. See [SECURITY.md](SECURITY.md#operational-security-http-dependency-logging) for safe HTTP logging settings.

---

## Agents, Tools & Handoffs

### A. Cloud LLM Agent with Tools

Register synchronous or asynchronous Python functions (including callable class instances and `functools.partial` objects) using `@agent.tool`, the standalone `@tool` decorator, or `agent.add_tool()`:

```python
import asyncio
from chatflow_agent import Agent, Runner

support_agent = Agent(
    name="SupportBot",
    model="gemini-3.5-flash-lite",  # Or provider="openai", model="gpt-5.4-mini"
    instructions="You are a helpful customer support agent for a retail store.",
)

@support_agent.tool
def get_order_status(order_id: str, include_items: bool = False) -> dict:
    """Look up shipping and tracking status for an order."""
    return {
        "order_id": order_id,
        "status": "Out for delivery",
        "carrier": "FedEx",
        "eta": "Today before 6:00 PM",
        "include_items": include_items,
    }

async def main() -> None:
    async with Runner(starting_agent=support_agent) as runner:
        response = await runner.run_async(
            session_id="user_session_101",
            user_message="Hi, can you check the status of my order #FDX-8821?",
        )
        print(f"[{response.active_agent_name}]: {response.content}")

if __name__ == "__main__":
    asyncio.run(main())
```

### B. Local Offline Agent (Google Gemma via Ollama)

Run 100% locally on your machine with zero API costs and full data privacy using [Ollama](https://ollama.com):

1. Start Ollama with Gemma: `ollama run gemma2:9b`
2. Run the script below (works out of the box with `pip install chatflow-agent`):

```python
import asyncio
from chatflow_agent import Agent, Runner

# Connects to http://localhost:11434/v1 with no API key required
local_agent = Agent(
    name="LocalAnalyst",
    provider="ollama",
    model="gemma2:9b",
    instructions="You analyze confidential financial reports locally.",
)

@local_agent.tool
def calculate_vat(subtotal: float, rate_percentage: float = 21.0) -> dict:
    """Calculate VAT tax and total amount."""
    vat = subtotal * (rate_percentage / 100.0)
    return {"subtotal": subtotal, "vat": round(vat, 2), "total": round(subtotal + vat, 2)}

async def main() -> None:
    runner = Runner(starting_agent=local_agent)
    response = await runner.run_async(
        session_id="local_user",
        user_message="Calculate VAT for a $450 invoice.",
    )
    print(f"[{response.active_agent_name}]: {response.content}")

if __name__ == "__main__":
    asyncio.run(main())
```

### C. Multi-Agent Swarm with Autonomous Handoffs

Agents can delegate conversations to peer specialists either through the `handoffs=[...]` declaration (which synthesizes `transfer_to_<agent>` tools automatically) or by returning a `Handoff` object with `context_updates` from a custom tool:

```python
import asyncio
from chatflow_agent import Agent, Handoff, Runner

tech_agent = Agent(
    name="TechSupport",
    model="gemini-3.5-flash-lite",
    instructions="You diagnose hardware and software issues.",
)

@tech_agent.tool
def run_diagnostics(device_id: str) -> str:
    """Checks device telemetry."""
    return f"Device {device_id}: All sensors nominal. Firmware v2.1 up to date."

billing_agent = Agent(
    name="Billing",
    model="gemini-3.5-flash-lite",
    instructions="You handle invoices, subscriptions, and refund requests.",
    handoff_description="Transfer for invoices, subscriptions, and refund requests.",
)

concierge = Agent(
    name="Reception",
    model="gemini-3.5-flash-lite",
    instructions="Greet customers and transfer to TechSupport or Billing as required.",
    handoffs=[tech_agent, billing_agent],
)

# Optional: custom tool returning an explicit Handoff with metadata updates
@concierge.tool
def escalate_vip_billing(account_id: str) -> Handoff:
    """Escalate a VIP customer to Billing and attach their account ID to session metadata."""
    # account_id comes from the model and is not authorization: check access before using it.
    return Handoff(
        target_agent_name="Billing",
        reason="VIP billing inquiry",
        context_updates={"vip_account_id": account_id},
    )

async def main() -> None:
    async with Runner(starting_agent=concierge) as runner:
        resp = await runner.run_async(
            session_id="client_77",
            user_message="My device DEV-42 is blinking red. Can you run diagnostics?",
        )
        print(f"Active Agent: {resp.active_agent_name}")  # Output: TechSupport
        print(f"Response: {resp.content}")

if __name__ == "__main__":
    asyncio.run(main())
```

> [!NOTE]
> * **Dynamic Instructions:** `Agent(instructions=...)` accepts either a `str` or a zero-argument callable `Callable[[], str]` evaluated before every LLM call.
> * **Handoff Descriptions (`handoff_description`):** Pass keyword-only `Agent(..., handoff_description="...")` to set the description of the synthesized `transfer_to_<agent>` tool verbatim (must be a non-empty, non-whitespace string when set, or `None`; invalid values raise `ConfigurationError`). When omitted (`None`), the synthetic tool uses only the target agent's name (`Hand off the dialogue to '<name>'.`) and does not read or expose `instructions` (callable instructions are not evaluated when listing handoff tools).
> * **Unique Agent Names:** Every distinct `Agent` instance in a swarm (or registered later via `agent.add_handoff()` / `runner.register_agent()`) must have a unique, non-empty `name`. Registering two different `Agent` instances with the same `name` raises `ValueError` immediately.
> * **Calls after a handoff:** when one model response contains a handoff and other tool calls, the calls before the handoff run normally. After the first successful handoff, the remaining calls of that response are not run, neither with the previous agent nor with the new one. Each gets an error `ToolResult` (`is_error=True`) saying it was skipped because of the transfer, and the new agent decides what to do on its own turn. With two handoffs in one response, only the first applies.

### Tool Parameter Schemas & `ToolSchemaError`

`Tool` inspects Python type annotations and builds provider-compatible schemas automatically:

**JSON-serializable tool results and metadata.** Return values from tools and values stored in session metadata must be JSON-friendly. Across Gemini, OpenAI-compatible and Anthropic engines, `datetime`/`date`/`time` become ISO-8601 strings and Pydantic models use `model_dump(mode="json")`. SQLite metadata persistence is strict: unsupported objects raise `JsonCodecError` instead of being stored as strings. Tool wire encoding may still coerce remaining leaf values with `str(...)`. A tool result that still cannot be encoded, such as one with a circular reference or a non-string dict key, becomes an error `ToolResult` with the turn's `trace_id`, like other tool failures, and the turn continues; the raw value is neither logged nor sent to the model.

* **Primitives:** `str`, `int`, `float`, `bool`
* **Containers:** `list[T]`, `tuple[T, ...]`, `set[T]`, `frozenset[T]`, `Sequence[T]` (mapped to `ARRAY` with `items` schema), `dict[K, V]`, `Mapping[K, V]` (mapped to `OBJECT`)
* **Nullability & Unions:** `Optional[T]` / `T | None` preserves `nullable: True`; `int | float` widens to `NUMBER`; multi-type unions (`int | str`) emit `anyOf`.
* **Advanced Annotations:** Supports `typing.Annotated[T, ...]`, postponed annotations (`from __future__ import annotations`), and variadic `*args` / `**kwargs` (excluded from the schema).
* **Fail-Fast Validation (`ToolSchemaError`):** If a union or optional annotation contains a custom type that has no concrete JSON schema mapping (e.g., `CustomClass | None`), tool registration raises `ToolSchemaError` immediately instead of silently degrading to `STRING`.

### Runtime Tool Argument Validation

Tools validate model-provided arguments against their Python annotations by default (`validate_args=True`) before synchronous or asynchronous execution. Common numeric strings are coerced to `int` or `float`, numeric values are coerced to `str` for string parameters, and invalid booleans, collections, `NaN`, and infinities are rejected according to the target annotation. A rejected call raises `ToolArgumentValidationError` before the underlying function runs.

Validation also applies when application code calls a decorated `Tool` directly, so tests and direct callers that previously expected a native `TypeError` may now receive `ToolArgumentValidationError`. Disable validation only for tools that intentionally accept raw values, using `@tool(validate_args=False)` or `agent.add_tool(function, validate_args=False)`.

### Identity, Tool Arguments & Authorization

Argument validation checks types and structure, not permissions. Keep these four concepts apart:

| Concept | Meaning |
| :--- | :--- |
| Sender identity | The platform account that the channel reports as the sender of the message. |
| Tool arguments | Values generated by the model. They are requests, not proof of identity. |
| Session metadata | Persistent state that the channel, the application, or a tool (through `Handoff.context_updates`) can write. It can contain values that came from the model. |
| Authorization | The application's decision about what each user may read or change. |

The framework does not currently expose the current turn's sender identity or session metadata through the tool execution context. Tools receive their declared arguments, which may be generated by the model.

An `account_id`, `invoice_id`, or similar identifier written by the model does not show that the user is entitled to that data, even if the record exists. Do not return personal data only because the identifier matches. Your application must verify the user by its own means before allowing access, for example with a code sent to a contact that was already registered.

The example tools in this repository that look up accounts, invoices, or orders return fixed sample data and do not include this check.

### Runner Limits & Public Exceptions

| Parameter / Exception | Default / Base | Description |
| :--- | :--- | :--- |
| `max_tool_iterations` (`Runner`) | `10` | Integer >= 1. Exhaustion raises `MaxIterationsError` and rolls back the turn. See the [0.5 migration guide](docs/MIGRATION_0.5.md). |
| `max_tool_output_bytes` (`Runner`) | `None` | Keyword-only limit per tool result. An integer of at least 19 caps the encoded JSON bytes. Over the limit, history and the model receive `{"truncated": true}`. `None` leaves results unlimited. |
| `max_handoffs_per_turn` (`Runner`) | `5` | Integer >= 0. A value of 0 disables handoffs. Maximum agent-to-agent transfers allowed within a single turn; when exceeded, records an error `ToolResult` (`is_error=True`) and skips remaining tool calls in that batch. |
| `turn_timeout` (`run_async`, `run`) | `None` | Optional per-turn execution limit in seconds, keyword-only on both. `run()` forwards it to `run_async()`. It starts after acquiring the session lock. |
| `ChatFlowError` | `Exception` | Base class for all custom exceptions in `chatflow_agent`. |
| `ConfigurationError` | `ChatFlowError`, `ValueError` | Raised early on invalid agent, engine, provider, or endpoint configuration (e.g., unsupported provider, contradictory Gemini base_url, missing api_key for custom endpoint). |
| `ProviderError` | `ChatFlowError` | Raised on LLM API errors, blocked responses, or malformed payloads (error excerpts capped at 1,000 chars). |
| `ToolSchemaError` | `ChatFlowError` | Raised at tool definition time when a union member cannot be mapped to a JSON schema type. |
| `ToolExecutionError` | `ChatFlowError` | Raised when a tool call fails directly via `Tool.execute_async()`. |
| `ToolArgumentValidationError` | `ToolExecutionError` | Raised when LLM-provided arguments fail schema validation prior to tool execution. |
| `AgentHandoffError` | `ChatFlowError` | Raised when a handoff targets an unknown or unauthorized agent (not declared in `current_agent.handoffs`). |
| `MaxIterationsError` | `ChatFlowError` | Raised when `max_tool_iterations` is reached without a final reply, after the turn is rolled back. Exposes `agent_name`, `max_tool_iterations`, and `tool_calls_executed`. |
| `ReentrantTurnError` | `ChatFlowError`, `RuntimeError` | Raised when a turn attempts to start another turn for the same session inline. |
| `CrossLoopTurnError` | `ChatFlowError`, `RuntimeError` | Raised by `SessionStore` when `run_async()` or `reset_session_async()` targets a session that is already in use on another event loop, instead of waiting on a lock that cannot be shared across loops. |
| `SessionDeletedError` | `ChatFlowError` | Raised when a running SQLite turn's session is deleted concurrently. |
| `SessionStorageError` | `ChatFlowError` | Raised by `SQLiteSessionStore` when a SQLite operation fails, such as a locked database or a corrupted file. It is also an instance of the original `sqlite3` class (for example, `sqlite3.OperationalError`), and `__cause__` holds the original error. |
| `MessageDedupNotSupportedError` | `ChatFlowError` | Raised when `is_message_processed()` or `record_processed_message()` is called on a store that does not record message ids. |
| `DependencyError` | `ChatFlowError` | Raised when an optional provider or channel package is not installed. |
| `JsonCodecError` | `ChatFlowError` | Raised when session metadata or other JSON encoding cannot be completed without unsafe coercion. |

---

## Sessions, Persistence & Concurrency

`chatflow-agent` provides zero-dependency session stores that preserve conversation history, the active specialist agent, and session metadata across turns and process restarts.

### In-Memory Storage (`SessionStore`)

Ideal for local scripting, unit tests, and ephemeral sessions:

```python
from chatflow_agent import Runner, SessionStore

runner = Runner(
    starting_agent=receptionist,
    session_store=SessionStore(default_max_turns=40),
)
```

### Persistent & In-Memory SQLite Storage (`SQLiteSessionStore`)

Built on Python's standard `sqlite3` module with atomic transactions, sliding-window turn pruning, and webhook message deduplication (`dedup_ttl_hours=192`). File-backed stores use Write-Ahead Logging (`WAL`) and persist across restarts; `":memory:"` stores use a shared-cache in-memory database without WAL, and their data is lost when the store is closed:

```python
from chatflow_agent import Runner, SQLiteSessionStore

# File-backed SQLite store (persists across server restarts)
with SQLiteSessionStore(db_path="sessions.db", default_max_turns=30) as session_store:
    runner = Runner(starting_agent=receptionist, session_store=session_store)
    # ... run your application ...

# Or shared in-memory SQLite store for fast, isolated integration tests:
memory_sqlite = SQLiteSessionStore(":memory:")
try:
    runner = Runner(starting_agent=receptionist, session_store=memory_sqlite)
finally:
    memory_sqlite.close()
```

**Key Persistence Features:**

* **Autonomous Handoff Survival:** When a user is transferred to `Billing`, the active agent name and `metadata` are stored in SQLite. After a server restart, subsequent messages continue directly with `Billing`.
* **Sliding Window FIFO Pruning:** Retains the latest `default_max_turns` complete user turns while pruning older messages so LLM context windows stay bounded.
* **Explicit Lifecycle Management:** Use `with SQLiteSessionStore(...) as store:` or call `store.close()` on shutdown to release shared `:memory:` connections and shut down the background worker pool cleanly.

### Production Resilience & Concurrency

`chatflow-agent` includes built-in safeguards engineered for real-world messaging traffic:

* **Per-Session Concurrency Lock (`asyncio.Lock`):** When a user sends multiple messages in rapid succession (e.g., three WhatsApp voice transcriptions or quick texts in 2 seconds), turns of the same session run one at a time, preventing race conditions, overlapping tool executions, or corrupted conversation histories. They run in the order they start waiting for the session (`asyncio.Lock` is fair); that is the order in which the channel starts the turns, which is usually, but not necessarily, the order the messages were sent. With `SQLiteSessionStore`, each queued turn reloads the history, active agent and metadata committed by the previous turn before it starts.
  * **Scope:** the guarantee holds within one process, one store instance and one running event loop (for example, one Uvicorn worker, a Telegram bot, or successive `Runner.run()` calls). Turns for the same session coming from several store instances on the same file, several processes, or several threads with their own event loops are **not** serialized.
  * **Turns started from inside a turn:** code started by a turn (a tool, or a task or thread the tool starts) cannot start another turn of the same session while that turn is running: `runner.run_async()` / `runner.run()` raise `ReentrantTurnError` (a `RuntimeError`) instead of waiting for a lock the current turn may be waiting on. To queue a follow-up turn for the same session, call `runner.spawn_turn(session_id, message)`: it returns an `asyncio.Task` that runs after the current turn ends. Never await that task inside the turn that spawned it; await it (or read its exception) afterwards. Turns of other sessions can be awaited from a tool normally.
  * **`spawn_turn()` with `Runner.run()` and `CLIChannel`:** `run()` closes its event loop when it returns, so it first completes the turns queued with `spawn_turn()`, and still returns the response of the first turn. With `turn_timeout`, it waits for all of them for at most that many seconds more. It cancels and rolls back the unfinished ones, and logs a `WARNING`, if that wait expires, if the first turn fails, or if `run()` is interrupted (for example, by Ctrl-C). Without `turn_timeout`, follow-ups that keep queueing others can keep `run()` waiting indefinitely. `CLIChannel` uses `run()`: it prints the first reply once the queued turns end, and does not print their replies.
  * **Deleting a SQLite session:** `SQLiteSessionStore.delete()` and `clear()` do not wait for running turns. A turn running against `SQLiteSessionStore` when its session is deleted fails with `SessionDeletedError` and leaves no session rows behind; a turn waiting for that session starts a new, empty one. Deleting erases the SQLite session's data; it does not block its id, so a new message creates the session again. This deletion guard is specific to `SQLiteSessionStore` and must not be inferred for the in-memory `SessionStore`.
  * **SQLite and the event loop:** with a file-backed `SQLiteSessionStore`, session reads and writes made by the `Runner`, the WhatsApp webhook and Telegram's `/reset` run in a pool of 4 worker threads owned by the store, so a slow disk or a database locked by another writer does not stop other requests, sessions or timeouts. A SQLite call that has started cannot be interrupted: a cancelled or timed-out turn waits for its running write, rolls back, and only then raises (the timeout is detected on time but reported once the rollback is stored, up to `busy_timeout`, 10 s, per write while the database is locked). The WhatsApp webhook still acknowledges after its deduplication write, and answers HTTP 500 if the lock outlasts `busy_timeout` (Meta then retries). `SessionStore`, `:memory:` SQLite stores, subclasses and custom stores keep running on the event loop. This does not make one SQLite file safe for several workers or processes.
  * **Turn time limit:** `await runner.run_async(session_id, message, turn_timeout=30)` limits the turn itself (keyword-only, seconds). `runner.run(session_id, message, turn_timeout=30)` forwards the same limit. The limit starts once the turn holds the session, so time spent waiting behind earlier turns of the same session does not count. When it expires the turn is cancelled, the session is restored to its state before the turn, and `TimeoutError` is raised. It must be a positive finite number; the default, `None`, sets no limit. `CLIChannel(turn_timeout=...)` forwards one to `run()` for every turn it dispatches.
  * **Synchronous tools after a timeout:** a synchronous (`def`) tool runs in a worker thread, and Python cannot stop a callable that has already started. With `Runner.run_async()`, the timeout and conversational rollback are still reported without waiting for that callable indefinitely, while the session remains fenced until the callable really returns or raises. With `Runner.run()`, rollback still occurs when `turn_timeout` expires, but closing its private event loop waits for the default executor where that callable runs, so `TimeoutError` is normally raised only after the callable returns or raises. On Python 3.10 and 3.11 that wait has no bound; on Python 3.12+ asyncio stops waiting after 300 seconds and emits a `RuntimeWarning`, so `run()` can then raise while the callable is still running. Later turns of that session do not start while it is running; for channels, this residual-work wait counts toward `queue_timeout_seconds`. Other sessions continue normally. If the callable never finishes, the affected session remains fenced (bounded channel requests receive their configured queue-timeout fallback); use timeouts in the tool's own I/O and design side effects to be idempotent. Async tools remain cancellable normally.
  * **WhatsApp:** each message has two separate limits. `queue_timeout_seconds` (default 120) bounds the wait behind earlier turns of the same session: if it expires, the user receives `fallback_message` and the turn is never run (the message is not added to the history and, as before, a Meta retry of the same `wamid` is discarded). `llm_timeout_seconds` (default 120) bounds the turn itself and starts once the turn holds the session: when it expires the turn is cancelled and rolled back and the user receives `fallback_message`. A reply can therefore take up to `queue_timeout_seconds + llm_timeout_seconds`. The logs tell the cases apart: `Session busy ...` (queue limit), `Turn timed out ...` (turn limit), `Dispatch backstop expired ...` (a `dispatch_async()` override that never reached `Runner.run_async()`), and `TimeoutError raised while dispatching ...` (a `TimeoutError` from the provider or other code, not a channel limit). `llm_timeout_seconds=None` or `inf` sets no turn limit. When one webhook delivery carries messages from several senders, up to `max_concurrent_senders` of them (default 10, keyword-only) are processed at the same time, and each sender's messages keep their order. The limit applies to each delivery, not to the whole channel; lower it if your provider's rate limit is low.

* **Meta Anti-500 Error Shield:** Meta's webhook infrastructure retries delivery aggressively if your endpoint returns HTTP 500. `WhatsAppChannel` catches any upstream LLM outages or rate limits, returns **HTTP 200** to Meta to prevent retry storms, dispatches the configured `fallback_message` to the user, and logs clean diagnostic details.

* **Unsupported Media & Ignored Events Handling:** Audio voice notes, photos, and PDF files are safely intercepted with `unsupported_media_message`, while WhatsApp reactions (`reaction`) and system notifications (`system`) are ignored cleanly with HTTP 200 without invoking the `Runner` or sending outbound messages.

* **Turn Failure Rollback:** If an LLM request times out, rate limits, or crashes mid-turn, ChatFlow automatically rolls back dialogue history to the last consistent turn in memory and SQLite (note: rollback reverts conversational history; external side effects of already executed tools are not rolled back), ensuring clean context without orphaned partial turns. See [Tool Idempotency & Side-Effect Handling](#tool-idempotency--side-effect-handling) for how to design tools that are safe to retry.
  * With `SQLiteSessionStore`, the rollback restores the history, active agent and metadata the turn started from, including messages pruned by the sliding window during the turn. If anything else changed the session during the turn (another context updating its metadata or agent, a reset, a delete, or a writer outside the supported scope above), only the failed turn's own changes are reverted, other writers' messages, agent and metadata are kept, and a warning is logged.

### Turn Logging & Token Usage

`Runner` logs each turn on the standard `chatflow_agent.runner` logger, with no extra dependency. Every turn gets a UUIDv4 `turn_id` once the session lock is held, so time spent waiting in the queue is not part of the turn. Each record carries `event`, `turn_id`, `session_id`, and `agent_name` as `LogRecord` attributes, plus the fields below:

| Event | Level | Extra fields |
| :--- | :--- | :--- |
| `turn.start` | `INFO` | None |
| `turn.end` | `INFO` on success, `WARNING` on timeout or cancellation, `ERROR` on error | `outcome`, `duration_ms`, and `error_type` when the turn failed |
| `turn.handoff` | `INFO` | `target_agent_name` |
| `turn.llm_call` | `DEBUG` | `provider` and `model` when known, and the token counts the provider reported |
| `turn.tool_call` | `DEBUG` | `tool_name` |
| `turn.tool_validation_error` | `WARNING` | `tool_name`, `error_type` |
| `turn.tool_error` | `ERROR` | `trace_id` (the same UUID as `turn_id`), `tool_name`, `error_type`, and `original_error_type` when present |
| `turn.rollback_error` | `ERROR` | `error_type` |

```python
import logging

logging.basicConfig(format="%(levelname)s %(name)s %(message)s")
logging.getLogger("chatflow_agent.runner").setLevel(logging.INFO)  # DEBUG adds LLM calls and tool calls
```

These records never include user messages, model replies, tool arguments, API keys, raw exception messages, or tracebacks. Session IDs that look like phone numbers (7 to 15 digits, with an optional leading `+`) are masked, for example `5491***432`; other session IDs are logged as given. `turn_id` is not returned in `AgentResponse` and is not stored in the session.

The same masking applies to the `SQLiteSessionStore` warnings. `WhatsAppChannel` logs a background turn's error with its class and its traceback, chained causes included, with the sender's number masked. Errors raised to your code, such as `SessionDeletedError`, keep the full session ID in their message.

**Token usage:** `EngineTurnResult.usage` is a `TurnUsage` (exported from `chatflow_agent`) with `input_tokens`, `output_tokens`, `total_tokens`, `reasoning_tokens`, and `raw` (a read-only copy of the provider's usage payload), or `None` when the provider reports nothing. A field the provider omits, or reports with an invalid value, stays `None`: nothing is estimated or added up. For example, `AnthropicEngine` leaves `total_tokens` and `reasoning_tokens` as `None`. `AgentResponse` and the stored history do not include usage. Read it from `turn.llm_call` at `DEBUG` level, or from `EngineTurnResult.usage` in a `BaseEngine` subclass that wraps another engine.

More detail: [Troubleshooting: turn observability](docs/TROUBLESHOOTING.md#turn-observability-turn_id) and [ARCHITECTURE section 4.2](docs/ARCHITECTURE.md#42-orchestration-concurrency--turn-lifecycle-corerunnerpy).

---

## Tool Idempotency & Side-Effect Handling

Tools that interact with external systems (process payments, create database records, send emails or messages, call external APIs, create remote resources, or trigger persistent business operations) may be executed again after a failed turn or a user retry. This section explains how to design them so a repeated call does not repeat the real-world effect.

### Conversational Rollback vs. External Effects

When a turn fails, ChatFlow restores the following to the last consistent turn, in memory and in SQLite:

* session history;
* the active agent;
* session metadata.

This does **not** undo operations performed outside `chatflow-agent`. A tool may succeed and produce an external side effect, and the same turn may then fail because of a provider or network error. Since the history is rolled back, the retry no longer contains evidence that the tool already executed, so the same business operation may be requested again.

This is expected behavior in distributed systems. It is handled through idempotent tool design, not through automatic deduplication in the `Runner`.

### Idempotent Tool Design

Identify each business operation with a stable business identifier, such as:

```text
order_id
payment_id
request_id
operation_id
```

Use it to build an idempotency key (a business operation ID) that stays the same across retries:

```python
operation_id = f"refund:{order_id}"
```

An idempotency key identifies one business operation. Reuse it for retries of that same operation, with the same semantic parameters (for example, the same order and amount); a different operation needs a different key.

> A tool only receives the arguments the model supplies, so do not let the model generate the key. Use an identifier that already exists in your system.

### Retry-Safe Tool Design

Claim the key atomically, run the side effect, then record the result. `payment_gateway` is a placeholder for your external system.

```python
import json
import sqlite3

DB_PATH = "operations.db"

with sqlite3.connect(DB_PATH) as conn:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS operations (
            operation_id TEXT PRIMARY KEY,
            status       TEXT NOT NULL,   -- 'pending' | 'done'
            result       TEXT
        )
        """
    )


@billing_agent.tool
def create_refund(order_id: str, amount: float) -> dict:
    """Refund an order. Safe to call more than once for the same order."""
    operation_id = f"refund:{order_id}"

    with sqlite3.connect(DB_PATH) as conn:
        try:
            # 1. Claim the key atomically.
            conn.execute(
                "INSERT INTO operations (operation_id, status) VALUES (?, 'pending')",
                (operation_id,),
            )
        except sqlite3.IntegrityError:
            # Already seen: return the stored outcome instead of repeating the effect.
            status, result = conn.execute(
                "SELECT status, result FROM operations WHERE operation_id = ?",
                (operation_id,),
            ).fetchone()
            if status == "done":
                return {**json.loads(result), "already_processed": True}
            return {"status": "in_progress", "operation_id": operation_id}

    # 2. Execute the side effect, forwarding the key downstream.
    result = payment_gateway.refund(
        order_id=order_id, amount=amount, idempotency_key=operation_id
    )

    # 3. Record the outcome.
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "UPDATE operations SET status = 'done', result = ? WHERE operation_id = ?",
            (json.dumps(result), operation_id),
        )
    return result
```

* Return the stored result when the operation already ran, so the model can answer consistently instead of repeating the action.
* Forward the key to the external system when it supports one.
* **This example does not recover pending operations.** A `pending` row means either that the operation is still running or that execution was interrupted before it completed, and the example cannot tell which. Calling the tool again does not retry a pending operation; it only returns `in_progress`. Your application should reconcile or retry pending operations deliberately, using the same idempotency key.

### Replay Protection

A tool can be called again because a turn is retried after a rollback, the user resends a message, or a channel redelivers a webhook. Idempotent tools make all of these safe: the second call finds the recorded key and returns the stored result.

### External Transaction Tracking

Record what each tool did outside the conversation history (the `operations` table above is a minimal example): the idempotency key, the external system's ID (payment ID, message ID, remote resource ID), the status, and the result returned to the model. A history rollback does not affect this record.

### Recommended Patterns

| Tool type | Recommended approach |
| --- | --- |
| **Payments** | Key on `payment_id` or `order_id` plus the operation; forward the key to the payment provider. |
| **Database records** | Use `UNIQUE` constraints or upserts (`INSERT ... ON CONFLICT`) on a business key. |
| **Emails / messages** | Reserve a pending delivery per `(recipient, message_kind, business_id)`, send it, then confirm the result (see the note below). |
| **External API calls** | Send the provider's idempotency key when available; otherwise look up existing state first. |
| **Remote resources** | Use deterministic names or tags derived from a business ID, and look them up before creating. |
| **Persistent business operations** | Assign an `operation_id` per business action and record it before executing. |

**Emails and messages.** Treat delivery as three separate steps: reserve a pending delivery, send the message, then confirm the result. Recording a "sent" marker *before* sending can lose a message if the process stops before delivery. If delivery succeeds but recording the result fails, a local marker alone cannot guarantee both no duplicates and guaranteed delivery; that requires an external provider that supports idempotency or reconciliation.

---

## Available Channels

### WhatsApp Channel (Meta Cloud API)

Run a webhook server compatible with the official Meta WhatsApp Business Cloud API (requires `pip install "chatflow-agent[whatsapp]"`):

```python
from chatflow_agent import Agent, Runner, WhatsAppChannel

agent = Agent(name="WhatsAppConcierge", instructions="Answer customer inquiries.")
runner = Runner(starting_agent=agent)

channel = WhatsAppChannel(
    verify_token="my_custom_webhook_secret",  # Verification token configured in Meta App
    access_token="EAA...",                    # Meta Permanent/System User Token
    app_secret="a1b2c3d4...",                 # Meta App Secret (required when verify_signature=True)
    phone_number_id="109876543210987",        # WhatsApp Phone Number ID from Meta Dashboard
    fallback_message="We are experiencing a temporary delay. Please try again shortly.",
    unsupported_media_message="Currently I can only process text messages.",
    llm_timeout_seconds=120.0,
    queue_timeout_seconds=120.0,
)

channel.attach(runner)

if __name__ == "__main__":
    # Exposes GET /webhook (verification), POST /webhook (messages), and GET /health
    channel.run(host="0.0.0.0", port=8000)
```

* **Fail-Closed HMAC Verification (`verify_signature=True` by default):** Validates `X-Hub-Signature-256` using `app_secret` on every `POST /webhook` request before parsing JSON.
* **Payload Guards:** Enforces `max_body_size` (default 1 MB, returning HTTP 413 when exceeded or HTTP 411 when `Content-Length` is missing) and returns HTTP 400 for malformed or non-object JSON payloads.
* **Graph API Version (`api_version="v26.0"` by default):** Outbound replies go to `https://graph.facebook.com/{api_version}/{phone_number_id}/messages`. Meta retires each Graph API version on a fixed schedule, and calls made with an expired version are served by the oldest version still available, which can change behavior without an error. Pin the version you have tested, for example `WhatsAppChannel(..., api_version="v27.0")`, and check [Meta's version schedule](https://developers.facebook.com/docs/graph-api/changelog/versions) before it expires. The default changed from `v21.0` (expires January 21, 2027) to `v26.0` in 0.5.1 ([#297](https://github.com/GustavoBaranda/chatflow-agent/issues/297)).
* **One Business Number per Channel:** When `phone_number_id` is set and a webhook change names a different one in `metadata.phone_number_id`, its messages are ignored with a warning and are not recorded as processed ([#370](https://github.com/GustavoBaranda/chatflow-agent/issues/370)). To serve several numbers, use one channel, `Runner`, and session store per number, and deliver each number's events to its own channel, for example with a [callback URL per number](https://developers.facebook.com/documentation/business-messaging/whatsapp/webhooks/override/).
* **Automatic Message Chunking & Outbound Retries:** Outbound replies exceeding 4,096 characters are split cleanly with `split_message()`, and transient network/rate-limit delivery errors are retried with exponential backoff (`max_outbound_retries=3`).

> **Testing locally?** Use a tunnel like [ngrok](https://ngrok.com) (`ngrok http 8000`) or Cloudflare Tunnels to provide Meta with a public HTTPS URL (`https://your-domain.ngrok-free.app/webhook`).

> [!NOTE]
> **API Documentation in Development:** For security, FastAPI interactive documentation (`/docs`, `/redoc`, and `/openapi.json`) is disabled by default in production. To enable Swagger UI and OpenAPI schemas during local development or debugging, pass `enable_docs=True` when instantiating `WhatsAppChannel`:
> ```python
> channel = WhatsAppChannel(
>     ...,
>     enable_docs=True,  # Enables /docs, /redoc, and /openapi.json for local development
> )
> ```

> [!TIP]
> **Production Rate Limiting & Reverse Proxy:** To protect `/webhook` and `/health` endpoints against flood attacks, denial of service (DoS), and CPU exhaustion from unauthenticated requests without risking dropping legitimate Meta webhook bursts at the application level, always place Uvicorn behind a reverse proxy in production (such as Nginx with `limit_req_zone` or Cloudflare Rate Limiting):
> ```nginx
> limit_req_zone $binary_remote_addr zone=whatsapp_limit:10m rate=10r/s;
> location /webhook {
>     limit_req zone=whatsapp_limit burst=20 nodelay;
>     proxy_pass http://127.0.0.1:8000;
>     proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
> }
> ```

### Telegram Channel

Connect your agent swarm to Telegram with async polling, typing indicators, automatic 4,096-character message splitting, and built-in `/start` and `/reset` commands (requires `pip install "chatflow-agent[telegram]"`):

```python
from chatflow_agent import Agent, Runner, TelegramChannel

agent = Agent(name="TelegramBot", instructions="You assist Telegram users.")
runner = Runner(starting_agent=agent)

channel = TelegramChannel(
    token="123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11",  # From @BotFather
    fallback_message="Sorry, a temporary issue occurred. Please retry in a few moments.",
    unsupported_media_message="Please send a text message.",
    concurrent_updates=True,  # Optional (False by default): process distinct chats concurrently
    max_retry_after_seconds=60.0,  # Optional (60.0 by default): abort RetryAfter waits exceeding this cap
    turn_timeout=30.0,  # Optional (None by default): bound each turn; recommended in production
)

channel.attach(runner)

if __name__ == "__main__":
    # Runs async polling; in group chats, /reset is restricted to group administrators
    channel.run()
```

For voice notes, photos, stickers, documents and other attachments, the bot replies with `unsupported_media_message` without starting a turn. Captions are not sent to the agent. Set this keyword argument to customize the reply. Set `unsupported_media_message=None` to skip the built-in attachment handler and register your own. `/start` and `/reset` keep their usual behavior.

> [!NOTE]
> **Telegram `RetryAfter` wait limit (`max_retry_after_seconds`):** `max_retry_after_seconds` is a keyword-only option (default `60.0` seconds) that caps **each individual `RetryAfter` event** — it is not a global turn or delivery timeout. Each reply chunk allows up to 3 retries, so with the default `60.0` a single chunk can accumulate up to 180 seconds of sleep (excluding HTTP request times), and multi-chunk replies can accumulate additional wait across chunks. If Telegram requests a delay above `max_retry_after_seconds`, delivery aborts immediately without sleeping or retrying, without duplicating already-delivered chunks, and without appending `fallback_message` after partial delivery. Passing `max_retry_after_seconds=0.0` allows zero-second delays while rejecting any positive wait. Compared to earlier `0.4.0` prereleases, delays above 60 seconds now abort instead of sleeping for the full requested duration unless you raise `max_retry_after_seconds`.

> **Telegram reply delivery errors:** when the turn succeeded but sending a reply chunk fails, the error class decides what happens. `TimedOut` and any other `NetworkError` leave delivery uncertain (the chunk may have reached the chat), so `fallback_message` is not sent and the chunk is not retried. `BadRequest` is a clear rejection: `fallback_message` is sent if no chunk was delivered yet. `Forbidden` usually means the user blocked the bot, so it is only logged. `RetryAfter` follows the limit above, and any other error sends `fallback_message` if no chunk was delivered yet. Logs name the error class only. A turn that fails or times out still sends `fallback_message`.
>
> **HTTP Logging with `TelegramChannel`:** Telegram's Bot API embeds the bot token in the request URL path, and `python-telegram-bot` uses `httpx` internally. If your application enables `INFO` or `DEBUG` logging (for example `logging.basicConfig(level=logging.INFO)`), set `logging.getLogger("httpx").setLevel(logging.WARNING)` and `logging.getLogger("httpcore").setLevel(logging.WARNING)` so request URLs and low-level HTTP transport traces are not logged. See [SECURITY.md](SECURITY.md#operational-security-http-dependency-logging) and [Troubleshooting](docs/TROUBLESHOOTING.md#http-dependency-logs-httpx-and-httpcore).

### Interactive Terminal (CLI)

Test and debug multi-agent swarms interactively in your terminal:

```python
from chatflow_agent import Agent, CLIChannel, Runner

agent = Agent(name="TerminalAssistant", instructions="Answer user questions concisely.")
runner = Runner(starting_agent=agent)

channel = CLIChannel(session_id="dev_test")
channel.attach(runner)

if __name__ == "__main__":
    # Supports /reset to clear session memory, and 'exit' / 'quit' / 'salir' or Ctrl+C to quit
    channel.run()
```

---

## Testing your agents

[`chatflow_agent.testing.ScriptedEngine`](src/chatflow_agent/testing.py) replays a fixed script of model turns ([#274](https://github.com/GustavoBaranda/chatflow-agent/issues/274)). Your tests run the real `Runner`, tools, handoffs, and session stores without calling a provider or needing an API key. It needs nothing beyond the core install and does not import a test framework.

```python
import pytest

from chatflow_agent import Agent, Runner
from chatflow_agent.testing import ScriptedEngine, call_tool, handoff_to, reply


@pytest.mark.asyncio
async def test_refund_goes_to_billing() -> None:
    billing = Agent(name="Billing", instructions="Handle refunds.")
    triage = Agent(name="Triage", instructions="Route users.", handoffs=[billing])

    @billing.tool
    def issue_refund(order_id: str) -> str:
        return f"Refund issued for {order_id}."

    engine = ScriptedEngine([
        handoff_to("Billing"),
        call_tool("issue_refund", order_id="A-17"),
        reply("Your refund is on its way."),
    ]).attach(triage, billing)

    runner = Runner(starting_agent=triage)
    response = await runner.run_async("user-1", "I want a refund for order A-17.")

    assert response.active_agent_name == "Billing"
    assert response.tool_calls_executed == ["transfer_to_billing", "issue_refund"]
    assert response.content == "Your refund is on its way."
    assert engine.remaining == 0
```

* **Steps:** `reply(text)` answers; `call_tool(name, **args)` calls one tool; `call_tools(call_tool(...), handoff_to(...))` requests several calls in one model turn; `handoff_to(agent_name, reason=None)` calls the current agent's handoff tool, with its name resolved when the step runs; `fail(exc)` raises `exc` from the engine, for example `ProviderError`; a callable `(agent, history) -> EngineTurnResult` runs your own logic.
* **Attach it to the agents.** `engine.attach(*agents)` sets the engine on each agent. An engine attached to an agent wins over its `provider` and `base_url` and over `Runner(engine=...)`, so no request reaches a provider. Passing the engine only to `Runner(engine=...)` is not enough when an agent sets `provider` or `base_url`.
* **Assertions:** `engine.calls` records each call's agent name and a copy of the history it received. `engine.remaining` counts unused steps. A call after the last step raises `ScriptExhaustedError`, an `AssertionError`, and the turn rolls back.
* **Real tools.** Scripted tool calls run your tools, including argument validation. Their side effects are real, so replace external services in the tool itself.
* **Order.** Steps are consumed in call order across every agent and session that shares the engine. For concurrent turns of different sessions, use one engine per session.

---

## Usage Examples

Ready-to-run reference scripts are available in the [`examples/`](examples/) directory:

* **[`examples/whatsapp_persistent_bot.py`](examples/whatsapp_persistent_bot.py):** Meta Cloud API WhatsApp bot with SQLite persistence, per-session concurrency locks, and a 3-agent handoff hierarchy.
* **[`examples/whatsapp_service.py`](examples/whatsapp_service.py):** Minimal WhatsApp Business Cloud API webhook starter with custom tools and specialist handoffs.
* **[`examples/telegram_persistent_bot.py`](examples/telegram_persistent_bot.py):** Telegram bot with SQLite state persistence across polling restarts.
* **[`examples/telegram_triage.py`](examples/telegram_triage.py):** Multi-agent Telegram triage bot with order lookup and technical support tools.
* **[`examples/webhook_api_service.py`](examples/webhook_api_service.py):** Custom Starlette example application exposing `/api/chat`, `/api/sessions/{session_id}`, and `/health` with SQLite persistence; it is not a built-in webhook channel (local demo, no authentication — not production-ready).
* **[`examples/local_gemma_cli.py`](examples/local_gemma_cli.py):** 100% offline CLI assistant powered by Google Gemma 2 via Ollama with persistent SQLite sessions.
* **[`examples/multi_provider_swarm.py`](examples/multi_provider_swarm.py):** Multi-provider swarm wiring Gemini, local Gemma, Grok, and Claude into one handoff graph, running a short credential-gated demo conversation.
* **[`examples/cli_multiagent.py`](examples/cli_multiagent.py):** Interactive CLI swarm demonstrating autonomous handoffs between a receptionist, technical support, and billing agent.

---

## Technical Documentation

* **[Architecture Guide](docs/ARCHITECTURE.md):** Deep dive into the internal execution loop, message schemas, engine adapters, and session persistence. [Scope and limits](docs/ARCHITECTURE.md#scope-and-limits) states the current guarantees.
* **[Migration Guide (0.4.x → 0.5.x)](docs/MIGRATION_0.5.md):** Breaking changes in `0.5.0` and how to update your code. Later `0.5.x` changes are in the changelog.
* **[Older migration guide (0.3.4 → 0.4.0)](docs/MIGRATION_0.4.md):** Only if you are upgrading from `0.3.x`.
* **[Troubleshooting](docs/TROUBLESHOOTING.md):** Common errors and how to fix them (API keys, upgrades from earlier versions, optional extras, WhatsApp signatures, timeouts, SQLite locks).
* **[Changelog](CHANGELOG.md):** Release history, new features, security advisories, and breaking changes.
* **[Security Policy](SECURITY.md):** Supported versions and vulnerability reporting instructions.
* **[Code of Conduct](CODE_OF_CONDUCT.md):** Community standards and expectations.
* **[Guía en Español](README.es.md):** Complete Spanish documentation (`README.es.md`).

---

<a id="contributing"></a>
## 🤝 Contributing

Contributions are welcome! Whether you are fixing a bug, improving documentation, adding tests, or proposing new channel connectors, your help is appreciated.

If you would like to help improve `chatflow-agent`, check out our open issues:

* 🟢 **[Good First Issues](https://github.com/GustavoBaranda/chatflow-agent/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)** — Well-scoped tasks ideal for first-time contributors.
* 🟡 **[Help Wanted](https://github.com/GustavoBaranda/chatflow-agent/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22)** — Intermediate and advanced tasks looking for assistance.
* 📋 **[All Open Issues](https://github.com/GustavoBaranda/chatflow-agent/issues)** — Browse all open bug reports, enhancements, and contribution opportunities.

Have a question, an idea, or a project to show? Use [Q&A](https://github.com/GustavoBaranda/chatflow-agent/discussions/categories/q-a), [Ideas](https://github.com/GustavoBaranda/chatflow-agent/discussions/categories/ideas), or [Show and tell](https://github.com/GustavoBaranda/chatflow-agent/discussions/categories/show-and-tell) in GitHub Discussions.

Please read our **[Contributing Guide](CONTRIBUTING.md)** before submitting a Pull Request for setup instructions, code style (`ruff`, `mypy --strict`), and test requirements (`pytest`).

---

<a id="support-the-project"></a>
## 💖 Support the Project

If you find `chatflow-agent` useful for your projects or organization, consider supporting its ongoing open-source development through **[GitHub Sponsors](https://github.com/sponsors/GustavoBaranda)**.

Sponsorship helps maintain the project, improve documentation, expand test coverage, enhance reliability across messaging channels, and support continued feature development.

Sponsorship is completely voluntary and does not affect access to any features, releases, or documentation of the open-source project.

---

## License

Distributed under the **[MIT License](LICENSE)**.

Created and maintained by **[Gustavo Baranda](https://github.com/GustavoBaranda)**, with contributions from the [community](#our-contributors).
