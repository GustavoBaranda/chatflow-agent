"""Messages from different senders in one webhook delivery run concurrently (#298).

Turns are held on asyncio.Event gates released by the test, so the order is proven without
sleeps. ``httpx.ASGITransport`` returns the response only once the request's background work
has ended, so each delivery is posted from its own task.
"""

import asyncio
import inspect
import logging
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from chatflow_agent.channels.whatsapp import WhatsAppChannel
from chatflow_agent.core.agent import Agent
from chatflow_agent.core.engines import BaseEngine
from chatflow_agent.core.engines.base import EngineTurnResult
from chatflow_agent.core.memory import BaseSessionStore, SessionStore, SQLiteSessionStore
from chatflow_agent.core.runner import Runner
from chatflow_agent.types import Message, Role

SAFETY = 10.0
FALLBACK = "fallback-reply"
A, B, C = "5491100000001", "5491100000002", "5491100000003"


class HeldEngine(BaseEngine):
    """Replies ``re:<text>``; a text in ``gates`` waits, a text in ``errors`` raises."""

    def __init__(self) -> None:
        self.gates: dict[str, asyncio.Event] = {}
        self.errors: dict[str, BaseException] = {}
        self.started: dict[str, asyncio.Event] = {}
        self.events: list[str] = []
        self.active = 0
        self.max_active = 0

    def hold(self, *texts: str) -> None:
        self.gates.update({text: asyncio.Event() for text in texts})

    async def wait_started(self, text: str) -> None:
        await asyncio.wait_for(self.started.setdefault(text, asyncio.Event()).wait(), SAFETY)

    async def generate_turn_async(self, agent: Agent, history: list[Message]) -> EngineTurnResult:
        text = next(m.content for m in reversed(history) if m.role == Role.USER) or ""
        self.events.append(f"start {text}")
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.started.setdefault(text, asyncio.Event()).set()
        try:
            if text in self.gates:
                await self.gates[text].wait()
            if text in self.errors:
                raise self.errors[text]
            self.events.append(f"end {text}")
            return EngineTurnResult(text=f"re:{text}")
        except asyncio.CancelledError:
            self.events.append(f"cancelled {text}")
            raise
        finally:
            self.active -= 1


class Bot:
    def __init__(self, store: BaseSessionStore, **settings: Any) -> None:
        self.store = store
        self.engine = HeldEngine()
        self.sent: list[tuple[str, str]] = []
        self.channel = WhatsAppChannel(
            verify_token="tok",
            access_token="test-token",
            phone_number_id="12345",
            verify_signature=False,
            fallback_message=FALLBACK,
            **settings,
        )
        agent = Agent(name="Bot", instructions="Test")
        self.channel.attach(Runner(agent, session_store=store, engine=self.engine))

        async def capture(to_phone: str, text: str) -> None:
            self.sent.append((to_phone, text))

        self.channel._send_outbound_whatsapp = capture  # type: ignore[method-assign]

    def replies(self, phone: str) -> list[str]:
        return [text for to_phone, text in self.sent if to_phone == phone]

    @asynccontextmanager
    async def delivery(self, *messages: tuple[str, str]) -> AsyncIterator["asyncio.Task[Any]"]:
        """Post one delivery of ``(sender, text)``; the task ends with its background work."""
        payload = {
            "object": "whatsapp_business_account",
            "entry": [{"changes": [{"value": {"messages": [
                {"id": f"wamid.{text}", "from": phone, "type": "text", "text": {"body": text}}
                for phone, text in messages
            ]}}]}],
        }
        transport = httpx.ASGITransport(app=self.channel.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            task = asyncio.create_task(client.post("/webhook", json=payload))
            try:
                yield task
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


@pytest.fixture(params=["sqlite_file", "sqlite_memory", "memory"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[BaseSessionStore]:
    if request.param == "memory":
        yield SessionStore()
        return
    path = tmp_path / "wa.db" if request.param == "sqlite_file" else ":memory:"
    with SQLiteSessionStore(path) as sqlite_store:
        yield sqlite_store


def history(store: BaseSessionStore, phone: str) -> list[str | None]:
    session = store.get(phone)
    return [] if session is None else [m.content for m in session.history]


@pytest.mark.asyncio
async def test_a_blocked_sender_does_not_delay_another_one(store: BaseSessionStore) -> None:
    bot = Bot(store)
    bot.engine.hold("a1", "b2")
    async with bot.delivery((A, "a1"), (B, "b1"), (B, "b2")) as post:
        await bot.engine.wait_started("b2")  # b1 finished and b2 started behind it
        assert bot.replies(B) == ["re:b1"]
        assert bot.replies(A) == []
        bot.engine.gates["b2"].set()
        bot.engine.gates["a1"].set()
        response = await asyncio.wait_for(post, SAFETY)
    assert response.json()["messages_queued"] == 3
    assert history(store, A) == ["a1", "re:a1"]
    assert history(store, B) == ["b1", "re:b1", "b2", "re:b2"]


@pytest.mark.asyncio
async def test_interleaved_messages_of_one_sender_keep_their_order(store: BaseSessionStore) -> None:
    bot = Bot(store)
    bot.engine.hold("a1")
    async with bot.delivery((A, "a1"), (B, "b1"), (A, "a2"), (B, "b2"), (A, "a3")) as post:
        await bot.engine.wait_started("b2")
        assert not [event for event in bot.engine.events if event in ("start a2", "start a3")]
        bot.engine.gates["a1"].set()
        await asyncio.wait_for(post, SAFETY)
    of_a = [event for event in bot.engine.events if " a" in event]
    assert of_a == ["start a1", "end a1", "start a2", "end a2", "start a3", "end a3"]
    assert bot.replies(A) == ["re:a1", "re:a2", "re:a3"]
    assert bot.replies(B) == ["re:b1", "re:b2"]


@pytest.mark.asyncio
async def test_at_most_max_concurrent_senders_run_at_once() -> None:
    bot = Bot(SessionStore(), max_concurrent_senders=2)
    bot.engine.hold("a1", "b1")
    async with bot.delivery((A, "a1"), (B, "b1"), (C, "c1")) as post:
        await bot.engine.wait_started("a1")
        await bot.engine.wait_started("b1")
        for _ in range(20):  # let the loop run: c1 would start here without the limit
            await asyncio.sleep(0)
        assert "start c1" not in bot.engine.events
        bot.engine.gates["b1"].set()
        await bot.engine.wait_started("c1")  # takes the free place while a1 is still blocked
        bot.engine.gates["a1"].set()
        await asyncio.wait_for(post, SAFETY)
    assert bot.engine.max_active == 2
    assert bot.replies(C) == ["re:c1"]


@pytest.mark.asyncio
async def test_a_limit_of_one_processes_one_sender_after_another() -> None:
    bot = Bot(SessionStore(), max_concurrent_senders=1)
    async with bot.delivery((A, "a1"), (B, "b1"), (A, "a2")) as post:
        await asyncio.wait_for(post, SAFETY)
    assert bot.engine.events == [
        "start a1", "end a1", "start a2", "end a2", "start b1", "end b1",
    ]


@pytest.mark.asyncio
async def test_waiting_for_a_place_does_not_consume_the_queue_timeout() -> None:
    bot = Bot(SessionStore(), max_concurrent_senders=1, queue_timeout_seconds=0.05)
    bot.engine.hold("a1")
    async with bot.delivery((A, "a1"), (B, "b1")) as post:
        await bot.engine.wait_started("a1")
        await asyncio.sleep(0.2)  # a lower bound: longer than B's whole queue limit
        bot.engine.gates["a1"].set()
        await asyncio.wait_for(post, SAFETY)
    assert bot.replies(B) == ["re:b1"]


@pytest.mark.asyncio
async def test_an_error_or_timeout_of_one_sender_does_not_affect_the_others(
    store: BaseSessionStore, caplog: pytest.LogCaptureFixture
) -> None:
    bot = Bot(store, llm_timeout_seconds=2.0)
    bot.engine.hold("a1")
    bot.engine.errors["b1"] = RuntimeError(f"provider failed for {B}")
    with caplog.at_level(logging.INFO):
        async with bot.delivery((A, "a1"), (B, "b1"), (C, "c1"), (B, "b2")) as post:
            await bot.engine.wait_started("b2")  # the sender's next message still runs
            await asyncio.wait_for(post, SAFETY)  # a1 is never released: its turn times out
    assert bot.replies(A) == [FALLBACK]
    assert bot.replies(B) == [FALLBACK, "re:b2"]
    assert bot.replies(C) == ["re:c1"]
    assert history(store, A) == []
    assert "Turn timed out" in caplog.text
    assert not [phone for phone in (A, B, C) if phone in caplog.text]


@pytest.mark.asyncio
async def test_a_turn_that_raises_cancelled_error_does_not_stop_the_other_senders() -> None:
    bot = Bot(SessionStore())
    bot.engine.errors["a1"] = asyncio.CancelledError()
    bot.engine.hold("b1")
    async with bot.delivery((A, "a1"), (B, "b1")) as post:
        await bot.engine.wait_started("b1")
        for _ in range(20):
            await asyncio.sleep(0)
        assert "cancelled a1" in bot.engine.events
        assert not post.done(), "the delivery still waits for the other sender"
        bot.engine.gates["b1"].set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(post, SAFETY)
    assert bot.replies(B) == ["re:b1"]


@pytest.mark.asyncio
async def test_the_request_waits_for_every_sender_and_cancelling_it_cancels_them_all(
    store: BaseSessionStore,
) -> None:
    """uvicorn's graceful shutdown waits for the request task, so no sender may outlive it."""
    bot = Bot(store)
    bot.engine.hold("a1", "b1")
    before = asyncio.all_tasks()
    async with bot.delivery((A, "a1"), (B, "b1"), (C, "c1")) as post:
        await bot.engine.wait_started("a1")
        await bot.engine.wait_started("b1")
        assert not post.done()
        post.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(post, SAFETY)
    assert {"cancelled a1", "cancelled b1"} <= set(bot.engine.events)
    assert asyncio.all_tasks() == before
    assert history(store, A) == history(store, B) == []


@pytest.mark.asyncio
async def test_a_failed_dedup_write_still_runs_the_accepted_senders_concurrently() -> None:
    class FailsOnC(SessionStore):
        def record_processed_message(self, message_id: str) -> bool:
            if message_id == "wamid.c1":
                raise RuntimeError("store failed")
            return super().record_processed_message(message_id)

    bot = Bot(FailsOnC())
    bot.engine.hold("a1")
    async with bot.delivery((A, "a1"), (B, "b1"), (C, "c1")) as post:
        await bot.engine.wait_started("b1")
        bot.engine.gates["a1"].set()
        response = await asyncio.wait_for(post, SAFETY)
    assert response.status_code == 500
    assert response.json()["messages_queued"] == 2
    assert sorted(bot.sent) == [(A, "re:a1"), (B, "re:b1")]


@pytest.mark.asyncio
async def test_a_repeated_wamid_in_one_delivery_runs_once(store: BaseSessionStore) -> None:
    bot = Bot(store)
    async with bot.delivery((A, "a1"), (B, "b1"), (A, "a1")) as post:
        response = await asyncio.wait_for(post, SAFETY)
    assert response.json()["messages_queued"] == 2
    assert bot.replies(A) == ["re:a1"]


def test_max_concurrent_senders_is_keyword_only_and_defaults_to_ten() -> None:
    parameter = inspect.signature(WhatsAppChannel).parameters["max_concurrent_senders"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default == 10
    assert WhatsAppChannel("tok", verify_signature=False).max_concurrent_senders == 10
