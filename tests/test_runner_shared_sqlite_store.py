"""A second Runner sharing a SQLiteSessionStore must not change the first Runner's agents."""

import logging
from pathlib import Path

import pytest

from chatflow_agent.core.agent import Agent
from chatflow_agent.core.memory import SQLiteSessionStore
from chatflow_agent.core.runner import Runner
from chatflow_agent.testing import ScriptedEngine, call_tool, reply
from chatflow_agent.types import Handoff


def _triage_graph() -> tuple[Agent, Agent]:
    billing = Agent(name="Billing", instructions="Handle billing.")
    triage = Agent(name="Triage", instructions="Route users.", handoffs=[billing])

    @triage.tool
    def escalate_to_billing() -> Handoff:
        return Handoff(target_agent_name="Billing")

    return triage, billing


@pytest.mark.parametrize("db_name", ["shared.db", ":memory:"])
def test_second_runner_keeps_first_runner_active_agent(tmp_path: Path, db_name: str) -> None:
    db_path = ":memory:" if db_name == ":memory:" else str(tmp_path / db_name)
    store = SQLiteSessionStore(db_path=db_path)

    triage, billing = _triage_graph()
    runner_a = Runner(
        starting_agent=triage,
        session_store=store,
        engine=ScriptedEngine(
            [
                call_tool("escalate_to_billing"),
                reply("Billing here."),
                reply("Still billing."),
            ]
        ),
    )
    runner_a.run(session_id="shared_sid", user_message="Need billing")
    session = runner_a.get_session("shared_sid")
    assert session is not None
    assert session.active_agent is billing

    # A second runner with a different graph registers on the same store afterwards.
    sales = Agent(name="Sales", instructions="Sell.")
    Runner(starting_agent=sales, session_store=store, engine=ScriptedEngine([]))

    session = runner_a.get_session("shared_sid")
    assert session is not None
    assert session.active_agent is billing, "runner A lost its active agent"

    # The next turn on runner A also keeps Billing as the active agent.
    runner_a.run(session_id="shared_sid", user_message="Still billing?")
    session = runner_a.get_session("shared_sid")
    assert session is not None
    assert session.active_agent is billing, "runner A lost its active agent after a turn"
    store.close()


def test_reopened_file_store_resolves_agents_per_runner(tmp_path: Path) -> None:
    db_path = str(tmp_path / "reopen.db")
    store = SQLiteSessionStore(db_path=db_path)
    triage, billing = _triage_graph()
    runner_a = Runner(
        starting_agent=triage,
        session_store=store,
        engine=ScriptedEngine([call_tool("escalate_to_billing"), reply("Billing here.")]),
    )
    runner_a.run(session_id="shared_sid", user_message="Need billing")
    store.close()

    reopened = SQLiteSessionStore(db_path=db_path)
    sales = Agent(name="Sales", instructions="Sell.")
    Runner(starting_agent=sales, session_store=reopened, engine=ScriptedEngine([]))
    triage2, billing2 = _triage_graph()
    runner_b = Runner(starting_agent=triage2, session_store=reopened, engine=ScriptedEngine([]))

    session = runner_b.get_session("shared_sid")
    assert session is not None
    assert session.active_agent is billing2
    reopened.close()


def test_unresolvable_stored_agent_logs_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = SQLiteSessionStore(db_path=str(tmp_path / "warn.db"))
    triage, _billing = _triage_graph()
    runner_a = Runner(
        starting_agent=triage,
        session_store=store,
        engine=ScriptedEngine([call_tool("escalate_to_billing"), reply("Billing here.")]),
    )
    runner_a.run(session_id="5491123456789", user_message="Need billing")

    stranger = Agent(name="Triage", instructions="Route users.")
    runner_c = Runner(starting_agent=stranger, session_store=store, engine=ScriptedEngine([]))
    with caplog.at_level(logging.WARNING):
        session = runner_c.get_session("5491123456789")
    assert session is not None
    assert session.active_agent.name == "Billing"
    assert any("not in the runner's agent graph" in r.getMessage() for r in caplog.records)
    assert not any("5491123456789" in r.getMessage() for r in caplog.records)
    store.close()


def test_warning_names_the_agent_that_is_used(caplog: pytest.LogCaptureFixture) -> None:
    default = Agent(name="Triage", instructions="Route users.")
    graph = {"Triage": default}
    with SQLiteSessionStore(":memory:") as store:
        store.get_or_create("sid", Agent(name="Billing", instructions="Handle billing."))

        with caplog.at_level(logging.WARNING):
            loaded = store.get("sid", agent_resolver=graph.get)
        assert loaded is not None
        assert (loaded.active_agent.name, loaded.active_agent.instructions) == ("Billing", "")
        assert [r.getMessage().split("; ")[1] for r in caplog.records] == [
            "using a placeholder agent with that name."
        ]

        caplog.clear()
        with caplog.at_level(logging.WARNING):
            created = store.get_or_create("sid", default, agent_resolver=graph.get)
            assert created.active_agent is default
            created.refresh()
        assert created.active_agent is default
        assert [r.getMessage().split("; ")[1] for r in caplog.records] == [
            "using the default agent."
        ] * 2
