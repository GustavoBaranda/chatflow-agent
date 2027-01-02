"""Static type checks for ``Agent(..., *, handoff_description=None)`` (#321).

Checked in CI with ``python -m mypy --strict tests/type_checks``; pytest does
not collect this module. ``handoff_description`` must be keyword-only, accept
``str | None``, and keep the attribute typed as ``str | None``.
"""

from chatflow_agent import Agent

with_desc = Agent(name="Billing", instructions="x", handoff_description="Handles billing.")
with_none = Agent(name="Billing", instructions="x", handoff_description=None)
with_default = Agent(name="Billing", instructions="x")

desc_attr: str | None = with_desc.handoff_description

invalid_type = Agent(name="Billing", instructions="x", handoff_description=123)  # type: ignore[arg-type]
invalid_pos = Agent("Billing", "x", None, None, None, None, None, None, None, "desc")  # type: ignore[call-arg]
if with_desc.handoff_description is not None:
    invalid_attr: int = with_desc.handoff_description  # type: ignore[assignment]
