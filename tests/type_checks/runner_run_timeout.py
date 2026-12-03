"""Static type checks for ``Runner.run(..., *, turn_timeout=None)`` (#238).

Checked in CI with ``python -m mypy --strict tests/type_checks``. The function
is not called: importing this module must not start a turn. The parameter is
keyword-only, defaults to ``None``, and accepts a positive ``float``.
"""

from chatflow_agent import Runner


def accepts_the_public_signature(runner: Runner) -> None:
    runner.run("s", "hello")
    runner.run("s", "hello", {"channel": "cli"})
    runner.run("s", "hello", turn_timeout=None)
    runner.run("s", "hello", metadata={"user": "example_user"}, turn_timeout=1.0)
