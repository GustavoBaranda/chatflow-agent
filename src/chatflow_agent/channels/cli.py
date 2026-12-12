"""Interactive Command-Line Interface (CLI) channel for chatflow-agent."""

import asyncio
import math
import numbers
import sys
from typing import Any

from chatflow_agent.channels.base import BaseChannel
from chatflow_agent.exceptions import ConfigurationError
from chatflow_agent.types import AgentResponse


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
        "CLIChannel 'turn_timeout' must be a finite number of seconds > 0 "
        f"or None (not a bool), got invalid {type(value).__name__} value."
    )


class CLIChannel(BaseChannel):
    """Terminal-based interactive channel for real-time multi-agent testing and debugging.

    ``turn_timeout`` (keyword-only, default ``None``) bounds each turn this channel
    dispatches, from ``run()`` and from ``send_message()``. It is forwarded to
    ``Runner.run()``; on expiry the runner rolls the session back and raises
    ``TimeoutError``. ``run()`` prints that error and reads the next line. ``None``
    sets no limit. A synchronous (``def``) tool that has already started keeps
    running in its worker thread, and ``Runner.run()`` waits for it before returning
    (on Python 3.12+ asyncio stops that wait after 300 seconds).
    """

    def __init__(
        self,
        session_id: str = "cli_user",
        prompt_prefix: str = "\nYou: ",
        *,
        turn_timeout: float | None = None,
    ) -> None:
        super().__init__()
        self.session_id = session_id
        self.prompt_prefix = prompt_prefix
        self.turn_timeout: float | None = _validate_turn_timeout(turn_timeout)

    def _dispatch_turn(self, text: str) -> AgentResponse:
        """Dispatch one message, forwarding ``turn_timeout`` only when it is set.

        Without a timeout the call is the same as before ``turn_timeout`` existed, so
        a ``dispatch()`` override with the older signature keeps working.
        """
        if self.turn_timeout is None:
            return self.dispatch(self.session_id, text)
        return self.dispatch(self.session_id, text, turn_timeout=self.turn_timeout)

    def send_message(self, text: str) -> AgentResponse:
        """Convenience method to dispatch a single message synchronously."""
        return self._dispatch_turn(text)

    def run(self, **kwargs: Any) -> None:
        """Start an interactive terminal conversation session."""
        runner = self._ensure_runner_attached()

        print("=" * 65)
        print(f"ChatFlow CLI Session Started [Starting: {runner.starting_agent.name}]")
        print("Type 'exit', 'quit' or 'salir' to end the session.")
        print("Type '/reset' to clear the conversation memory.")
        print("=" * 65)

        while True:
            try:
                user_input = input(self.prompt_prefix).strip()
            except (KeyboardInterrupt, EOFError):
                print("\n\nSession ended by user.")
                break

            if not user_input:
                continue

            if user_input.lower() in ("exit", "quit", "salir"):
                print("\nGoodbye!")
                break

            if user_input.lower() == "/reset":
                # Clear the current session's memory without dispatching to the agent.
                runner.reset_session(self.session_id)
                print("Conversation memory has been reset.")
                continue

            # Dispatch to runner
            try:
                response = self._dispatch_turn(user_input)
                # Show handoff indicator if a transfer occurred
                if response.handoff:
                    print(f"[Transferred to {response.handoff.target_agent_name}]")
                    if response.handoff.reason:
                        print(f"   Reason: {response.handoff.reason}")

                # Print final text response
                print(f"\n[{response.active_agent_name}]: {response.content}")

            except asyncio.TimeoutError as err:
                # asyncio.TimeoutError is the built-in TimeoutError on Python 3.11+, but a
                # separate class on 3.10, where Runner raises the asyncio one.
                if self.turn_timeout is None:
                    print(f"\nError during processing: {err}", file=sys.stderr)
                else:
                    print(
                        f"\nTurn timed out after {self.turn_timeout}s (turn_timeout); "
                        "the conversation was rolled back.",
                        file=sys.stderr,
                    )
            except Exception as err:
                print(f"\nError during processing: {err}", file=sys.stderr)
