"""Exception hierarchy for chatflow-agent."""


class ChatFlowError(Exception):
    """Base exception for all chatflow-agent errors."""


class ConfigurationError(ChatFlowError, ValueError):
    """Raised when an invalid configuration is provided for an agent, engine, provider, or endpoint.

    Subclasses ``ValueError`` for compatibility with code catching standard configuration errors.
    """


class MaxIterationsError(ChatFlowError):
    """Raised when a turn reaches its tool iteration limit without a final reply."""

    def __init__(
        self, agent_name: str, max_tool_iterations: int, tool_calls_executed: list[str]
    ) -> None:
        super().__init__(
            f"Tool iteration limit ({max_tool_iterations}) reached by agent '{agent_name}'."
        )
        self.agent_name = agent_name
        self.max_tool_iterations = max_tool_iterations
        self.tool_calls_executed = list(tool_calls_executed)


class DependencyError(ChatFlowError):
    """Raised when an optional channel or feature requires an uninstalled package."""

    def __init__(
        self, feature: str, extra_package: str, install_command: str | None = None
    ) -> None:
        cmd = install_command or f'pip install "chatflow-agent[{extra_package}]"'
        message = (
            f"The feature '{feature}' requires optional dependencies from '{extra_package}'. "
            f"Please install them using: {cmd}"
        )
        super().__init__(message)
        self.feature = feature
        self.extra_package = extra_package


class ToolExecutionError(ChatFlowError):
    """Raised when a registered tool fails during execution."""

    def __init__(self, tool_name: str, original_error: Exception) -> None:
        message = f"Error executing tool '{tool_name}': {original_error}"
        super().__init__(message)
        self.tool_name = tool_name
        self.original_error = original_error


class ToolArgumentValidationError(ToolExecutionError):
    """Raised when tool arguments provided by a model fail schema validation.

    Enforces a sanitized error contract: raw Pydantic ``ValidationError`` instances
    and sensitive inputs are never retained in ``original_error``, string representations,
    or exception tracebacks. ``self.original_error`` always holds a sanitized
    ``ValueError(message)``.
    """

    def __init__(
        self, tool_name: str, message: str, original_error: Exception | None = None
    ) -> None:
        clean_error = ValueError(message)
        super().__init__(tool_name=tool_name, original_error=clean_error)
        self.message = message
        self.__cause__ = None
        self.__context__ = None
        self.__suppress_context__ = True


class ToolSchemaError(ChatFlowError):
    """Raised when a tool's parameter annotation cannot be expressed as a valid schema."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


class AgentHandoffError(ChatFlowError):
    """Raised when an agent transfer/handoff fails or references an invalid target."""


class ProviderError(ChatFlowError):
    """Raised when communication with the LLM provider fails."""


class CrossLoopTurnError(ChatFlowError, RuntimeError):
    """Raised when a session is already in use on a different event loop.

    ``asyncio.Lock`` cannot be shared across loops. Waiting on ``SessionStore``'s lock from
    a second loop can hang, so the call fails immediately. Subclasses ``RuntimeError`` for
    compatibility with code that catches broad runtime failures.
    """


class ReentrantTurnError(ChatFlowError, RuntimeError):
    """Raised when code running inside a turn starts another turn of the same session.

    Subclasses ``RuntimeError`` for compatibility with code that caught the previous error.
    """


class SessionDeletedError(ChatFlowError):
    """Raised when a turn tries to store a message in a session that was deleted meanwhile."""


class SessionStorageError(ChatFlowError):
    """Raised by ``SQLiteSessionStore`` when a SQLite operation fails.

    Examples: the database stays locked past the busy timeout, or its file is corrupted.
    The error raised is also an instance of the ``sqlite3`` class of the original failure
    (such as ``sqlite3.OperationalError``), so handlers for either one catch it. The
    original error is its ``__cause__``.
    """


class MessageDedupNotSupportedError(ChatFlowError):
    """Raised when a store is asked to deduplicate a message id it does not record.

    ``BaseSessionStore`` does not accept ids. A custom store implements deduplication
    by overriding ``is_message_processed`` and ``record_processed_message`` and setting
    ``supports_message_dedup = True``. Setting the flag without those overrides still
    raises. Leaving the flag ``False`` is the explicit opt-out: callers such as
    ``WhatsAppChannel`` fail closed instead of treating every id as new.
    """


class JsonCodecError(ChatFlowError):
    """Raised when a value cannot be prepared for JSON encoding."""

    def __init__(self, what: str) -> None:
        super().__init__(
            f"{what} is not JSON-serializable and could not be coerced. "
            "Use JSON-native types with finite numbers, or datetime/date/time "
            "(encoded as ISO-8601)."
        )
        self.what = what
