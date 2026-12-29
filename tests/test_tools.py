"""Tests for chatflow-agent tool introspection and execution engine."""

import functools
import logging
import typing
from collections.abc import Callable, Mapping, Sequence
from typing import Annotated, Any, Optional

import pytest

from chatflow_agent.core.tools import (
    Tool,
    _python_type_to_gemini_type,
    _python_type_to_schema,
    tool,
)
from chatflow_agent.exceptions import ToolExecutionError, ToolSchemaError


def sample_function(query: str, limit: int = 10, verbose: bool = False) -> dict:
    """Search for relevant documents in database.

    Args:
        query: Search term.
        limit: Max results to return.
        verbose: Include debug metrics.
    """
    return {"query": query, "count": limit, "verbose": verbose}


async def async_sample_function(order_id: str, tags: list[str]) -> str:
    """Async process an order with specified tags."""
    return f"Order {order_id} tagged with {len(tags)} tags"


def error_function() -> None:
    """Function that fails intentionally."""
    raise ValueError("Something went wrong inside the tool")


def test_tool_introspection_parameters() -> None:
    t = Tool(sample_function)
    assert t.name == "sample_function"
    assert "Search for relevant documents" in t.description
    assert t.is_async is False

    decl = t.to_gemini_declaration()
    assert decl["name"] == "sample_function"
    params = decl["parameters"]
    assert params["type"] == "OBJECT"
    assert "query" in params["required"]
    assert "limit" not in params["required"]
    assert "verbose" not in params["required"]
    assert params["properties"]["query"]["type"] == "STRING"
    assert params["properties"]["limit"]["type"] == "INTEGER"
    assert params["properties"]["limit"]["default"] == 10
    assert params["properties"]["verbose"]["type"] == "BOOLEAN"
    assert params["properties"]["verbose"]["default"] is False


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (Optional[int], "INTEGER"),  # noqa: UP045 - preserve legacy Optional coverage
        (int | None, "INTEGER"),
        (float | None, "NUMBER"),
        (bool | None, "BOOLEAN"),
        (list[str] | None, "ARRAY"),
    ],
)
def test_pep604_union_type_introspection(annotation: object, expected: str) -> None:
    assert _python_type_to_gemini_type(annotation) == expected


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (list, "ARRAY"),
        (list[str], "ARRAY"),
        (dict, "OBJECT"),
        (dict[str, int], "OBJECT"),
        (tuple, "ARRAY"),
        (tuple[int, str], "ARRAY"),
        (tuple[int, ...], "ARRAY"),
        (set, "ARRAY"),
        (set[str], "ARRAY"),
        (frozenset, "ARRAY"),
        (frozenset[str], "ARRAY"),
        (Sequence, "ARRAY"),
        (Sequence[str], "ARRAY"),
        (Mapping, "OBJECT"),
        (Mapping[str, int], "OBJECT"),
        (typing.Tuple, "ARRAY"),  # noqa: UP006 - preserve legacy alias coverage
        (typing.Tuple[int, ...], "ARRAY"),  # noqa: UP006 - preserve legacy alias coverage
        (typing.Set, "ARRAY"),  # noqa: UP006 - preserve legacy alias coverage
        (typing.Set[str], "ARRAY"),  # noqa: UP006 - preserve legacy alias coverage
        (typing.FrozenSet, "ARRAY"),  # noqa: UP006 - preserve legacy alias coverage
        (typing.FrozenSet[str], "ARRAY"),  # noqa: UP006 - preserve legacy alias coverage
        (typing.Sequence, "ARRAY"),
        (typing.Sequence[str], "ARRAY"),
        (typing.Mapping, "OBJECT"),
        (typing.Mapping[str, int], "OBJECT"),
        (tuple[int, ...] | None, "ARRAY"),
        (set[str] | None, "ARRAY"),
        (frozenset[str] | None, "ARRAY"),
        (Sequence[str] | None, "ARRAY"),
        (Mapping[str, int] | None, "OBJECT"),
        (Optional[Sequence[str]], "ARRAY"),  # noqa: UP045 - preserve legacy Optional coverage
        (Optional[Mapping[str, int]], "OBJECT"),  # noqa: UP045 - preserve legacy Optional coverage
        (Optional[frozenset[str]], "ARRAY"),  # noqa: UP045 - preserve legacy Optional coverage
        (str, "STRING"),
        (bytes, "STRING"),
        (typing.Any, "STRING"),
    ],
)
def test_container_type_introspection(annotation: object, expected: str) -> None:
    assert _python_type_to_gemini_type(annotation) == expected


def test_tool_container_parameters_schema() -> None:
    def search(
        coordinates: tuple[float, float],
        tags: set[str],
        excluded_tags: frozenset[str],
        queries: Sequence[str],
        filters: Mapping[str, int] | None = None,
    ) -> None:
        pass

    schema = Tool(search).to_gemini_declaration()["parameters"]
    assert schema["properties"] == {
        "coordinates": {"type": "ARRAY", "items": {"type": "NUMBER"}},
        "tags": {"type": "ARRAY", "items": {"type": "STRING"}},
        "excluded_tags": {"type": "ARRAY", "items": {"type": "STRING"}},
        "queries": {"type": "ARRAY", "items": {"type": "STRING"}},
        "filters": {"type": "OBJECT", "default": None, "nullable": True},
    }
    assert schema["required"] == ["coordinates", "tags", "excluded_tags", "queries"]


def _array_of(items: dict[str, object]) -> dict[str, object]:
    return {"type": "ARRAY", "items": items}


STRING_ITEMS = {"type": "STRING"}


def _nullable_array_of(items: dict[str, object]) -> dict[str, object]:
    return {"type": "ARRAY", "items": items, "nullable": True}


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        # Typed collections
        (list[str], _array_of({"type": "STRING"})),
        (set[int], _array_of({"type": "INTEGER"})),
        (frozenset[bool], _array_of({"type": "BOOLEAN"})),
        (Sequence[float], _array_of({"type": "NUMBER"})),
        (typing.List[str], _array_of({"type": "STRING"})),  # noqa: UP006 - legacy alias coverage
        (typing.Sequence[int], _array_of({"type": "INTEGER"})),
        # Nested collections
        (list[list[int]], _array_of(_array_of({"type": "INTEGER"}))),
        (list[list[list[str]]], _array_of(_array_of(_array_of({"type": "STRING"})))),
        (list[set[float]], _array_of(_array_of({"type": "NUMBER"}))),
        (list[tuple[int, ...]], _array_of(_array_of({"type": "INTEGER"}))),
        # Homogeneous and variable-length tuples
        (tuple[int, ...], _array_of({"type": "INTEGER"})),
        (tuple[float, float], _array_of({"type": "NUMBER"})),
        (tuple[str], _array_of({"type": "STRING"})),
        (typing.Tuple[int, ...], _array_of({"type": "INTEGER"})),  # noqa: UP006 - legacy alias
        # Unparameterized collections fall back to STRING items
        (list, _array_of(STRING_ITEMS)),
        (tuple, _array_of(STRING_ITEMS)),
        (set, _array_of(STRING_ITEMS)),
        (frozenset, _array_of(STRING_ITEMS)),
        (Sequence, _array_of(STRING_ITEMS)),
        (typing.List, _array_of(STRING_ITEMS)),  # noqa: UP006 - legacy alias coverage
        (tuple[()], _array_of(STRING_ITEMS)),
        (list[typing.Any], _array_of(STRING_ITEMS)),
        # Annotated and optional collections
        (Annotated[list[str], "tags"], _array_of({"type": "STRING"})),
        (Annotated[list[Annotated[int, "id"]], "ids"], _array_of({"type": "INTEGER"})),
        (list[str] | None, _nullable_array_of({"type": "STRING"})),
        (Optional[list[int]], _nullable_array_of({"type": "INTEGER"})),  # noqa: UP045 - legacy Optional
        (Annotated[list[int] | None, "ids"], _nullable_array_of({"type": "INTEGER"})),
        (list[int | None], _array_of({"type": "INTEGER", "nullable": True})),
        (
            list[str] | set[str] | None,
            {
                "anyOf": [_array_of({"type": "STRING"}), _array_of({"type": "STRING"})],
                "nullable": True,
            },
        ),
        # Elements that are not primitives
        (list[dict[str, int]], _array_of({"type": "OBJECT"})),
        (list[Mapping[str, int]], _array_of({"type": "OBJECT"})),
    ],
)
def test_array_schema_includes_items(annotation: object, expected: dict[str, object]) -> None:
    assert _python_type_to_schema(annotation) == expected
    assert _python_type_to_gemini_type(annotation) == "ARRAY"


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (tuple[int, str], {"type": "ARRAY"}),
        (tuple[int, str, float], {"type": "ARRAY"}),
        (tuple[int, str] | None, {"type": "ARRAY", "nullable": True}),
        (Annotated[tuple[str, int], "pair"], {"type": "ARRAY"}),
    ],
)
def test_heterogeneous_tuple_omits_items_and_warns(
    annotation: object, expected: dict[str, object], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="chatflow_agent.tools"):
        schema = _python_type_to_schema(annotation)

    assert schema == expected
    assert "heterogeneous" in caplog.text


def test_homogeneous_collections_do_not_log_warnings(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="chatflow_agent.tools"):
        _python_type_to_schema(tuple[int, ...])
        _python_type_to_schema(tuple[float, float])
        _python_type_to_schema(list[list[int]])
        _python_type_to_schema(list)

    assert caplog.records == []


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (str, {"type": "STRING"}),
        (int, {"type": "INTEGER"}),
        (float, {"type": "NUMBER"}),
        (bool, {"type": "BOOLEAN"}),
        (dict, {"type": "OBJECT"}),
        (dict[str, list[int]], {"type": "OBJECT"}),
        (Mapping[str, int], {"type": "OBJECT"}),
        (typing.Any, {"type": "STRING"}),
        (int | None, {"type": "INTEGER", "nullable": True}),
    ],
)
def test_non_array_schemas_have_no_items(annotation: object, expected: dict[str, object]) -> None:
    assert _python_type_to_schema(annotation) == expected


def test_tool_array_parameters_include_items_and_keep_defaults() -> None:
    def process(
        tags: list[str],
        matrix: list[list[int]],
        pair: tuple[float, float],
        labels: set[str] | None = None,
        limits: tuple[int, ...] | None = None,
    ) -> None:
        pass

    tool_obj = Tool(process)
    schema = tool_obj.to_gemini_declaration()["parameters"]

    assert schema["properties"] == {
        "tags": {"type": "ARRAY", "items": {"type": "STRING"}},
        "matrix": {"type": "ARRAY", "items": {"type": "ARRAY", "items": {"type": "INTEGER"}}},
        "pair": {"type": "ARRAY", "items": {"type": "NUMBER"}},
        "labels": {"type": "ARRAY", "items": {"type": "STRING"}, "default": None, "nullable": True},
        "limits": {
            "type": "ARRAY",
            "items": {"type": "INTEGER"},
            "default": None,
            "nullable": True,
        },
    }
    assert schema["required"] == ["tags", "matrix", "pair"]


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (Annotated[int, "positive"], "INTEGER"),
        (Annotated[bool, "flag"], "BOOLEAN"),
        (Annotated[str, "name"], "STRING"),
        (Annotated[float, "ratio"], "NUMBER"),
        (Annotated[list[str], "tags"], "ARRAY"),
        (Annotated[dict[str, int], "mapping"], "OBJECT"),
        (Optional[Annotated[int, "positive"]], "INTEGER"),  # noqa: UP045 - preserve legacy Optional coverage
        (Annotated[int, "positive"] | None, "INTEGER"),
        (Annotated[int | None, "positive"], "INTEGER"),
        (Annotated[Annotated[int, "inner"], "outer"], "INTEGER"),
    ],
)
def test_annotated_type_introspection(annotation: object, expected: str) -> None:
    assert _python_type_to_gemini_type(annotation) == expected


def test_tool_annotated_parameters_schema() -> None:
    def annotated(
        count: Annotated[int, "positive"],
        enabled: Annotated[bool, "flag"],
        tags: Annotated[list[str], "tags"],
        limit: Annotated[int, "limit"] | None = None,
        verbose: Annotated[bool, "flag"] = False,
    ) -> None:
        pass

    schema = Tool(annotated).parameters_schema
    assert schema["properties"] == {
        "count": {"type": "INTEGER"},
        "enabled": {"type": "BOOLEAN"},
        "tags": {"type": "ARRAY", "items": {"type": "STRING"}},
        "limit": {"type": "INTEGER", "default": None, "nullable": True},
        "verbose": {"type": "BOOLEAN", "default": False},
    }
    assert schema["required"] == ["count", "enabled", "tags"]


def test_tool_async_introspection() -> None:
    t = Tool(async_sample_function)
    assert t.name == "async_sample_function"
    assert t.is_async is True
    decl = t.to_gemini_declaration()
    assert decl["parameters"]["properties"]["tags"]["type"] == "ARRAY"
    assert "order_id" in decl["parameters"]["required"]
    assert "tags" in decl["parameters"]["required"]


def test_tool_execution_sync() -> None:
    t = Tool(sample_function)
    result = t.execute(query="invoice #42", limit=5)
    assert result == {"query": "invoice #42", "count": 5, "verbose": False}


@pytest.mark.asyncio
async def test_tool_execution_async() -> None:
    t = Tool(async_sample_function)
    result = await t.execute_async(order_id="ORD-101", tags=["urgent", "vip"])
    assert result == "Order ORD-101 tagged with 2 tags"


def test_tool_execution_error_handling() -> None:
    t = Tool(error_function)
    with pytest.raises(ToolExecutionError) as exc_info:
        t.execute()
    assert exc_info.value.tool_name == "error_function"
    assert "Something went wrong" in str(exc_info.value)


def test_tool_decorator_bare() -> None:
    @tool
    def add_numbers(a: int, b: int) -> int:
        """Add two numbers together."""
        return a + b

    assert isinstance(add_numbers, Tool)
    assert add_numbers.name == "add_numbers"
    assert add_numbers.execute(a=3, b=7) == 10


def test_tool_decorator_with_custom_name_and_desc() -> None:
    @tool(name="calc_sum", description="Custom math addition")
    def add_numbers(a: int, b: int) -> int:
        return a + b

    assert isinstance(add_numbers, Tool)
    assert add_numbers.name == "calc_sum"
    assert add_numbers.description == "Custom math addition"
    assert add_numbers.execute(a=10, b=20) == 30


def test_tool_decorator_empty_call_positional_name_and_keyword_func() -> None:
    """``@tool()``, ``@tool("name")`` and ``tool(name_or_func=fn)`` return a Tool (#176)."""

    @tool()
    def multiply(a: int, b: int) -> int:
        """Multiply two numbers."""
        return a * b

    @tool("product")
    def named(a: int, b: int) -> int:
        return a * b

    def subtract(a: int, b: int) -> int:
        return a - b

    by_keyword = tool(name_or_func=subtract)

    assert isinstance(multiply, Tool)
    assert multiply.name == "multiply"
    assert multiply.description == "Multiply two numbers."
    assert multiply.execute(a=3, b=4) == 12
    assert isinstance(named, Tool)
    assert named.name == "product"
    assert named.execute(a=2, b=5) == 10
    assert isinstance(by_keyword, Tool)
    assert by_keyword.name == "subtract"
    assert by_keyword.execute(a=9, b=4) == 5


@pytest.mark.asyncio
async def test_tool_decorator_parameterized_async_tool() -> None:
    """A parameterized decorator on an ``async def`` keeps it async and applies its options."""

    @tool(name="fetch_total", validate_args=False)
    async def fetch(a: int) -> int:
        return a + 1

    assert isinstance(fetch, Tool)
    assert fetch.name == "fetch_total"
    assert fetch.is_async
    assert fetch.validate_args is False
    assert await fetch.execute_async(a=1) == 2


@pytest.mark.asyncio
async def test_async_tool_sync_execute_in_running_loop_raises_clear_error() -> None:
    """Calling execute() on an async tool from an active event loop must raise a clear ToolExecutionError (SEC-09)."""
    t = Tool(async_sample_function)
    with pytest.raises(ToolExecutionError) as exc_info:
        t.execute(order_id="ORD-999", tags=["test"])

    assert exc_info.value.tool_name == "async_sample_function"
    assert "Cannot execute async tool 'async_sample_function' synchronously via execute()" in str(
        exc_info.value
    )
    assert "Use 'await tool.execute_async(**kwargs)' instead." in str(exc_info.value)


def test_async_tool_sync_execute_outside_loop_succeeds() -> None:
    """Calling execute() on an async tool when no event loop is running succeeds via asyncio.run()."""
    t = Tool(async_sample_function)
    result = t.execute(order_id="ORD-100", tags=["sync_context"])
    assert result == "Order ORD-100 tagged with 1 tags"


@pytest.mark.asyncio
async def test_sync_tool_execute_async_succeeds() -> None:
    """Calling execute_async() on a sync tool dispatches to thread and returns successfully."""
    t = Tool(sample_function)
    result = await t.execute_async(query="async_thread_test", limit=3)
    assert result == {"query": "async_thread_test", "count": 3, "verbose": False}


@pytest.mark.parametrize("validate_args", [True, False])
def test_sync_tool_execute_binds_positional_only_arguments(validate_args: bool) -> None:
    def describe(city: str, /, suffix: str = "!") -> str:
        return city + suffix

    wrapped = Tool(describe, validate_args=validate_args)

    assert wrapped.execute(city="Paris") == "Paris!"
    assert wrapped.execute(city="Paris", suffix=".") == "Paris."


@pytest.mark.asyncio
@pytest.mark.parametrize("validate_args", [True, False])
async def test_async_tool_execute_binds_positional_only_arguments(validate_args: bool) -> None:
    async def describe(city: str, /, suffix: str = "!") -> str:
        return city + suffix

    wrapped = Tool(describe, validate_args=validate_args)

    assert await wrapped.execute_async(city="Paris") == "Paris!"
    assert await wrapped.execute_async(city="Paris", suffix=".") == "Paris."


def _keyword_only_wrapper(func: Callable[..., int]) -> Callable[..., int]:
    @functools.wraps(func)
    def wrapper(**kwargs: int) -> int:
        return func(*kwargs.values())

    return wrapper


def _reordered_wrapper(func: Callable[..., int]) -> Callable[..., int]:
    @functools.wraps(func)
    def wrapper(b: int, a: int) -> int:
        return func(a, b)

    return wrapper


def _generic_wrapper(func: Callable[..., int]) -> Callable[..., int]:
    @functools.wraps(func)
    def wrapper(*args: int, **kwargs: int) -> int:
        return func(*args, **kwargs)

    return wrapper


@pytest.mark.asyncio
@pytest.mark.parametrize("validate_args", [True, False])
@pytest.mark.parametrize(
    "decorate", [_keyword_only_wrapper, _reordered_wrapper, _generic_wrapper]
)
async def test_wrapped_positional_only_tool_gets_arguments_its_wrapper_accepts(
    decorate: Callable[[Callable[..., int]], Callable[..., int]], validate_args: bool
) -> None:
    """``functools.wraps`` exposes the original signature, not what the wrapper accepts."""

    @decorate
    def subtract(a: int, b: int, /) -> int:
        return a - b

    wrapped = Tool(subtract, validate_args=validate_args)

    assert wrapped.execute(a=5, b=3) == 2
    assert await wrapped.execute_async(a=5, b=3) == 2


@pytest.mark.parametrize("validate_args", [True, False])
def test_omitted_positional_only_default_keeps_later_arguments_in_place(
    validate_args: bool,
) -> None:
    def describe(city: str = "Paris", country: str = "France", /) -> str:
        return f"{city}, {country}"

    wrapped = Tool(describe, validate_args=validate_args)

    assert wrapped.execute() == "Paris, France"
    assert wrapped.execute(country="Texas") == "Paris, Texas"


@pytest.mark.asyncio
async def test_runner_executes_positional_only_tools() -> None:
    """#346: a mixed signature works through Runner, for sync and async tools."""
    from chatflow_agent import Agent, Runner
    from chatflow_agent.testing import ScriptedEngine, call_tool, call_tools, reply

    def book(city: str, /, nights: int, *, breakfast: bool = False) -> str:
        return f"{city}:{nights}:{breakfast}"

    async def book_async(city: str, /, nights: int, *, breakfast: bool = False) -> str:
        return f"{city}:{nights}:{breakfast}"

    agent = Agent(name="Travel", instructions="Book.", tools=[Tool(book), Tool(book_async)])
    args: dict[str, Any] = {"city": "Paris", "nights": 2, "breakfast": True}
    script = ScriptedEngine(
        [call_tools(call_tool("book", **args), call_tool("book_async", **args)), reply("done")]
    )
    await Runner(agent, engine=script).run_async("positional-only", "book")

    results = script.calls[1].history[-1].tool_results
    assert results is not None
    assert [(r.content, r.is_error) for r in results] == [("Paris:2:True", False)] * 2


def test_variadic_parameters_are_not_exposed() -> None:
    def search(query: str, *args: object, limit: int = 10, **kwargs: object) -> str:
        return query

    schema = Tool(search).parameters_schema
    assert set(schema["properties"]) == {"query", "limit"}
    assert schema["required"] == ["query"]
    assert schema["properties"]["limit"]["default"] == 10


def test_variadic_only_tool_has_no_declared_arguments() -> None:
    def flexible(*args: object, **kwargs: object) -> str:
        return "ok"

    schema = Tool(flexible).parameters_schema
    assert schema["properties"] == {}
    assert schema["required"] == []


def test_partial_function_tool() -> None:
    """Tool works with functools.partial instances that lack __name__."""
    import functools

    def greet(greeting: str, name: str) -> str:
        """Send a greeting to a user."""
        return f"{greeting}, {name}!"

    say_hello = functools.partial(greet, "Hello")
    t = Tool(say_hello)
    assert t.name == "greet"
    assert "Send a greeting" in t.description
    assert t.is_async is False
    assert "name" in t.parameters_schema["required"]
    assert "greeting" not in t.parameters_schema["properties"]
    assert t.execute(name="Alice") == "Hello, Alice!"


def test_plain_function_keeps_self_and_cls_parameter_names() -> None:
    """#176: plain functions may name parameters ``self`` or ``cls``.

    Unbound methods also expose their receiver as an ordinary schema parameter.
    Prefer bound methods when wrapping instance/class methods.
    """

    def tag(cls: str, n: int) -> str:
        return f"{cls}:{n}"

    def identify(self: str) -> str:
        return self.upper()

    tagged = Tool(tag)
    assert set(tagged.parameters_schema["properties"]) == {"cls", "n"}
    assert tagged.parameters_schema["required"] == ["cls", "n"]
    assert tagged.validate_arguments({"cls": "sku", "n": 2}) == {"cls": "sku", "n": 2}
    assert tagged.execute(cls="sku", n=2) == "sku:2"
    assert tagged(cls="sku", n=3) == "sku:3"

    identified = Tool(identify)
    assert set(identified.parameters_schema["properties"]) == {"self"}
    assert identified.validate_arguments({"self": "abc"}) == {"self": "abc"}
    # Tool.execute / execute_async / __call__ use a positional-only receiver so a
    # plain-function parameter named ``self`` can be passed as a keyword.
    assert identified.execute(self="abc") == "ABC"
    assert identified(self="abc") == "ABC"

    class CounterService:
        def increment(self, step: int) -> str:
            return f"incremented by {step}"

    # Explicit contract: unbound methods keep ``self`` in the schema. Callers that
    # want the receiver omitted should pass a bound method instead.
    unbound = Tool(CounterService.increment)
    assert set(unbound.parameters_schema["properties"]) == {"self", "step"}
    bound = Tool(CounterService().increment)
    assert set(bound.parameters_schema["properties"]) == {"step"}
    assert bound.execute(step=2) == "incremented by 2"


@pytest.mark.asyncio
async def test_plain_function_self_param_execute_async_and_runner() -> None:
    """#176: sync/async Tool paths and Runner accept plain-fn ``self``."""
    from chatflow_agent.core.agent import Agent
    from chatflow_agent.core.engine import EngineTurnResult, GeminiEngine
    from chatflow_agent.core.runner import Runner
    from chatflow_agent.types import Message, ToolCall

    def identify(self: str) -> str:
        return self.upper()

    async def identify_async(self: str) -> str:
        return self.lower()

    sync_tool = Tool(identify)
    async_tool = Tool(identify_async)
    assert await sync_tool.execute_async(self="AbC") == "ABC"
    assert await async_tool.execute_async(self="AbC") == "abc"

    agent = Agent(
        name="Identity", instructions="Echo identity tools.", tools=[sync_tool, async_tool]
    )

    class MockEngine(GeminiEngine):
        def __init__(self) -> None:
            super().__init__()
            self.turn_count = 0

        async def generate_turn_async(
            self, agent: Agent, history: list[Message]
        ) -> EngineTurnResult:
            self.turn_count += 1
            if self.turn_count == 1:
                return EngineTurnResult(
                    tool_calls=[
                        ToolCall(id="call_sync", name="identify", args={"self": "MiXeD"}),
                        ToolCall(id="call_async", name="identify_async", args={"self": "MiXeD"}),
                    ]
                )
            return EngineTurnResult(text="done")

    runner = Runner(starting_agent=agent, engine=MockEngine())
    response = await runner.run_async(session_id="self-param", user_message="id")
    assert response.content == "done"
    assert "identify" in response.tool_calls_executed
    assert "identify_async" in response.tool_calls_executed


def test_bound_method_keeps_legitimate_self_or_cls_parameters() -> None:
    """#176: bound methods keep real parameters named ``self`` or ``cls``."""

    class Labeler:
        def tag(self, cls: str) -> str:
            return f"{type(self).__name__}:{cls}"

        @classmethod
        def from_self(cls, self: str) -> str:
            return f"{cls.__name__}:{self}"

    bound = Tool(Labeler().tag)
    assert set(bound.parameters_schema["properties"]) == {"cls"}
    assert bound.execute(cls="sku") == "Labeler:sku"
    assert bound(cls="sku") == "Labeler:sku"

    bound_cm = Tool(Labeler.from_self)
    assert set(bound_cm.parameters_schema["properties"]) == {"self"}
    assert bound_cm.execute(self="abc") == "Labeler:abc"
    assert bound_cm(self="abc") == "Labeler:abc"


def test_self_cls_contract_for_nested_static_class_and_callable() -> None:
    """#176: keep ``self``/``cls``; prefer bound methods for real receivers."""

    def outer() -> object:
        def identify(self: str) -> str:
            return self

        return identify

    nested = outer()
    nested_tool = Tool(nested)  # type: ignore[arg-type]
    assert set(nested_tool.parameters_schema["properties"]) == {"self"}
    assert nested_tool.execute(self="nested") == "nested"

    class Outer:
        def Factory(self) -> object:  # noqa: N802
            def identify(self: str) -> str:
                return self

            return identify

    nested_cap = Outer().Factory()
    nested_cap_tool = Tool(nested_cap)  # type: ignore[arg-type]
    assert set(nested_cap_tool.parameters_schema["properties"]) == {"self"}
    assert nested_cap_tool.execute(self="cap") == "cap"

    class lower_service:  # noqa: N801
        def bump(self, step: int) -> int:
            return step + 1

    lower_unbound = Tool(lower_service.bump)
    assert set(lower_unbound.parameters_schema["properties"]) == {"self", "step"}
    lower_bound = Tool(lower_service().bump)
    assert set(lower_bound.parameters_schema["properties"]) == {"step"}
    assert lower_bound.execute(step=1) == 2

    class Caps:
        @staticmethod
        def stamp(self: str) -> str:
            return self.upper()

        @classmethod
        def build(cls, n: int) -> str:
            return f"{cls.__name__}:{n}"

    static_tool = Tool(Caps.stamp)
    assert set(static_tool.parameters_schema["properties"]) == {"self"}
    assert static_tool.execute(self="hi") == "HI"

    # Caps.build is already bound to the class; ``cls`` is not in the schema.
    class_tool = Tool(Caps.build)
    assert set(class_tool.parameters_schema["properties"]) == {"n"}
    assert class_tool.execute(n=3) == "Caps:3"

    class Greeter:
        def __call__(self, self_label: str) -> str:
            return f"hi:{self_label}"

    callable_tool = Tool(Greeter())
    assert set(callable_tool.parameters_schema["properties"]) == {"self_label"}
    assert callable_tool.execute(self_label="x") == "hi:x"

    class SelfCallable:
        def __call__(this, self: str) -> str:  # noqa: N805
            return self.upper()

    self_callable = Tool(SelfCallable())
    assert set(self_callable.parameters_schema["properties"]) == {"self"}
    assert self_callable.execute(self="zz") == "ZZ"


def test_callable_instance_tool() -> None:
    """Tool works with class instances implementing __call__ without __name__."""

    class Greeter:
        """A class that greets people."""

        def __call__(self, name: str) -> str:
            return f"Welcome, {name}!"

    greeter = Greeter()
    t = Tool(greeter)
    assert t.name == "Greeter"
    assert "A class that greets people" in t.description
    assert t.is_async is False
    assert t.execute(name="Bob") == "Welcome, Bob!"


@pytest.mark.asyncio
async def test_async_callable_instance_tool() -> None:
    """Tool detects async on callable class instances."""

    class AsyncMultiplier:
        """Multiplies asynchronously."""

        async def __call__(self, x: int) -> int:
            return x * 3

    m = AsyncMultiplier()
    t = Tool(m)
    assert t.name == "AsyncMultiplier"
    assert t.is_async is True
    res = await t.execute_async(x=5)
    assert res == 15


@pytest.mark.asyncio
async def test_partial_async_callable_instance_tool() -> None:
    """Tool detects async when functools.partial wraps an async callable instance."""
    import functools

    class AsyncCallable:
        """Doubles a value asynchronously."""

        async def __call__(self, value: int) -> int:
            return value * 2

    wrapped = functools.partial(AsyncCallable())
    t = Tool(wrapped)
    assert t.is_async is True
    result = await t.execute_async(value=3)
    assert result == 6


@pytest.mark.asyncio
async def test_nested_partial_async_callable_instance_tool() -> None:
    """Nested functools.partial wrappers still detect async callable instances."""
    import functools

    class AsyncAdder:
        async def __call__(self, a: int, b: int) -> int:
            return a + b

    wrapped = functools.partial(functools.partial(AsyncAdder(), 4))
    t = Tool(wrapped)
    assert t.is_async is True
    assert await t.execute_async(b=2) == 6


@pytest.mark.asyncio
async def test_partial_subclass_async_call_wrapping_sync_func() -> None:
    """A partial subclass with async __call__ is async even if .func is sync."""
    import functools

    def add(a: int, b: int) -> int:
        return a + b

    class AsyncPartial(functools.partial):  # type: ignore[type-arg]
        async def __call__(self, *args: object, **kwargs: object) -> object:
            return super().__call__(*args, **kwargs)

    t = Tool(AsyncPartial(add, 1), name="async_partial", description="d")
    assert t.is_async is True
    assert await t.execute_async(b=2) == 3


@pytest.mark.asyncio
async def test_partial_subclass_sync_call_wrapping_async_func() -> None:
    """A partial subclass with sync __call__ is sync even if .func is async."""
    import asyncio
    import functools

    async def add(a: int, b: int) -> int:
        return a + b

    class SyncPartial(functools.partial):  # type: ignore[type-arg]
        def __call__(self, *args: object, **kwargs: object) -> object:
            return asyncio.run(super().__call__(*args, **kwargs))

    t = Tool(SyncPartial(add, 1), name="sync_partial", description="d")
    assert t.is_async is False
    assert await t.execute_async(b=2) == 3


# --- Union/nullability schema generation (#115) -----------------------------


def test_optional_with_default_none_is_nullable_and_not_required() -> None:
    """`x: int | None = None` is excluded from required but allows null."""

    def f(x: int | None = None) -> None: ...  # noqa: E501

    t = Tool(f)
    x = t.parameters_schema["properties"]["x"]
    assert "x" not in t.parameters_schema["required"]
    assert x["type"] == "INTEGER"
    assert x["nullable"] is True
    assert x["default"] is None

    # Optional[int] spelling behaves the same as int | None.
    def g(x: Optional[int] = None) -> None: ...  # noqa: UP045, E501

    t2 = Tool(g)
    x2 = t2.parameters_schema["properties"]["x"]
    assert "x" not in t2.parameters_schema["required"]
    assert x2["type"] == "INTEGER"
    assert x2["nullable"] is True


def test_nullable_without_default_is_required_and_nullable() -> None:
    """`x: int | None` with no default stays required, but may be null."""

    def f(x: int | None) -> None: ...

    t = Tool(f)
    x = t.parameters_schema["properties"]["x"]
    assert t.parameters_schema["required"] == ["x"]
    assert x["type"] == "INTEGER"
    assert x["nullable"] is True
    assert "default" not in x


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (list[int] | None, {"type": "ARRAY", "items": {"type": "INTEGER"}, "nullable": True}),
        (dict[str, int] | None, {"type": "OBJECT", "nullable": True}),
        (tuple[int, ...] | None, {"type": "ARRAY", "items": {"type": "INTEGER"}, "nullable": True}),
    ],
)
def test_optional_collections_keep_nullable_flag(
    annotation: object, expected: dict[str, object]
) -> None:
    assert _python_type_to_schema(annotation) == expected


def test_numeric_union_widens_to_number_regardless_of_order() -> None:
    """int | float and float | int both broaden to NUMBER; order must not matter."""

    def a(v: int | float = 0) -> None: ...

    def b(v: float | int = 0.0) -> None: ...

    for fn in (a, b):
        prop = Tool(fn).parameters_schema["properties"]["v"]
        assert prop["type"] == "NUMBER"
        assert "anyOf" not in prop


def test_multi_type_union_keeps_every_member() -> None:
    """int | str and str | int keep both members in an anyOf schema."""

    def a(v: int | str) -> None: ...

    def b(v: str | int) -> None: ...

    for fn, order in ((a, ["INTEGER", "STRING"]), (b, ["STRING", "INTEGER"])):
        prop = Tool(fn).parameters_schema["properties"]["v"]
        assert [m["type"] for m in prop["anyOf"]] == order

    t = Tool(a)
    assert t.parameters_schema["required"] == ["v"]


def test_gemini_declaration_keeps_openapi30_nullability() -> None:
    """Gemini gets uppercase OpenAPI 3.0: nullable flag and anyOf unions."""

    def f(x: int | None = None, v: int | str = 1) -> None: ...

    decl = Tool(f).to_gemini_declaration()
    params = decl["parameters"]
    assert params["properties"]["x"]["nullable"] is True
    assert params["properties"]["x"]["type"] == "INTEGER"
    assert "nullable" not in params["properties"]["v"]
    assert [m["type"] for m in params["properties"]["v"]["anyOf"]] == ["INTEGER", "STRING"]


def test_openai_parameters_use_json_schema_nullability() -> None:
    """OpenAI/Anthropic get JSON Schema: lowercase types, anyOf with null."""

    def f(x: int | None = None, v: int | str = 1) -> None: ...

    params = Tool(f).to_openai_parameters()
    assert params["type"] == "object"
    assert params["properties"]["x"] == {
        "type": ["integer", "null"],
        "default": None,
    }
    assert params["properties"]["v"] == {
        "anyOf": [{"type": "integer"}, {"type": "string"}],
        "default": 1,
    }
    # The canonical schema is not mutated by the JSON-Schema conversion.
    canonical = Tool(f).parameters_schema
    assert canonical["properties"]["x"]["nullable"] is True


def test_openai_parameters_merge_null_into_anyof() -> None:
    """A nullable multi-type union adds {"type": "null"} to the anyOf list."""

    def f(v: int | str | None = None) -> None: ...

    prop = Tool(f).to_openai_parameters()["properties"]["v"]
    assert prop["anyOf"] == [
        {"type": "integer"},
        {"type": "string"},
        {"type": "null"},
    ]


def test_unsupported_union_member_fails_fast_with_descriptive_error() -> None:
    """A union member with no concrete mapping raises ToolSchemaError, not STRING."""

    class Custom:  # not expressible in any engine's schema vocabulary
        pass

    def f(v: int | Custom) -> None: ...

    with pytest.raises(ToolSchemaError) as exc_info:
        Tool(f)
    message = str(exc_info.value)
    assert "Custom" in message
    assert "v" in message
    assert "union" in message


def test_optional_unknown_type_fails_fast_too() -> None:
    """Optional[Custom] / Custom | None must also raise ToolSchemaError, not silently fall back to STRING."""

    class Custom:
        pass

    def f(v: Custom | None = None) -> None: ...

    with pytest.raises(ToolSchemaError) as exc_info:
        Tool(f)
    message = str(exc_info.value)
    assert "Custom" in message
    assert "v" in message
    assert "union" in message


def test_non_union_unknown_types_keep_string_fallback() -> None:
    """Backwards compatibility: unknown non-union types still fall back to STRING."""

    class Custom:
        pass

    def f(v: Custom) -> None: ...

    prop = Tool(f).parameters_schema["properties"]["v"]
    assert prop["type"] == "STRING"


def test_tool_schema_error_is_exported_in_public_api() -> None:
    """ToolSchemaError is importable from top-level chatflow_agent and listed in __all__."""
    import chatflow_agent
    from chatflow_agent import ChatFlowError
    from chatflow_agent import ToolSchemaError as PublicToolSchemaError

    assert "ToolSchemaError" in chatflow_agent.__all__
    assert PublicToolSchemaError is ToolSchemaError
    assert issubclass(PublicToolSchemaError, ChatFlowError)

    class Unsupported:
        pass

    def bad_tool(value: int | Unsupported) -> None: ...

    with pytest.raises(PublicToolSchemaError):
        Tool(bad_tool)
