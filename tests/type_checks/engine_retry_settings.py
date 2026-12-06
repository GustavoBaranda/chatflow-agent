"""Static type checks for keyword-only retry settings on OpenAI and Anthropic (#241).

Checked in CI with ``python -m mypy --strict tests/type_checks``.
"""

from chatflow_agent.core.engines.anthropic import AnthropicEngine
from chatflow_agent.core.engines.openai_compatible import OpenAIEngine


def accepts_keyword_retry_settings() -> None:
    OpenAIEngine(api_key="k")
    OpenAIEngine(api_key="k", max_retries=2, base_delay=0.5, max_delay=4.0)
    OpenAIEngine(api_key="k", timeout=30.0, attempt_timeout_seconds=15.0, max_retries=0)
    AnthropicEngine(api_key="k")
    AnthropicEngine(api_key="k", max_retries=0, base_delay=0.0, max_delay=0.0)
    AnthropicEngine(
        api_key="k",
        timeout=30.0,
        max_tokens=2048,
        attempt_timeout_seconds=15.0,
        max_retries=1,
        base_delay=1,
        max_delay=10,
    )
