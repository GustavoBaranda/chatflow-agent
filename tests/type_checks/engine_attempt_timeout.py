"""Static type checks for ``attempt_timeout_seconds`` on OpenAI and Anthropic engines (#237).

Checked in CI with ``python -m mypy --strict tests/type_checks``.
"""

from chatflow_agent.core.engines.anthropic import AnthropicEngine
from chatflow_agent.core.engines.openai_compatible import OpenAIEngine


def accepts_public_signatures() -> None:
    OpenAIEngine(api_key="k")
    OpenAIEngine(api_key="k", attempt_timeout_seconds=None)
    OpenAIEngine(api_key="k", timeout=30.0, attempt_timeout_seconds=15.0)
    AnthropicEngine(api_key="k")
    AnthropicEngine(api_key="k", attempt_timeout_seconds=None)
    AnthropicEngine(api_key="k", timeout=30.0, max_tokens=2048, attempt_timeout_seconds=15.0)
