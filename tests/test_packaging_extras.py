"""Packaging metadata tests for optional extras (Issue #273)."""

from __future__ import annotations

import importlib.metadata
import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_EXTRA_MARKER_RE = re.compile(r"""extra\s*==\s*['"]([^'"]+)['"]""")
_OPT_DEPS_ALL_RE = re.compile(
    r"(?ms)^\[project\.optional-dependencies\].*?^all\s*=\s*\[(.*?)^\]"
)
_BRACKET_EXTRAS_RE = re.compile(r"chatflow[-_]agent\[([^\]]+)\]", re.IGNORECASE)
_STALE_METADATA_HINT = (
    "Installed chatflow-agent metadata appears stale; refresh it with "
    "'pip install --no-deps -e .'."
)


def _requires_for_extra(extra_name: str) -> set[str]:
    """Return normalized requirement strings (without marker) for a given extra."""
    reqs = importlib.metadata.requires("chatflow-agent") or []
    matched: set[str] = set()
    for raw in reqs:
        if ";" not in raw:
            continue
        base, marker = raw.split(";", 1)
        marker_match = _EXTRA_MARKER_RE.search(marker)
        if marker_match and marker_match.group(1).lower() == extra_name.lower():
            matched.add(base.strip())
    return matched


def test_webhook_extra_still_provided_during_0_5_deprecation() -> None:
    """In 0.5.x, the deprecated webhook extra remains exposed in Provides-Extra."""
    meta = importlib.metadata.metadata("chatflow-agent")
    extras = {e.lower() for e in (meta.get_all("Provides-Extra") or [])}
    assert "webhook" in extras, f"Expected 'webhook' in Provides-Extra: {sorted(extras)}"
    assert {"telegram", "whatsapp", "all", "dev"}.issubset(extras)


def test_webhook_extra_matches_whatsapp_dependencies() -> None:
    """The deprecated webhook extra must keep installing the same packages as whatsapp."""
    whatsapp_reqs = _requires_for_extra("whatsapp")
    webhook_reqs = _requires_for_extra("webhook")
    assert whatsapp_reqs, "Expected requirements for the 'whatsapp' extra."
    assert webhook_reqs == whatsapp_reqs, (
        f"'webhook' requirements ({sorted(webhook_reqs)}) must match "
        f"'whatsapp' ({sorted(whatsapp_reqs)})."
    )


def test_all_extra_includes_telegram_and_whatsapp_without_webhook() -> None:
    """The all extra resolves to telegram + whatsapp and no longer lists webhook."""
    all_reqs = _requires_for_extra("all")
    telegram_reqs = _requires_for_extra("telegram")
    whatsapp_reqs = _requires_for_extra("whatsapp")
    assert all_reqs, f"Expected requirements for the 'all' extra. {_STALE_METADATA_HINT}"

    # Hatchling flattens self-referential extras in core METADATA, so installed
    # metadata must equal the union of telegram and whatsapp requirements.
    assert all_reqs == telegram_reqs | whatsapp_reqs, (
        f"'all' requirements ({sorted(all_reqs)}) must match "
        f"telegram | whatsapp ({sorted(telegram_reqs | whatsapp_reqs)}). "
        f"{_STALE_METADATA_HINT}"
    )

    # Also verify pyproject.toml declares 'all' with telegram and whatsapp only.
    pyproject_text = (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    all_block = _OPT_DEPS_ALL_RE.search(pyproject_text)
    assert all_block is not None, "Could not locate 'all' under [project.optional-dependencies]."

    referenced_extras: set[str] = set()
    for match in _BRACKET_EXTRAS_RE.finditer(all_block.group(1)):
        referenced_extras.update(part.strip().lower() for part in match.group(1).split(","))

    assert referenced_extras == {"telegram", "whatsapp"}, (
        f"Expected 'all' to reference only telegram and whatsapp, got: {sorted(referenced_extras)}"
    )
