"""Tests for scripts/verify_release.py release validation system."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from scripts.verify_release import (
    find_stale_release_docs,
    get_init_version,
    get_pyproject_version,
    main,
    parse_pep440_tag,
    verify_git_ancestry_and_checkout,
    verify_release,
    verify_release_docs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_release_docs(repo: Path, version: str) -> None:
    """Write the minimal user-facing documents that describe ``version``."""
    files = {
        "README.md": (
            f"> **What's New in `{version}` (2026-01-01):** notes.\n\n"
            f"`chatflow-agent` {version} runs one complete turn inside one process.\n"
        ),
        "README.es.md": (
            f"> **Novedades en `{version}` (2026-01-01):** notas.\n\n"
            f"`chatflow-agent` {version} ejecuta un turno completo dentro de un proceso.\n"
        ),
        "docs/ARCHITECTURE.md": f"`chatflow-agent` {version} guarantees one complete turn.\n",
        "docs/es/ARCHITECTURE.md": f"`chatflow-agent` {version} garantiza un turno completo.\n",
        "SECURITY.md": (
            f"| `{version}` (Latest) | yes | Current. |\n| `{version}` (Última) | sí | Actual. |\n"
        ),
        ".github/ISSUE_TEMPLATE/bug_report.yml": f'      options:\n        - "{version} (Latest)"\n',
        "CHANGELOG.md": (
            "## English\n\n## [Unreleased]\n\n"
            f"## [{version}] - 2026-01-01\n\n- Change.\n\n"
            "## Español\n\n## [Unreleased]\n\n"
            f"## [{version}] - 2026-01-01\n\n- Cambio.\n\n"
            f"[Unreleased]: https://example.invalid/compare/v{version}...HEAD\n"
            f"[{version}]: https://example.invalid/compare/v0.0.1...v{version}\n"
        ),
    }
    for relative, text in files.items():
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

# ---------------------------------------------------------------------------
# Unit tests: Tag parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tag", "expected_version"),
    [
        ("v0.1.0", "0.1.0"),
        ("v0.3.3", "0.3.3"),
        ("v0.4.0", "0.4.0"),
        ("v1.0.0", "1.0.0"),
        ("v0.4.0rc1", "0.4.0rc1"),
        ("v0.4.0b2", "0.4.0b2"),
        ("v0.4.0a1", "0.4.0a1"),
        ("v0.4.0.dev1", "0.4.0.dev1"),
        ("v0.4.0.post1", "0.4.0.post1"),
        ("v10.20.30rc99", "10.20.30rc99"),
    ],
)
def test_parse_pep440_tag_valid(tag: str, expected_version: str) -> None:
    assert parse_pep440_tag(tag) == expected_version


@pytest.mark.parametrize(
    "invalid_tag",
    [
        "0.4.0",  # missing leading v
        "v0.4",  # missing patch
        "v0.4.0.0",  # too many digits
        "v0.4.0-rc1",  # non-canonical PEP 440 separator
        "release-0.4.0",
        "latest",
        "vX.Y.Z",
        "v0.4.0-beta",
    ],
)
def test_parse_pep440_tag_invalid(invalid_tag: str) -> None:
    with pytest.raises(ValueError, match="does not match required format"):
        parse_pep440_tag(invalid_tag)


def test_parse_pep440_tag_empty() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        parse_pep440_tag("")


# ---------------------------------------------------------------------------
# Unit tests: Metadata extraction
# ---------------------------------------------------------------------------


def test_get_pyproject_version(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nname = "test"\nversion = "0.4.0"\n', encoding="utf-8")
    assert get_pyproject_version(pyproject) == "0.4.0"


def test_get_pyproject_version_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        get_pyproject_version(tmp_path / "nonexistent.toml")


def test_get_pyproject_version_missing_field(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nname = "test"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Could not find valid"):
        get_pyproject_version(pyproject)


def test_get_init_version(tmp_path: Path) -> None:
    init_file = tmp_path / "__init__.py"
    init_file.write_text('__version__ = "0.4.0"\n__all__ = ["__version__"]\n', encoding="utf-8")
    assert get_init_version(init_file) == "0.4.0"


def test_get_init_version_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        get_init_version(tmp_path / "nonexistent.py")


def test_get_init_version_missing_assignment(tmp_path: Path) -> None:
    init_file = tmp_path / "__init__.py"
    init_file.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Could not find static __version__"):
        get_init_version(init_file)


# ---------------------------------------------------------------------------
# Real Git Repository Tests
# ---------------------------------------------------------------------------

requires_git = pytest.mark.skipif(
    shutil.which("git") is None,
    reason="git executable not found in PATH",
)


def _setup_git_repo(tmp_path: Path, version: str = "0.4.0") -> Path:
    """Helper to initialize a clean git repo with project files."""
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)

    git("init", "-b", "main")
    git("config", "user.name", "Test Committer")
    git("config", "user.email", "test@example.com")

    # Write pyproject.toml and __init__.py
    pyproject = repo / "pyproject.toml"
    pyproject.write_text(f'[project]\nname = "chatflow-agent"\nversion = "{version}"\n')

    init_dir = repo / "src" / "chatflow_agent"
    init_dir.mkdir(parents=True, exist_ok=True)
    init_file = init_dir / "__init__.py"
    init_file.write_text(f'__version__ = "{version}"\n')
    _write_release_docs(repo, version)

    git("add", ".")
    git("commit", "-m", "Initial commit on main")
    return repo


@requires_git
def test_verify_release_valid_on_main(tmp_path: Path) -> None:
    """Tag on main with matching metadata must pass."""
    repo = _setup_git_repo(tmp_path, version="0.4.0")

    # Tag the commit and checkout the tag
    subprocess.run(["git", "tag", "v0.4.0"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "checkout", "--detach", "v0.4.0"], cwd=repo, check=True, capture_output=True
    )

    # Validate against main branch
    verify_release(tag="v0.4.0", repo_root=repo, target_ref="main")


@requires_git
def test_verify_release_annotated_tag(tmp_path: Path) -> None:
    """Annotated tag (tag object) on main must be correctly dereferenced and pass."""
    repo = _setup_git_repo(tmp_path, version="0.4.0")

    subprocess.run(
        ["git", "tag", "-a", "v0.4.0", "-m", "Release v0.4.0"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "checkout", "--detach", "v0.4.0"], cwd=repo, check=True, capture_output=True
    )

    verify_release(tag="v0.4.0", repo_root=repo, target_ref="main")


@requires_git
def test_verify_release_rejects_isolated_branch_tag(tmp_path: Path) -> None:
    """Tag placed on an isolated/unmerged branch must be rejected."""
    repo = _setup_git_repo(tmp_path, version="0.4.0")

    # Create an isolated branch with an unmerged commit
    subprocess.run(
        ["git", "checkout", "-b", "isolated-branch"], cwd=repo, check=True, capture_output=True
    )
    isolated_file = repo / "isolated.txt"
    isolated_file.write_text("isolated")
    subprocess.run(["git", "add", "isolated.txt"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "Commit only on isolated branch"],
        cwd=repo,
        check=True,
        capture_output=True,
    )

    # Tag on isolated branch
    subprocess.run(
        ["git", "tag", "-a", "v0.4.0", "-m", "Release on isolated"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "checkout", "--detach", "v0.4.0"], cwd=repo, check=True, capture_output=True
    )

    # In main, add another commit so branches have diverged
    subprocess.run(["git", "checkout", "main"], cwd=repo, check=True, capture_output=True)
    (repo / "main_update.txt").write_text("update")
    subprocess.run(["git", "add", "main_update.txt"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "Main moves forward"], cwd=repo, check=True, capture_output=True
    )

    # Checkout back to tag commit
    subprocess.run(
        ["git", "checkout", "--detach", "v0.4.0"], cwd=repo, check=True, capture_output=True
    )

    with pytest.raises(RuntimeError, match="is not an ancestor of main"):
        verify_release(tag="v0.4.0", repo_root=repo, target_ref="main")


@requires_git
def test_verify_release_rejects_version_mismatch(tmp_path: Path) -> None:
    """Tag version mismatching pyproject.toml or __init__.py must be rejected."""
    repo = _setup_git_repo(tmp_path, version="0.3.3")

    subprocess.run(["git", "tag", "v0.4.0"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "checkout", "--detach", "v0.4.0"], cwd=repo, check=True, capture_output=True
    )

    with pytest.raises(ValueError, match="does not match pyproject.toml version"):
        verify_release(tag="v0.4.0", repo_root=repo, target_ref="main")


@requires_git
def test_verify_release_rejects_init_version_mismatch(tmp_path: Path) -> None:
    """Tag matching pyproject.toml but mismatching __init__.py must be rejected."""
    repo = _setup_git_repo(tmp_path, version="0.4.0")

    # Desynchronize __init__.py
    (repo / "src" / "chatflow_agent" / "__init__.py").write_text('__version__ = "0.3.3"\n')
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "Desync __init__"], cwd=repo, check=True, capture_output=True
    )
    subprocess.run(["git", "tag", "v0.4.0"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "checkout", "--detach", "v0.4.0"], cwd=repo, check=True, capture_output=True
    )

    with pytest.raises(ValueError, match="does not match chatflow_agent.__version__"):
        verify_release(tag="v0.4.0", repo_root=repo, target_ref="main")


@requires_git
def test_verify_release_rejects_missing_target_ref(tmp_path: Path) -> None:
    """Missing target ref (e.g. un-fetched origin/main) must fail securely."""
    repo = _setup_git_repo(tmp_path, version="0.4.0")
    subprocess.run(["git", "tag", "v0.4.0"], cwd=repo, check=True, capture_output=True)

    with pytest.raises(RuntimeError, match="Git command .* failed"):
        verify_git_ancestry_and_checkout(
            tag="v0.4.0", repo_root=repo, target_ref="refs/remotes/origin/nonexistent"
        )


@requires_git
def test_verify_release_rejects_checkout_mismatch(tmp_path: Path) -> None:
    """If checkout HEAD does not match the tag commit, must fail."""
    repo = _setup_git_repo(tmp_path, version="0.4.0")

    subprocess.run(["git", "tag", "v0.4.0"], cwd=repo, check=True, capture_output=True)

    # Add a commit and stay on it, while validating tag v0.4.0
    (repo / "extra.txt").write_text("extra")
    subprocess.run(["git", "add", "extra.txt"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "Commit after tag"], cwd=repo, check=True, capture_output=True
    )

    with pytest.raises(RuntimeError, match="Checkout commit .* does not match commit"):
        verify_git_ancestry_and_checkout(tag="v0.4.0", repo_root=repo, target_ref="main")


@requires_git
def test_verify_release_with_git_remote_workflow_simulation(tmp_path: Path) -> None:
    """Test full workflow simulation using a real bare Git remote and refs/remotes/origin/main."""
    remote_repo = tmp_path / "remote.git"
    remote_repo.mkdir()
    subprocess.run(["git", "init", "--bare", "-b", "main"], cwd=remote_repo, check=True, capture_output=True)

    clone_repo = tmp_path / "clone"
    subprocess.run(["git", "clone", str(remote_repo), str(clone_repo)], check=True, capture_output=True)

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=clone_repo, check=True, capture_output=True, text=True)

    git("config", "user.name", "Test Committer")
    git("config", "user.email", "test@example.com")

    # Commit initial v0.4.0 project files to main
    pyproject = clone_repo / "pyproject.toml"
    pyproject.write_text('[project]\nname = "chatflow-agent"\nversion = "0.4.0"\n', encoding="utf-8")
    init_dir = clone_repo / "src" / "chatflow_agent"
    init_dir.mkdir(parents=True, exist_ok=True)
    init_file = init_dir / "__init__.py"
    init_file.write_text('__version__ = "0.4.0"\n', encoding="utf-8")
    _write_release_docs(clone_repo, "0.4.0")

    git("add", ".")
    git("commit", "-m", "Release 0.4.0 on main")
    git("push", "origin", "main")

    # 1. Test valid integrated release tag
    git("tag", "-a", "v0.4.0", "-m", "Release v0.4.0")
    git("push", "origin", "v0.4.0")
    git("checkout", "--detach", "v0.4.0")

    # Simulates the workflow fetch: git fetch origin main:refs/remotes/origin/main
    git("fetch", "origin", "main:refs/remotes/origin/main")
    verify_release(tag="v0.4.0", repo_root=clone_repo, target_ref="refs/remotes/origin/main")

    # 2. Test isolated branch release tag (simulating release/0.3.3 incident)
    git("checkout", "-b", "release/0.4.1-isolated")
    pyproject.write_text('[project]\nname = "chatflow-agent"\nversion = "0.4.1"\n', encoding="utf-8")
    init_file.write_text('__version__ = "0.4.1"\n', encoding="utf-8")
    _write_release_docs(clone_repo, "0.4.1")
    git("add", ".")
    git("commit", "-m", "Isolated release commit")
    git("tag", "-a", "v0.4.1", "-m", "Release v0.4.1 on isolated branch")

    # Advance main on remote so branches diverge
    git("checkout", "main")
    (clone_repo / "new_feature.txt").write_text("feature on main")
    git("add", "new_feature.txt")
    git("commit", "-m", "Advance main independently")
    git("push", "origin", "main")

    # Checkout the isolated tag and refresh origin/main
    git("checkout", "--detach", "v0.4.1")
    git("fetch", "origin", "main:refs/remotes/origin/main")

    with pytest.raises(RuntimeError, match="is not an ancestor of refs/remotes/origin/main"):
        verify_release(tag="v0.4.1", repo_root=clone_repo, target_ref="refs/remotes/origin/main")


@requires_git
def test_verify_git_ancestry_unexpected_git_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unexpected git exit code (> 1) must raise a distinct Git error message."""
    repo = _setup_git_repo(tmp_path, version="0.4.0")
    subprocess.run(["git", "tag", "v0.4.0"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "checkout", "--detach", "v0.4.0"], cwd=repo, check=True, capture_output=True)

    original_run = subprocess.run

    def mock_run(args, **kwargs):  # type: ignore[no-untyped-def]
        if len(args) > 1 and args[1] == "merge-base":
            return subprocess.CompletedProcess(args=args, returncode=128, stdout="", stderr="fatal: mock git crash")
        return original_run(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", mock_run)

    with pytest.raises(RuntimeError, match=r"Git error while verifying ancestry of tag 'v0.4.0' against main \(exit code 128\): fatal: mock git crash"):
        verify_git_ancestry_and_checkout(tag="v0.4.0", repo_root=repo, target_ref="main")


@requires_git
def test_cli_main_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test CLI main() returns 0 on valid release."""
    repo = _setup_git_repo(tmp_path, version="0.4.0")
    subprocess.run(["git", "tag", "v0.4.0"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "checkout", "--detach", "v0.4.0"], cwd=repo, check=True, capture_output=True
    )

    monkeypatch.chdir(repo)
    monkeypatch.setenv("RELEASE_TAG", "v0.4.0")
    monkeypatch.setenv("TARGET_REF", "main")
    monkeypatch.setattr(sys, "argv", ["verify_release.py"])

    assert main() == 0


@requires_git
def test_cli_main_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test CLI main() returns 1 on error and logs to stderr."""
    repo = _setup_git_repo(tmp_path, version="0.4.0")
    monkeypatch.chdir(repo)
    monkeypatch.setenv("RELEASE_TAG", "invalid-tag")
    monkeypatch.setattr(sys, "argv", ["verify_release.py"])

    assert main() == 1


def test_cli_main_no_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test CLI main() returns 1 when no tag is supplied."""
    monkeypatch.delenv("RELEASE_TAG", raising=False)
    monkeypatch.delenv("GITHUB_REF_NAME", raising=False)
    monkeypatch.setattr(sys, "argv", ["verify_release.py"])

    assert main() == 1


# ---------------------------------------------------------------------------
# Release documentation checks
# ---------------------------------------------------------------------------


def test_repository_docs_describe_the_package_version() -> None:
    """The README, ARCHITECTURE, SECURITY, CHANGELOG and bug template match __version__."""
    version = get_init_version(REPO_ROOT / "src" / "chatflow_agent" / "__init__.py")
    assert find_stale_release_docs(version, REPO_ROOT) == []


def test_release_docs_pass_when_every_document_describes_the_version(tmp_path: Path) -> None:
    _write_release_docs(tmp_path, "1.2.0")
    assert find_stale_release_docs("1.2.0", tmp_path) == []
    verify_release_docs("1.2.0", tmp_path)


@pytest.mark.parametrize(
    ("relative", "old", "expected"),
    [
        ("README.md", "What's New in `1.2.0`", "README.md does not contain"),
        ("README.md", "`chatflow-agent` 1.2.0 runs", "README.md does not contain"),
        ("README.es.md", "Novedades en `1.2.0`", "README.es.md does not contain"),
        ("README.es.md", "`chatflow-agent` 1.2.0 ejecuta", "README.es.md does not contain"),
        ("docs/ARCHITECTURE.md", "1.2.0 guarantees", "docs/ARCHITECTURE.md does not contain"),
        ("docs/es/ARCHITECTURE.md", "1.2.0 garantiza", "docs/es/ARCHITECTURE.md does not contain"),
        ("SECURITY.md", "`1.2.0` (Latest)", "SECURITY.md does not contain"),
        ("SECURITY.md", "`1.2.0` (Última)", "SECURITY.md does not contain"),
        (".github/ISSUE_TEMPLATE/bug_report.yml", "1.2.0 (Latest)", "bug_report.yml does not contain"),
        ("CHANGELOG.md", "## [1.2.0] - 2026-01-01\n\n- Cambio.", "found 1"),  # Spanish heading
        ("CHANGELOG.md", "[1.2.0]: https://example.invalid/compare/v0.0.1...v1.2.0", "compare"),
    ],
)
def test_release_docs_report_each_stale_document(
    tmp_path: Path, relative: str, old: str, expected: str
) -> None:
    _write_release_docs(tmp_path, "1.2.0")
    path = tmp_path / relative
    text = path.read_text(encoding="utf-8")
    assert old in text
    new = old.replace("1.2.0", "1.1.0") if relative == "CHANGELOG.md" else "outdated 1.1.0"
    path.write_text(text.replace(old, new), encoding="utf-8")

    problems = find_stale_release_docs("1.2.0", tmp_path)
    assert len(problems) == 1
    assert expected in problems[0]
    with pytest.raises(ValueError, match="Release documentation does not describe version '1.2.0'"):
        verify_release_docs("1.2.0", tmp_path)


@pytest.mark.parametrize("section", ["## English", "## Español"])
def test_release_docs_reject_entries_left_under_unreleased(tmp_path: Path, section: str) -> None:
    _write_release_docs(tmp_path, "1.2.0")
    changelog = tmp_path / "CHANGELOG.md"
    text = changelog.read_text(encoding="utf-8")
    text = text.replace(f"{section}\n\n## [Unreleased]\n\n", f"{section}\n\n## [Unreleased]\n\n- Pending.\n\n")
    changelog.write_text(text, encoding="utf-8")

    assert find_stale_release_docs("1.2.0", tmp_path) == [
        "CHANGELOG.md still has entries under [Unreleased]."
    ]


def test_release_docs_report_missing_files(tmp_path: Path) -> None:
    _write_release_docs(tmp_path, "1.2.0")
    (tmp_path / "SECURITY.md").unlink()
    (tmp_path / "CHANGELOG.md").unlink()

    problems = find_stale_release_docs("1.2.0", tmp_path)
    assert "SECURITY.md is missing." in problems
    assert "CHANGELOG.md is missing." in problems


def test_release_docs_do_not_accept_another_version(tmp_path: Path) -> None:
    _write_release_docs(tmp_path, "1.1.0")
    problems = find_stale_release_docs("1.2.0", tmp_path)
    stale = {problem.split(" ", 1)[0] for problem in problems}
    assert stale == {
        "README.md",
        "README.es.md",
        "docs/ARCHITECTURE.md",
        "docs/es/ARCHITECTURE.md",
        "SECURITY.md",
        ".github/ISSUE_TEMPLATE/bug_report.yml",
        "CHANGELOG.md",
    }
    assert len(problems) == 11  # 9 required phrases, the dated headings, the compare link


@requires_git
def test_verify_release_rejects_stale_docs(tmp_path: Path) -> None:
    """A tag whose README still describes the previous version must not publish."""
    repo = _setup_git_repo(tmp_path, version="0.4.0")
    readme = repo / "README.md"
    readme.write_text(readme.read_text(encoding="utf-8").replace("0.4.0", "0.3.9"), encoding="utf-8")
    subprocess.run(["git", "commit", "-am", "Stale README"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "tag", "v0.4.0"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "checkout", "--detach", "v0.4.0"], cwd=repo, check=True, capture_output=True
    )

    with pytest.raises(ValueError, match="README.md does not contain"):
        verify_release(tag="v0.4.0", repo_root=repo, target_ref="main")
