"""Tests for the runner's persistent-cache directory policy."""

from pathlib import Path

import pytest
from research_runner.compilation_cache import cache_directory


def test_explicit_cache_directory_takes_precedence(tmp_path: Path) -> None:
    """An explicit runner cache directory overrides XDG_CACHE_HOME.

    The resolved path remains the explicitly requested directory.
    """
    explicit = tmp_path / "selected-cache"

    assert cache_directory(
        {"RESEARCH_JAX_CACHE_DIR": str(explicit), "XDG_CACHE_HOME": str(tmp_path / "xdg")}
    ) == explicit


def test_xdg_cache_directory_is_used_when_no_override_exists(tmp_path: Path) -> None:
    """The runner cache is nested below XDG_CACHE_HOME when configured.

    The standard runner subdirectory is appended to the supplied cache home.
    """
    assert cache_directory({"XDG_CACHE_HOME": str(tmp_path)}) == tmp_path / "research-runner" / "jax"


def test_home_cache_directory_is_the_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The runner cache defaults below the user's home cache directory.

    No XDG or explicit override is needed for a deterministic location.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    assert cache_directory({}) == tmp_path / ".cache" / "research-runner" / "jax"


def test_empty_runner_cache_override_disables_persistent_cache() -> None:
    """An explicitly empty override disables caching instead of selecting a fallback.

    The XDG setting does not replace an explicit empty value.
    """
    assert cache_directory({"RESEARCH_JAX_CACHE_DIR": "", "XDG_CACHE_HOME": "/cache"}) is None
