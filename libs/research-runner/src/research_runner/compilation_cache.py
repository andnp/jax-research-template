"""Resolve and configure the shared JAX persistent compilation cache."""

from collections.abc import Mapping
from pathlib import Path

import jax

_CACHE_SIZE_BYTES = 20 * 1024**3


def cache_directory(environment: Mapping[str, str]) -> Path | None:
    """Resolve the configured cache path, with an empty override disabling the cache."""
    configured = environment.get("RESEARCH_JAX_CACHE_DIR")
    if configured == "":
        return None
    if configured is not None:
        return Path(configured).expanduser()
    cache_home = environment.get("XDG_CACHE_HOME")
    root = Path(cache_home).expanduser() if cache_home else Path.home() / ".cache"
    return root / "research-runner" / "jax"


def configure_persistent_cache(environment: Mapping[str, str]) -> Path | None:
    """Apply the shared cache settings before the process compiles JAX code."""
    directory = cache_directory(environment)
    if directory is None:
        jax.config.update("jax_compilation_cache_dir", None)
        jax.config.update("jax_enable_compilation_cache", False)
        return None

    jax.config.update("jax_compilation_cache_dir", str(directory))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_compilation_cache_max_size", _CACHE_SIZE_BYTES)
    jax.config.update("jax_enable_compilation_cache", True)
    return directory
