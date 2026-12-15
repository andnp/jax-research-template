"""Share compiled XLA executables across test runs through a test-only persistent cache."""

import os
from pathlib import Path

import jax

_CACHE_ROOT = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
jax.config.update("jax_compilation_cache_dir", str(_CACHE_ROOT / "jax-tests" / "process-control"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_compilation_cache_max_size", 5 * 1024**3)
