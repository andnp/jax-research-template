"""Share compiled XLA executables across test runs through a test-only persistent cache."""

import os
import resource
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import pytest

if TYPE_CHECKING:
    from xdist.workermanage import WorkerController

_CACHE_ROOT = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
jax.config.update("jax_compilation_cache_dir", str(_CACHE_ROOT / "jax-tests" / "process-control"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_compilation_cache_max_size", 5 * 1024**3)


# Budget is CPU seconds summed over every pytest process: 8 cores x 5 minutes. CPU time, not
# wall time, because wall time inflates under machine contention while CPU time barely moves.
CPU_BUDGET_SECONDS = 2_400

_CPU_AT_START = pytest.StashKey[float]()
_CPU_TOTAL = pytest.StashKey[float]()
_BUDGET_EXCEEDED = pytest.StashKey[bool]()


def _cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def _is_xdist_worker(config: pytest.Config) -> bool:
    return hasattr(config, "workeroutput")


def _is_default_run(config: pytest.Config) -> bool:
    return not config.option.file_or_dir


def pytest_sessionstart(session: pytest.Session) -> None:
    config = session.config
    config.stash[_CPU_AT_START] = _cpu_seconds()
    config.stash[_CPU_TOTAL] = 0.0


def pytest_testnodedown(node: "WorkerController", error: object) -> None:
    worker_output = node.workeroutput
    if worker_output is None or "cpu_seconds" not in worker_output:
        return
    node_config = node.config
    node_config.stash[_CPU_TOTAL] += float(worker_output["cpu_seconds"])


def pytest_sessionfinish(session: pytest.Session) -> None:
    config = session.config
    elapsed = _cpu_seconds() - config.stash[_CPU_AT_START]
    if hasattr(config, "workeroutput"):
        config.workeroutput["cpu_seconds"] = elapsed
        return
    config.stash[_CPU_TOTAL] += elapsed
    if not _is_default_run(config):
        return
    exceeded = config.stash[_CPU_TOTAL] > CPU_BUDGET_SECONDS
    config.stash[_BUDGET_EXCEEDED] = exceeded
    if exceeded:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter, config: pytest.Config) -> None:
    if _is_xdist_worker(config) or not _is_default_run(config):
        return
    total = config.stash[_CPU_TOTAL]
    line = f"process-control suite CPU time: {total:.0f} s of {CPU_BUDGET_SECONDS} s budget"
    if config.stash[_BUDGET_EXCEEDED]:
        line += " (budget exceeded)"
    terminalreporter.write_line(line)
