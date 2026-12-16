"""Tests for the runner's shared runtime observation store."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from research_runner.observations import (
    Observation,
    job_key,
    read_observations,
    record_observation,
    runtime_db_path,
)

_OBSERVATION = Observation(
    job="job-a",
    algorithm="alg-1",
    device="cpu",
    width=4,
    chunk_steps=100,
    run_steps=1000,
    nproc=2,
    mean_load=1.5,
    wall_seconds=3.25,
    compile_seconds=0.5,
    chunk_seconds=(0.1, 0.2),
    host="host-a",
    jax_version="0.11.1",
    probe=False,
    recorded_at="2026-12-15T00:00:00+00:00",
)


def test_explicit_runtime_database_takes_precedence(tmp_path: Path) -> None:
    """An explicit database path overrides XDG_CACHE_HOME."""
    explicit = tmp_path / "runtime.sqlite"

    assert runtime_db_path({"RESEARCH_RUNTIME_DB": str(explicit), "XDG_CACHE_HOME": str(tmp_path / "xdg")}) == explicit


def test_empty_runtime_database_override_disables_the_store(tmp_path: Path) -> None:
    """An empty override means no observations are stored."""
    assert runtime_db_path({"RESEARCH_RUNTIME_DB": "", "XDG_CACHE_HOME": str(tmp_path)}) is None


def test_runtime_database_is_nested_below_xdg_cache_home(tmp_path: Path) -> None:
    """The default database sits in the runner's cache subdirectory under XDG_CACHE_HOME."""
    assert runtime_db_path({"XDG_CACHE_HOME": str(tmp_path)}) == tmp_path / "research-runner" / "runtime.sqlite"


def test_runtime_database_falls_back_to_home_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Without XDG_CACHE_HOME the default database sits below ~/.cache."""
    monkeypatch.setenv("HOME", str(tmp_path))

    assert runtime_db_path({}) == tmp_path / ".cache" / "research-runner" / "runtime.sqlite"


def test_job_key_ignores_static_config_key_order() -> None:
    """Equal static configs give the same key whatever order their keys were written in."""
    first = job_key("alg", "env", None, {"a": 1, "b": 2})
    second = job_key("alg", "env", None, {"b": 2, "a": 1})

    assert first == second


@pytest.mark.parametrize(
    ("algorithm", "environment", "ablation", "static_config"),
    [
        ("other", "env", None, {"a": 1}),
        ("alg", "other", None, {"a": 1}),
        ("alg", "env", "other", {"a": 1}),
        ("alg", "env", None, {"a": 2}),
    ],
)
def test_job_key_changes_with_each_identity_input(
    algorithm: str, environment: str, ablation: str | None, static_config: dict[str, int]
) -> None:
    """Each of the four identity inputs changes the key."""
    assert job_key(algorithm, environment, ablation, static_config) != job_key("alg", "env", None, {"a": 1})


def test_job_key_is_sixteen_hex_characters() -> None:
    """The key is a short hexadecimal digest."""
    key = job_key("alg", "env", "no-x", {})

    assert len(key) == 16
    assert set(key) <= set("0123456789abcdef")


def test_recorded_observation_reads_back_equal(tmp_path: Path) -> None:
    """Every field survives a round trip, including None values and the probe flag."""
    path = tmp_path / "runtime.sqlite"
    recorded = replace(_OBSERVATION, chunk_steps=None, run_steps=None, nproc=None, mean_load=None, probe=True)

    record_observation(path, recorded)

    assert read_observations(path, host="host-a", jax_version="0.11.1") == [recorded]


def test_observations_of_other_hosts_and_jax_versions_are_not_returned(tmp_path: Path) -> None:
    """Reads are scoped to one host and one JAX version."""
    path = tmp_path / "runtime.sqlite"
    record_observation(path, replace(_OBSERVATION, host="host-a", jax_version="0.11.1"))
    record_observation(path, replace(_OBSERVATION, host="host-b", jax_version="0.11.1"))
    record_observation(path, replace(_OBSERVATION, host="host-a", jax_version="0.12.0"))

    observations = read_observations(path, host="host-a", jax_version="0.11.1")

    assert [(item.host, item.jax_version) for item in observations] == [("host-a", "0.11.1")]


def test_observations_are_read_oldest_first(tmp_path: Path) -> None:
    """Observations come back in the order they were recorded."""
    path = tmp_path / "runtime.sqlite"
    for index in range(3):
        record_observation(path, replace(_OBSERVATION, job=f"job-{index}"))

    jobs = [item.job for item in read_observations(path, host="host-a", jax_version="0.11.1")]

    assert jobs == ["job-0", "job-1", "job-2"]


def test_reading_a_missing_database_returns_nothing_and_creates_no_file(tmp_path: Path) -> None:
    """A read before any write is empty and leaves no file behind."""
    path = tmp_path / "missing" / "runtime.sqlite"

    assert read_observations(path, host="host-a", jax_version="0.11.1") == []
    assert not path.exists()


def test_recording_creates_missing_parent_directories(tmp_path: Path) -> None:
    """The store creates the directory it is written into."""
    path = tmp_path / "nested" / "cache" / "runtime.sqlite"

    record_observation(path, _OBSERVATION)

    assert path.is_file()


def test_concurrent_writers_keep_every_observation(tmp_path: Path) -> None:
    """Two processes appending at once lose no observations."""
    path = tmp_path / "runtime.sqlite"
    writer = (
        "import sys\n"
        "from pathlib import Path\n"
        "from research_runner.observations import Observation, record_observation\n"
        "path, tag = Path(sys.argv[1]), sys.argv[2]\n"
        "for index in range(50):\n"
        "    record_observation(path, Observation(job=f'{tag}-{index}', algorithm='alg', device='cpu', width=1,\n"
        "        chunk_steps=None, run_steps=None, nproc=None, mean_load=None, wall_seconds=1.0,\n"
        "        compile_seconds=0.0, chunk_seconds=(), host='host-a', jax_version='0.11.1', probe=False,\n"
        "        recorded_at=''))\n"
    )
    processes = [
        subprocess.Popen([sys.executable, "-c", writer, str(path), tag], stderr=subprocess.PIPE, text=True)
        for tag in ("first", "second")
    ]
    for process in processes:
        _, stderr = process.communicate(timeout=120)
        assert process.returncode == 0, stderr

    observations = read_observations(path, host="host-a", jax_version="0.11.1")

    assert len(observations) == 100
    assert len({item.job for item in observations}) == 100
