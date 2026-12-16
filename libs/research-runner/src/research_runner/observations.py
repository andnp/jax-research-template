"""Store runtime observations in one SQLite file shared by every results root."""

import hashlib
import json
import socket
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import jax
from experiment_definition.db import DatabaseManager

_BUSY_TIMEOUT_SECONDS = 30.0
_SCHEMA = """
CREATE TABLE IF NOT EXISTS observations (
    job TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    device TEXT NOT NULL,
    width INTEGER NOT NULL,
    chunk_steps INTEGER,
    run_steps INTEGER,
    nproc INTEGER,
    mean_load REAL,
    wall_seconds REAL NOT NULL,
    compile_seconds REAL NOT NULL,
    chunk_seconds TEXT NOT NULL,
    host TEXT NOT NULL,
    jax_version TEXT NOT NULL,
    probe INTEGER NOT NULL,
    recorded_at TEXT NOT NULL
)
"""
_INSERT = """
INSERT INTO observations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""
_SELECT = """
SELECT job, algorithm, device, width, chunk_steps, run_steps, nproc, mean_load, wall_seconds,
       compile_seconds, chunk_seconds, host, jax_version, probe, recorded_at
FROM observations
WHERE host = ? AND jax_version = ?
ORDER BY rowid
"""


@dataclass(frozen=True)
class Observation:
    """One measured execution, or one probe chunk, of a job on a device."""

    job: str
    algorithm: str
    device: str
    width: int
    chunk_steps: int | None
    run_steps: int | None
    nproc: int | None
    mean_load: float | None
    wall_seconds: float
    compile_seconds: float
    chunk_seconds: tuple[float, ...]
    host: str
    jax_version: str
    probe: bool
    recorded_at: str


def runtime_db_path(environment: Mapping[str, str]) -> Path | None:
    """Resolve the runtime observation database, with an empty override disabling it."""
    configured = environment.get("RESEARCH_RUNTIME_DB")
    if configured == "":
        return None
    if configured is not None:
        return Path(configured).expanduser()
    cache_home = environment.get("XDG_CACHE_HOME")
    root = Path(cache_home).expanduser() if cache_home else Path.home() / ".cache"
    return root / "research-runner" / "runtime.sqlite"


def job_key(algorithm: str, environment: str, ablation: str | None, static_config: Mapping[str, object]) -> str:
    """Identify a program by its component versions, ablation and static config, not by local ids."""
    canonical = json.dumps(
        {
            "algorithm": algorithm,
            "environment": environment,
            "ablation": ablation,
            "static_config": static_config,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def job_identity(
    database: DatabaseManager,
    algo_version_id: int | None,
    env_version_id: int | None,
    ablation: str | None,
    static_config: Mapping[str, object],
) -> tuple[str, str]:
    """Return the job and algorithm identities of a batch, from its component versions in the registry."""
    algorithm = _snapshot_hash(database, algo_version_id)
    environment = _snapshot_hash(database, env_version_id)
    return job_key(algorithm, environment, ablation, static_config), algorithm


def _snapshot_hash(database: DatabaseManager, version_id: int | None) -> str:
    if version_id is None:
        return ""
    provenance = database.get_component_version_provenance(version_id)
    if provenance is None:
        raise RuntimeError(f"Component version id {version_id!r} is missing from the registry.")
    return provenance.code_snapshot_hash


def record_observation(path: Path, observation: Observation) -> None:
    """Append one observation, creating the database and its parent directory when missing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(_connect(path)) as connection, connection:
        connection.execute(_SCHEMA)
        connection.execute(
            _INSERT,
            (
                observation.job,
                observation.algorithm,
                observation.device,
                observation.width,
                observation.chunk_steps,
                observation.run_steps,
                observation.nproc,
                observation.mean_load,
                observation.wall_seconds,
                observation.compile_seconds,
                json.dumps(list(observation.chunk_seconds)),
                observation.host,
                observation.jax_version,
                int(observation.probe),
                observation.recorded_at,
            ),
        )


def read_observations(path: Path, *, host: str, jax_version: str) -> list[Observation]:
    """Return the observations of one host and JAX version, oldest first, without creating the file."""
    if not path.exists():
        return []
    with closing(_connect(path)) as connection:
        rows = connection.execute(_SELECT, (host, jax_version)).fetchall()
    return [
        Observation(
            job=job,
            algorithm=algorithm,
            device=device,
            width=width,
            chunk_steps=chunk_steps,
            run_steps=run_steps,
            nproc=nproc,
            mean_load=mean_load,
            wall_seconds=wall_seconds,
            compile_seconds=compile_seconds,
            chunk_seconds=tuple(json.loads(chunk_seconds)),
            host=row_host,
            jax_version=row_jax_version,
            probe=bool(probe),
            recorded_at=recorded_at,
        )
        for (
            job,
            algorithm,
            device,
            width,
            chunk_steps,
            run_steps,
            nproc,
            mean_load,
            wall_seconds,
            compile_seconds,
            chunk_seconds,
            row_host,
            row_jax_version,
            probe,
            recorded_at,
        ) in rows
    ]


def current_host() -> str:
    """Name the machine whose measurements these are."""
    return socket.gethostname()


def current_jax_version() -> str:
    """Name the JAX build the measurements were taken with."""
    return jax.__version__


def _connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path, timeout=_BUSY_TIMEOUT_SECONDS)
    try:
        connection.execute("PRAGMA journal_mode=WAL")
    except sqlite3.OperationalError:
        # Fails without waiting while another connection converts a fresh file; the mode persists in the file.
        pass
    return connection
