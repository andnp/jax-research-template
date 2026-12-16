"""A probe times the first chunks of a pending group and leaves the group pending."""

import textwrap
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest
from experiment_definition.db import DatabaseManager
from experiment_definition.experiment import Experiment
from research_cli.experiment import _discover_specs, _load_spec_module
from research_cli.main import app
from research_runner.config import traced
from research_runner.observations import current_host, current_jax_version, read_observations
from research_runner.probe import probe_group
from research_runner.types import ChunkedTrain, ExperimentSpec
from typer.testing import CliRunner

runner = CliRunner()


@dataclass(frozen=True)
class _Toy:
    offset: float = traced(0.0)


def _start(config: _Toy, key: jax.Array) -> jax.Array:
    del config, key
    return jnp.zeros((), jnp.float32)


def _advance(config: _Toy, state: jax.Array, first_step: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
    del config
    return state, {"reward": (first_step + jnp.arange(2)).astype(jnp.float32)}


def _six_steps(config: _Toy) -> int:
    del config
    return 6


_CHUNKED_TRAIN = ChunkedTrain(start=_start, advance=_advance, steps=_six_steps, chunk=2)


def _spec(
    results_root: Path,
    train: Callable[[_Toy, jax.Array], tuple[object, Mapping[str, jax.Array]]] | ChunkedTrain[_Toy, jax.Array] = _CHUNKED_TRAIN,
) -> ExperimentSpec[_Toy]:
    experiment = Experiment("probe").add_parameter("seed", [0, 1, 2]).add_metric("reward")
    return ExperimentSpec(experiment, config=_Toy(), train=train, results_root=results_root, capture_git=False)


def _pending_batches(spec: ExperimentSpec[_Toy]) -> list[tuple[str, tuple[int, ...]]]:
    spec.sync(spec.db_path)
    with DatabaseManager(spec.db_path) as database:
        database.initialize()
        experiment_row = database.get_experiment(spec.experiment.name)
        assert experiment_row is not None
        batches = database.list_unsatisfied_run_batches(experiment_row.id, max_runs_per_batch=None)
    return [(batch.group_key, tuple(batch.run_ids)) for batch in batches]


def _group_key(spec: ExperimentSpec[_Toy]) -> str:
    [(group_key, _)] = _pending_batches(spec)
    return group_key


def test_a_probe_times_the_requested_width_and_chunks(tmp_path: Path) -> None:
    """A probe runs the requested number of runs for the requested chunks, and knows the full run length."""
    spec = _spec(tmp_path)

    observation = probe_group(spec, spec.db_path, _group_key(spec), width=2, chunks=2)

    assert (observation.probe, observation.width, observation.chunk_steps, observation.run_steps) == (True, 2, 2, 6)
    assert len(observation.chunk_seconds) == 2


def test_a_probe_leaves_its_group_pending_and_creates_no_execution(tmp_path: Path) -> None:
    """A probe produces no results: its runs stay pending, no execution is planned and no metrics are written."""
    spec = _spec(tmp_path)
    before = _pending_batches(spec)

    probe_group(spec, spec.db_path, _group_key(spec), width=2, chunks=2)

    assert _pending_batches(spec) == before
    with DatabaseManager(spec.db_path) as database:
        experiment_row = database.get_experiment(spec.experiment.name)
        assert experiment_row is not None
        statuses = database.list_run_execution_statuses(experiment_row.id)
    assert all(not run_statuses for run_statuses in statuses.values())
    assert not spec.metrics_db_path.exists()


def test_a_probe_is_recorded_in_the_runtime_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The probe's observation is stored, marked as a probe, for the runtime model to fit."""
    runtime_db = tmp_path / "runtime.sqlite"
    monkeypatch.setenv("RESEARCH_RUNTIME_DB", str(runtime_db))
    spec = _spec(tmp_path)

    observation = probe_group(spec, spec.db_path, _group_key(spec), width=3, chunks=1)

    [recorded] = read_observations(runtime_db, host=current_host(), jax_version=current_jax_version())
    assert recorded == observation
    assert recorded.probe is True


def test_an_unknown_group_key_is_rejected(tmp_path: Path) -> None:
    """A group with no pending runs cannot be probed."""
    spec = _spec(tmp_path)
    _group_key(spec)

    with pytest.raises(ValueError, match="no pending batch in group 'missing'"):
        probe_group(spec, spec.db_path, "missing", width=2, chunks=2)


def test_a_plain_train_cannot_be_probed(tmp_path: Path) -> None:
    """A plain train runs in one call, so there are no first chunks to time."""
    def train(config: _Toy, key: jax.Array) -> tuple[None, dict[str, jax.Array]]:
        del config, key
        return None, {"reward": jnp.zeros(2)}

    spec = _spec(tmp_path, train=train)

    with pytest.raises(ValueError, match="only a chunked train can be probed"):
        probe_group(spec, spec.db_path, "unused", width=2, chunks=2)


def test_the_probe_command_prints_the_steady_step_time(tmp_path: Path) -> None:
    """The command prints the probe's steady per-step time and compile time for the group."""
    spec_file = tmp_path / "probe_spec.py"
    spec_file.write_text(
        textwrap.dedent(f"""\
            from dataclasses import dataclass
            from pathlib import Path
            import jax.numpy as jnp
            from experiment_definition.experiment import Experiment
            from research_runner.config import traced
            from research_runner.registry import spec
            from research_runner.types import ChunkedTrain, ExperimentSpec

            @dataclass(frozen=True)
            class Toy:
                offset: float = traced(0.0)

            def start(config, key):
                return jnp.zeros((), jnp.float32)

            def advance(config, state, first_step):
                return state, {{"reward": (first_step + jnp.arange(2)).astype(jnp.float32)}}

            @spec
            def probe_spec() -> ExperimentSpec:
                experiment = Experiment("probe-cli").add_parameter("seed", [0, 1, 2]).add_metric("reward")
                train = ChunkedTrain(start=start, advance=advance, steps=lambda config: 6, chunk=2)
                return ExperimentSpec(
                    experiment,
                    config=Toy(),
                    train=train,
                    results_root=Path("{tmp_path}"),
                    capture_git=False,
                )
            """)
    )
    group_key = _group_key(_discover_specs(_load_spec_module(spec_file), "probe_spec")["probe_spec"]())

    result = runner.invoke(
        app,
        ["experiment", "probe", str(spec_file), "--spec", "probe_spec", "--group", group_key, "--width", "2", "--chunks", "2"],
    )

    assert result.exit_code == 0, result.output
    assert f"probe group={group_key} device=cpu width=2: 2 chunk(s)" in result.output
    assert "s/step steady, compile" in result.output
