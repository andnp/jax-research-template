"""Contract tests for the staged completed-run and versioned-candidate objects."""

from __future__ import annotations

from pathlib import Path

from experiment_definition.db import DatabaseManager
from experiment_definition.experiment import Experiment
from research_analysis.dataset.candidates import RunState, fetch_run_candidates
from research_analysis.dataset.types import ComponentVersionProvenance, VersionSelection
from research_analysis.dataset.versions import resolve_run_version, select_version_sets
from research_analysis.diagnostics.accumulator import DiagnosticAccumulator


def test_fetch_and_select_use_named_run_candidate_fields(tmp_path: Path) -> None:
    """Discovery stays separate from version identity while both expose named fields."""
    db_path = tmp_path / "experiments.sqlite"
    with DatabaseManager(db_path) as database:
        database.initialize()
        experiment_id = database.add_experiment("candidate-test")
        algo_version = database.add_component_version(database.add_component("ppo", "ALGO"), "algo-v1")
        env_version = database.add_component_version(database.add_component("cartpole", "ENV"), "env-v1")
        hyper_id = database.add_hyperparam_config({"condition_name": "baseline", "seed": 0})
        run_id = database.add_run(experiment_id, algo_version, env_version, hyper_id, 0)
        execution_id = database.add_execution()
        database.link_execution_run(execution_id, run_id)
        metrics_path = tmp_path / "metrics.sqlite"
        database.record_execution_artifacts(
            execution_id, str(tmp_path / "execution"), metadata={"metrics_db_path": str(metrics_path)}
        )
        database.update_execution_status(execution_id, "COMPLETED")

        experiment = database.get_experiment("candidate-test")
        assert experiment is not None
        run_candidates = fetch_run_candidates(database, experiment)

        assert len(run_candidates) == 1
        assert run_candidates[0].state is RunState.COMPLETED
        completed_run = run_candidates[0].completed
        assert completed_run is not None
        assert completed_run.run.id == run_id
        assert completed_run.execution.id == execution_id
        assert completed_run.artifacts.metrics_db_path == metrics_path

        cache: dict[int, ComponentVersionProvenance] = {}
        version = resolve_run_version(database, completed_run.run, cache)
        assert version.version_set.algo_version_id == algo_version
        assert version.version_set.env_version_id == env_version
        assert len(version.provenance) == 2

        selected_sets, _ = select_version_sets([version], VersionSelection.latest_completed(), DiagnosticAccumulator())
        assert version.version_set in selected_sets


def test_a_retired_run_counts_only_once_it_has_a_result(tmp_path: Path) -> None:
    """A run a narrowed definition dropped is never planned, so without a result it is not pending.

    A retired run that completed keeps its result, so an earlier cohort stays reproducible.
    """
    db_path = tmp_path / "experiments.sqlite"
    for learning_rates in ([0.1, 0.01, 0.001], [0.1]):
        experiment_definition = Experiment("retired")
        experiment_definition.add_parameter("lr", learning_rates)
        experiment_definition.add_parameter("seed", [0])
        experiment_definition.sync(db_path)

    with DatabaseManager(db_path) as database:
        experiment = database.get_experiment("retired")
        assert experiment is not None
        retired = sorted(database.list_retired_run_ids(experiment.id))
        execution_id = database.add_execution()
        database.link_execution_run(execution_id, retired[0])
        database.update_execution_status(execution_id, "COMPLETED")

        states = {candidate.run.id: candidate.state for candidate in fetch_run_candidates(database, experiment)}

    assert len(retired) == 2
    assert retired[1] not in states
    assert states[retired[0]] is RunState.COMPLETED
    assert list(states.values()).count(RunState.PENDING) == 1
