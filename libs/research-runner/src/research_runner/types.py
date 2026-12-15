from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import KW_ONLY, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from experiment_definition.experiment import Experiment
from experiment_definition.parameter import ParameterValue

from .config import _build_config, _static_names

if TYPE_CHECKING:
    import jax
    from _typeshed import DataclassInstance


@dataclass(frozen=True, slots=True)
class ChunkedTrain[C, S]:
    """A ``train`` the runner drives as separate jitted calls, ``chunk`` steps at a time.

    ``start(config, key)`` builds the state before step ``0``; ``advance(config, state,
    first_step)`` runs the next ``chunk`` steps and returns ``(state, metrics)``, whose
    per-step metrics the runner joins in order. Per-run metrics are read from the last
    chunk. ``steps(config)`` is the run's length. XLA's CPU runtime frees some
    per-iteration memory only when a call returns, so a long scan in one call grows
    without bound.
    """

    start: Callable[[C, jax.Array], S]
    advance: Callable[[C, S, jax.Array], tuple[S, Mapping[str, jax.Array]]]
    steps: Callable[[C], int]
    chunk: int

    def __post_init__(self) -> None:
        if self.chunk < 1:
            raise ValueError(f"chunk must be at least 1, got {self.chunk}")


@dataclass(frozen=True, slots=True)
class ExperimentSpec[C: DataclassInstance, S = Any]:
    """An experiment, its base config with named choices, its JAX ``train`` and the results tree it writes.

    ``train(config, key)`` returns ``(state, metrics)``; the runner records the declared
    metrics and discards the state. A :class:`ChunkedTrain` runs the same way in pieces.
    """

    experiment: Experiment
    _: KW_ONLY
    config: C
    train: Callable[[C, jax.Array], tuple[object, Mapping[str, jax.Array]]] | ChunkedTrain[C, S]
    results_root: Path
    choices: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    max_runs_per_batch: int | None = None
    capture_git: bool = True

    def __post_init__(self) -> None:
        if not self.results_root.is_absolute():
            raise ValueError(
                f"results_root must be absolute, got {self.results_root}. "
                "A relative path resolves against the caller's working directory, "
                "which silently moves the results tree.",
            )

    def sync(self, db_path: Path | str):
        return self.experiment.sync(db_path, static_names=self._static_names)

    def _static_names(self, params: Mapping[str, ParameterValue]) -> frozenset[str]:
        return _static_names(_build_config(self.config, self.choices, params), params)

    @property
    def db_path(self) -> Path:
        return self.results_root / "experiments.sqlite"

    @property
    def metrics_db_path(self) -> Path:
        return self.results_root / "metrics.sqlite"

    @property
    def executions_root(self) -> Path:
        return self.results_root / "executions"
