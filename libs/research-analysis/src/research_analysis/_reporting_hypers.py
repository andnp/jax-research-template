"""Private hyperparameter reporting implementation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any, overload

import numpy as np

from research_analysis._reporting_models import (
    HyperparameterConfigReport,
    HyperparameterDifferenceReport,
    HyperparameterSliceReport,
)
from research_analysis._reporting_warnings import small_sample_coverage_warning
from research_analysis.aggregates import performance_percentiles
from research_analysis.dataset.types import ExperimentDataset
from research_analysis.diagnostics.types import InsufficientDataCell, InsufficientDataError
from research_analysis.duplicates import duplicate_seed_error
from research_analysis.performance import FINAL_VALUE, PerformanceMeasure, dataset_run_scores
from research_analysis.tuning import _build_hyper_matrix, hierarchical_bootstrap_ci, hierarchical_bootstrap_difference_ci


def _dimension_columns(dataset: ExperimentDataset):
    """Map the condition and, when declared, environment dimensions' source keys to their physical columns."""
    dimensions = dataset.dimensions
    columns = {dimensions.condition: "condition_name"}
    if dimensions.environment is not None:
        columns[dimensions.environment] = "env_name"
    return columns


def _load_dataset_hyperparameter_records(
    dataset: ExperimentDataset,
    hyperparameter_keys: Sequence[str],
    metric_name: str,
    measure: PerformanceMeasure,
) -> list[dict[str, Any]]:
    """Return per-run scores joined to the dataset's declared sweep axes, condition and environment.

    A requested key naming the condition or environment dimension is read from its
    physical ``condition_name`` or ``env_name`` column, since neither dimension is
    itself a declared ``SweepAxis``.
    """
    dimension_columns = _dimension_columns(dataset)
    run_columns = {key: dimension_columns.get(key, key) for key in hyperparameter_keys}
    missing_keys = [key for key, column in run_columns.items() if column not in dataset.runs.columns]
    if missing_keys:
        raise ValueError(f"No declared sweep axes found for {missing_keys!r}")

    scores = dataset_run_scores(dataset, metric_name, measure).select(["run_id", "value"])
    joined = scores.join(
        dataset.runs.select(["run_id", "seed", *run_columns.values()]), on=["run_id"], how="inner"
    )
    records: list[dict[str, Any]] = []
    for row in joined.iter_rows(named=True):
        hypers = {key: row[column] for key, column in run_columns.items()}
        records.append({"run_id": row["run_id"], "seed": row["seed"], "value": row["value"], "hypers": hypers})

    if not records:
        raise InsufficientDataError(
            f"No completed runs found containing hyperparameters {list(hyperparameter_keys)!r}",
            cells=(InsufficientDataCell({}, f"completed runs containing {list(hyperparameter_keys)!r}", "0"),),
        )
    return records


@overload
def best_hypers(
    dataset: ExperimentDataset,
    metric_name: str,
    group_by: None = None,
    *,
    difference_between: None = None,
    higher_is_better: bool = True,
    confidence_level: float = 0.95,
    n_resamples: int = 10_000,
    min_samples: int = 3,
    random_seed: int = 0,
    measure: PerformanceMeasure = FINAL_VALUE,
) -> HyperparameterConfigReport: ...


@overload
def best_hypers(
    dataset: ExperimentDataset,
    metric_name: str,
    group_by: list[str],
    *,
    difference_between: None = None,
    higher_is_better: bool = True,
    confidence_level: float = 0.95,
    n_resamples: int = 10_000,
    min_samples: int = 3,
    random_seed: int = 0,
    measure: PerformanceMeasure = FINAL_VALUE,
) -> dict[tuple[Any, ...], HyperparameterConfigReport]: ...


@overload
def best_hypers(
    dataset: ExperimentDataset,
    metric_name: str,
    group_by: list[str],
    *,
    difference_between: tuple[Any, Any],
    higher_is_better: bool = True,
    confidence_level: float = 0.95,
    n_resamples: int = 10_000,
    min_samples: int = 3,
    random_seed: int = 0,
    measure: PerformanceMeasure = FINAL_VALUE,
) -> HyperparameterDifferenceReport: ...


def best_hypers(
    dataset: ExperimentDataset,
    metric_name: str,
    group_by: list[str] | None = None,
    *,
    difference_between: tuple[Any, Any] | None = None,
    higher_is_better: bool = True,
    confidence_level: float = 0.95,
    n_resamples: int = 10_000,
    min_samples: int = 3,
    random_seed: int = 0,
    measure: PerformanceMeasure = FINAL_VALUE,
) -> HyperparameterConfigReport | dict[tuple[Any, ...], HyperparameterConfigReport] | HyperparameterDifferenceReport:
    """Find the bias-corrected best hyperparameter configuration.

    Jointly optimizes every declared sweep axis not named in ``group_by``. When
    ``group_by`` names one or more hyperparameter keys, the search is performed
    separately for each distinct combination of those keys' values, and a mapping
    from the group key tuple to its own ``HyperparameterConfigReport`` is returned
    instead of a single pooled report. An empty or absent ``group_by`` jointly
    optimizes every declared sweep axis and returns one report for the whole grid.
    Set ``higher_is_better=False`` for error-like metrics where the champion is the
    minimizer.

    When ``difference_between`` is given (as ``(minuend_value, subtrahend_value)``),
    ``group_by`` must name exactly one axis, and the paired difference between the two
    named values' own champion configurations is returned instead, correlated by
    shared seed so that common sampling noise cancels out.

    ``group_by``/``difference_between`` may also name the dataset's condition
    dimension (e.g. an algorithm arm) or environment dimension, in addition to
    declared sweep axes.
    """
    declared_axes = {axis.name for axis in dataset.dimensions.sweep_axes}
    groupable_axes = declared_axes | set(_dimension_columns(dataset))
    group_keys = list(group_by or ())
    undeclared_axes = set(group_keys) - groupable_axes
    if undeclared_axes:
        raise ValueError(
            "hyperparameter analysis requires declared typed sweep axes or the condition or environment dimension; "
            f"undeclared keys: {sorted(undeclared_axes)}"
        )

    if difference_between is not None:
        if len(group_keys) != 1:
            raise ValueError("difference_between requires group_by to name exactly one axis")
        return _best_hypers_difference(
            dataset,
            metric_name,
            group_axis=group_keys[0],
            minuend=difference_between[0],
            subtrahend=difference_between[1],
            declared_axes=declared_axes,
            higher_is_better=higher_is_better,
            confidence_level=confidence_level,
            n_resamples=n_resamples,
            min_samples=min_samples,
            random_seed=random_seed,
            measure=measure,
            untuned=frozenset(),
        )

    # With every swept axis grouped, each group is one configuration and its champion is itself:
    # a sensitivity profile over a single swept axis needs exactly that.
    free_axes = sorted(declared_axes - set(group_keys))
    if not free_axes and not group_keys:
        raise ValueError("need at least one swept hyperparameter to optimize, or group_by to report")

    records = _load_dataset_hyperparameter_records(dataset, sorted(declared_axes | set(group_keys)), metric_name, measure)

    if group_keys:
        groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for record in records:
            group_key = tuple(record["hypers"].get(key) for key in group_keys)
            groups.setdefault(group_key, []).append(record)

        return {
            group_key: _best_hypers_group(
                group_records,
                free_axes=free_axes,
                higher_is_better=higher_is_better,
                confidence_level=confidence_level,
                n_resamples=n_resamples,
                min_samples=min_samples,
                random_seed=random_seed,
                measure=measure,
            )
            for group_key, group_records in groups.items()
        }

    return _best_hypers_group(
        records,
        free_axes=free_axes,
        higher_is_better=higher_is_better,
        confidence_level=confidence_level,
        n_resamples=n_resamples,
        min_samples=min_samples,
        random_seed=random_seed,
        measure=measure,
    )


def _raw_champion(
    matrix: np.ndarray, keys: list[tuple[Any, ...]], free_axes: list[str]
) -> tuple[dict[str, Any], float]:
    """Return the configuration with the highest mean over the matrix's paired seeds, and that mean."""
    means = matrix.mean(axis=1)
    winner = int(np.argmax(means))
    return dict(zip(free_axes, keys[winner], strict=True)), float(means[winner])


def _negate_record_values(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flip the sign of every record's metric value, so a maximizer finds the minimizer."""
    return [{**record, "value": -record["value"]} for record in records]


def _best_hypers_group(
    records: list[dict[str, Any]],
    *,
    free_axes: list[str],
    higher_is_better: bool,
    confidence_level: float,
    n_resamples: int,
    min_samples: int,
    random_seed: int,
    measure: PerformanceMeasure,
) -> HyperparameterConfigReport:
    """Run the maximization-bias-corrected joint hyperparameter search over one set of run records."""
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    if min_samples < 3:
        raise ValueError("min_samples must be at least 3")

    search_records = records if higher_is_better else _negate_record_values(records)
    hyper_matrix = _build_hyper_matrix(search_records, free_axes, min_configs=1 if not free_axes else 2)
    matrix = hyper_matrix.values
    if len(hyper_matrix.seeds) < min_samples:
        raise InsufficientDataError(
            f"need at least {min_samples} seeds shared by every hyperparameter configuration",
            cells=(
                InsufficientDataCell(
                    {}, f"at least {min_samples} seeds shared by every configuration", str(len(hyper_matrix.seeds))
                ),
            ),
        )
    winning_config, raw_winner_mean = _raw_champion(matrix, hyper_matrix.keys, free_axes)
    n_runs = matrix.shape[1]

    bootstrap = hierarchical_bootstrap_ci(
        matrix,
        n_runs,
        n_runs,
        confidence=confidence_level,
        n_resamples=n_resamples,
        rng=np.random.default_rng(random_seed),
    )
    corrected_mean = bootstrap.mean
    interval = (bootstrap.ci_low, bootstrap.ci_high)
    maximization_bias = float(raw_winner_mean - corrected_mean)
    n_candidates = matrix.shape[0]
    normalized_entropy = float(bootstrap.selection_entropy / np.log(n_candidates)) if n_candidates > 1 else 0.0

    if not higher_is_better:
        raw_winner_mean = -raw_winner_mean
        corrected_mean = -corrected_mean
        interval = (-interval[1], -interval[0])

    coverage = small_sample_coverage_warning(n_runs, "champion")
    report = HyperparameterConfigReport(
        winning_config=winning_config,
        raw_mean=raw_winner_mean,
        corrected_mean=corrected_mean,
        maximization_bias=maximization_bias,
        estimate_ci=interval,
        confidence_level=confidence_level,
        normalized_selection_entropy=normalized_entropy,
        unpaired_run_ids=hyper_matrix.run_ids_outside(hyper_matrix.seeds),
        measure=measure,
        warnings=() if coverage is None else (coverage,),
    )

    return report
def _best_hypers_difference(
    dataset: ExperimentDataset,
    metric_name: str,
    *,
    group_axis: str,
    minuend: Any,
    subtrahend: Any,
    declared_axes: set[str],
    higher_is_better: bool,
    confidence_level: float,
    n_resamples: int,
    min_samples: int,
    random_seed: int,
    measure: PerformanceMeasure,
    untuned: frozenset[Any],
) -> HyperparameterDifferenceReport:
    """Paired difference between two group_axis values' own bias-corrected champions.

    A group value in ``untuned`` is a fixed referent with one configuration and no selection stage.
    """
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    if min_samples < 3:
        raise ValueError("min_samples must be at least 3")

    free_axes = sorted(declared_axes - {group_axis})
    if not free_axes:
        raise ValueError("need at least one swept hyperparameter outside group_by to optimize")

    records = _load_dataset_hyperparameter_records(dataset, sorted(declared_axes | {group_axis}), metric_name, measure)
    records_a = [record for record in records if record["hypers"].get(group_axis) == minuend]
    records_b = [record for record in records if record["hypers"].get(group_axis) == subtrahend]
    if not records_a:
        raise InsufficientDataError(
            f"no runs found with {group_axis}={minuend!r}",
            cells=(InsufficientDataCell({group_axis: str(minuend)}, "at least one run", "0"),),
        )
    if not records_b:
        raise InsufficientDataError(
            f"no runs found with {group_axis}={subtrahend!r}",
            cells=(InsufficientDataCell({group_axis: str(subtrahend)}, "at least one run", "0"),),
        )

    if not higher_is_better:
        records_a = _negate_record_values(records_a)
        records_b = _negate_record_values(records_b)

    hyper_a = _build_hyper_matrix(records_a, free_axes, min_configs=1 if minuend in untuned else 2)
    hyper_b = _build_hyper_matrix(records_b, free_axes, min_configs=1 if subtrahend in untuned else 2)
    common_seeds = sorted(set(hyper_a.seeds) & set(hyper_b.seeds))
    if len(common_seeds) < min_samples:
        raise InsufficientDataError(
            f"need at least {min_samples} seeds shared by both compared groups",
            cells=(
                InsufficientDataCell(
                    {group_axis: f"{minuend!r} vs {subtrahend!r}"},
                    f"at least {min_samples} shared seeds",
                    str(len(common_seeds)),
                ),
            ),
        )
    matrix_a = hyper_a.values[:, [hyper_a.seeds.index(seed) for seed in common_seeds]]
    matrix_b = hyper_b.values[:, [hyper_b.seeds.index(seed) for seed in common_seeds]]
    minuend_config, _minuend_raw_mean = _raw_champion(matrix_a, hyper_a.keys, free_axes)
    subtrahend_config, _subtrahend_raw_mean = _raw_champion(matrix_b, hyper_b.keys, free_axes)
    n_runs = matrix_a.shape[1]

    diff = hierarchical_bootstrap_difference_ci(
        matrix_a,
        matrix_b,
        n_runs,
        n_runs,
        confidence=confidence_level,
        n_resamples=n_resamples,
        rng=np.random.default_rng(random_seed),
    )
    mean_diff = diff.mean_diff
    interval = (diff.ci_low, diff.ci_high)
    if not higher_is_better:
        mean_diff = -mean_diff
        interval = (-interval[1], -interval[0])

    coverage = small_sample_coverage_warning(n_runs, "champion difference")
    report = HyperparameterDifferenceReport(
        minuend_config=minuend_config,
        subtrahend_config=subtrahend_config,
        mean_diff=mean_diff,
        estimate_ci=interval,
        confidence_level=confidence_level,
        unpaired_run_ids=tuple(sorted(hyper_a.run_ids_outside(common_seeds) + hyper_b.run_ids_outside(common_seeds))),
        measure=measure,
        warnings=() if coverage is None else (coverage,),
    )

    return report


@overload
def slice_hypers(
    dataset: ExperimentDataset,
    metric_name: str,
    vary: str,
    group_by: None = None,
    *,
    higher_is_better: bool = True,
    confidence_level: float = 0.95,
    n_resamples: int = 10_000,
    min_samples: int = 3,
    random_seed: int = 0,
    measure: PerformanceMeasure = FINAL_VALUE,
) -> HyperparameterSliceReport: ...


@overload
def slice_hypers(
    dataset: ExperimentDataset,
    metric_name: str,
    vary: str,
    group_by: list[str],
    *,
    higher_is_better: bool = True,
    confidence_level: float = 0.95,
    n_resamples: int = 10_000,
    min_samples: int = 3,
    random_seed: int = 0,
    measure: PerformanceMeasure = FINAL_VALUE,
) -> dict[tuple[Any, ...], HyperparameterSliceReport]: ...


def slice_hypers(
    dataset: ExperimentDataset,
    metric_name: str,
    vary: str,
    group_by: list[str] | None = None,
    *,
    higher_is_better: bool = True,
    confidence_level: float = 0.95,
    n_resamples: int = 10_000,
    min_samples: int = 3,
    random_seed: int = 0,
    measure: PerformanceMeasure = FINAL_VALUE,
) -> HyperparameterSliceReport | dict[tuple[Any, ...], HyperparameterSliceReport]:
    """Sensitivity curve for one hyperparameter: best-achievable vs. champion-pinned slice.

    Composes ``best_hypers`` twice -- once without ``vary`` to find the configuration
    every other axis is pinned at for the slice curve, and once with ``vary`` added to
    ``group_by`` to get each of its values' own best-achievable performance -- rather than
    computing any new statistics. The pinned slice itself is a plain per-value mean, since
    nothing is being selected there. Set ``higher_is_better=False`` for error-like metrics.
    """
    declared_axes = {axis.name for axis in dataset.dimensions.sweep_axes}
    group_keys = list(group_by or ())
    if vary not in declared_axes:
        raise ValueError(f"{vary!r} is not a declared swept hyperparameter")
    if vary in group_keys:
        raise ValueError(f"{vary!r} cannot be both varied and grouped by")

    champions = best_hypers(
        dataset,
        metric_name,
        group_by=group_keys,
        higher_is_better=higher_is_better,
        confidence_level=confidence_level,
        n_resamples=n_resamples,
        min_samples=min_samples,
        random_seed=random_seed,
        measure=measure,
    )
    profiles = best_hypers(
        dataset,
        metric_name,
        group_by=[*group_keys, vary],
        higher_is_better=higher_is_better,
        confidence_level=confidence_level,
        n_resamples=n_resamples,
        min_samples=min_samples,
        random_seed=random_seed,
        measure=measure,
    )
    records = _load_dataset_hyperparameter_records(dataset, sorted(declared_axes | set(group_keys)), metric_name, measure)

    if group_keys:
        assert isinstance(champions, dict)
        groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for record in records:
            group_key = tuple(record["hypers"].get(key) for key in group_keys)
            groups.setdefault(group_key, []).append(record)

        return {
            group_key: _slice_hypers_group(
                group_records,
                vary=vary,
                champion=champions[group_key],
                profile_by_value={key[-1]: report for key, report in profiles.items() if key[:-1] == group_key},
            )
            for group_key, group_records in groups.items()
        }

    assert isinstance(champions, HyperparameterConfigReport)
    return _slice_hypers_group(
        records,
        vary=vary,
        champion=champions,
        profile_by_value={key[0]: report for key, report in profiles.items()},
    )


def _slice_hypers_group(
    records: list[dict[str, Any]],
    *,
    vary: str,
    champion: HyperparameterConfigReport,
    profile_by_value: dict[Any, HyperparameterConfigReport],
) -> HyperparameterSliceReport:
    pinned = {key: value for key, value in champion.winning_config.items() if key != vary}
    matching = [record for record in records if all(record["hypers"].get(k) == v for k, v in pinned.items())]

    slice_by_value: dict[Any, list[float]] = {}
    for record in matching:
        slice_by_value.setdefault(record["hypers"][vary], []).append(record["value"])

    sorted_values = sorted(profile_by_value)
    best_performance = [profile_by_value[value].corrected_mean for value in sorted_values]
    slice_performance = [
        float(np.mean(slice_by_value[value])) if value in slice_by_value else None for value in sorted_values
    ]

    report = HyperparameterSliceReport(
        vary=vary,
        values=sorted_values,
        best_performance=best_performance,
        slice_performance=slice_performance,
    )

    return report


def cross_environment_hypers(
    dataset: ExperimentDataset,
    metric_name: str,
    group_by: Sequence[str] = (),
    *,
    higher_is_better: bool = True,
    confidence_level: float = 0.95,
    n_resamples: int = 10_000,
    min_samples: int = 3,
    random_seed: int = 0,
    measure: PerformanceMeasure = FINAL_VALUE,
) -> dict[tuple[Any, ...], HyperparameterConfigReport]:
    """Select one configuration per ``group_by`` combination for every environment at once.

    Each run scores its performance percentile in its environment: its place in the equal-weight mixture of
    every condition's runs there, over all configurations and seeds. A configuration's seed then scores its
    mean percentile over the environments, and the usual bias-corrected search runs on those scores. A seed
    that lacks any environment for a configuration is left out with every one of its runs.
    """
    environment = dataset.dimensions.environment
    condition = dataset.dimensions.condition
    if environment is None:
        raise ValueError("cross-environment selection needs a declared environment dimension")
    if environment in group_by:
        raise ValueError("cross-environment selection cannot group by the environment it selects across")
    declared_axes = {axis.name for axis in dataset.dimensions.sweep_axes}
    unit_axes = [*group_by, *sorted(declared_axes - set(group_by))]
    records = _load_dataset_hyperparameter_records(
        dataset, sorted({*unit_axes, environment, condition}), metric_name, measure
    )
    sign = 1.0 if higher_is_better else -1.0

    by_environment: dict[Any, list[dict[str, Any]]] = {}
    for record in records:
        by_environment.setdefault(record["hypers"][environment], []).append(record)
    units: dict[tuple[tuple[Any, ...], int], dict[Any, tuple[int, float]]] = {}
    for name, members in by_environment.items():
        references: dict[Any, list[float]] = {}
        for record in members:
            references.setdefault(record["hypers"][condition], []).append(sign * record["value"])
        scores = np.array([sign * record["value"] for record in members])
        percentiles = performance_percentiles(scores, [np.array(values) for values in references.values()])
        for record, percentile in zip(members, percentiles, strict=True):
            unit = (tuple(record["hypers"][axis] for axis in unit_axes), record["seed"])
            runs = units.setdefault(unit, {})
            if name in runs:
                cell = f"configuration {dict(zip(unit_axes, unit[0], strict=True))} in {name}"
                raise duplicate_seed_error(cell, unit[1], (runs[name][0], record["run_id"]))
            runs[name] = (record["run_id"], float(percentile))

    complete = {unit: runs for unit, runs in units.items() if len(runs) == len(by_environment)}
    incomplete = [run_id for unit, runs in units.items() if unit not in complete for run_id, _ in runs.values()]
    unit_runs = {min(run_id for run_id, _ in runs.values()): runs for runs in complete.values()}
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for (key, seed), runs in complete.items():
        hypers = dict(zip(unit_axes, key, strict=True))
        mean = float(np.mean([percentile for _, percentile in runs.values()]))
        record = {"run_id": min(run_id for run_id, _ in runs.values()), "seed": seed, "value": mean, "hypers": hypers}
        groups.setdefault(key[: len(group_by)], []).append(record)

    reports: dict[tuple[Any, ...], HyperparameterConfigReport] = {}
    for key, group_records in groups.items():
        report = _best_hypers_group(
            group_records,
            free_axes=unit_axes[len(group_by) :],
            higher_is_better=True,
            confidence_level=confidence_level,
            n_resamples=n_resamples,
            min_samples=min_samples,
            random_seed=random_seed,
            measure=measure,
        )
        left_out = [run_id for unit in report.unpaired_run_ids for run_id, _ in unit_runs[unit].values()]
        reports[key] = replace(report, unpaired_run_ids=tuple(sorted(left_out + incomplete)))
    return reports
