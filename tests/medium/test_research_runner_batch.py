"""One batch of configs runs as a single jit(vmap(train)) and returns each declared metric per run."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from experiment_definition.experiment import Experiment
from experiment_definition.metric import MetricSpec
from research_runner.batch import ChunkProgress, _run_batch
from research_runner.config import _build_config, traced
from research_runner.types import ChunkedTrain


@dataclass(frozen=True)
class _Toy:
    scale: float = traced(1.0)
    count: int = traced(2)
    flag: bool = traced(False)
    steps: int = 3


@dataclass(frozen=True)
class _ArrayChoice:
    series: np.ndarray | None = traced(None)


@dataclass(frozen=True)
class _PytreeChoice:
    pair: tuple[np.ndarray, np.ndarray] | None = traced(None)


def _train(config: _Toy, key: jax.Array) -> tuple[object, dict[str, jax.Array]]:
    metrics = {
        "curve": jnp.arange(config.steps) * config.scale,
        "count": jnp.asarray(config.count),
        "flag": jnp.asarray(config.flag),
        "noise": jax.random.uniform(key),
    }
    return None, metrics


def _metrics(*names: str) -> tuple[MetricSpec, ...]:
    experiment = Experiment("batch")
    for name in names:
        experiment.add_metric(name)
    return experiment.metrics


def test_each_run_reads_its_own_traced_values() -> None:
    outputs, _ = _run_batch(_train, _metrics("curve", "count"), [_Toy(scale=1.0, count=2), _Toy(scale=2.0, count=5)], [0, 1])

    np.testing.assert_allclose(outputs["curve"], [[0.0, 1.0, 2.0], [0.0, 2.0, 4.0]])
    np.testing.assert_array_equal(outputs["count"], [2, 5])


def test_traced_values_keep_their_default_type() -> None:
    outputs, _ = _run_batch(_train, _metrics("curve", "count", "flag"), [_Toy(flag=True), _Toy()], [0, 1])

    assert (outputs["curve"].dtype, outputs["count"].dtype, outputs["flag"].dtype) == (np.float32, np.int32, np.bool_)
    np.testing.assert_array_equal(outputs["flag"], [True, False])


def test_only_declared_metrics_are_returned() -> None:
    outputs, _ = _run_batch(_train, _metrics("count"), [_Toy()], [0])

    assert set(outputs) == {"count"}


def test_a_run_is_reproduced_by_its_seed() -> None:
    first = _run_batch(_train, _metrics("noise"), [_Toy(), _Toy(), _Toy()], [7, 8, 7])[0]["noise"]

    assert first[0] == first[2]
    assert first[0] != first[1]


def test_a_declared_metric_that_is_not_emitted_names_the_emitted_ones() -> None:
    emitted = r"\['count', 'curve', 'flag', 'noise', 'runner/compile_seconds', 'runner/execute_seconds'\]"
    with pytest.raises(ValueError, match=rf"'loss' is declared but not emitted; emitted metrics are {emitted}"):
        _run_batch(_train, _metrics("loss"), [_Toy()], [0])


def test_configs_that_differ_outside_traced_fields_are_rejected() -> None:
    with pytest.raises(ValueError, match="steps differs"):
        _run_batch(_train, _metrics("count"), [_Toy(steps=3), _Toy(steps=4)], [0, 1])


def test_an_empty_batch_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one config"):
        _run_batch(_train, _metrics("count"), [], [])


@pytest.mark.parametrize("seed", [1.0, True])
def test_a_non_integer_seed_is_rejected(seed: int) -> None:
    with pytest.raises(TypeError, match="seeds must be integers"):
        _run_batch(_train, _metrics("count"), [_Toy()], [seed])


def test_a_seed_count_that_does_not_match_the_configs_is_rejected() -> None:
    with pytest.raises(ValueError, match="one seed per config, got 2 configs and 1 seeds"):
        _run_batch(_train, _metrics("count"), [_Toy(), _Toy()], [0])


def _declared(name: str, *, every: int = 1, ema: float | None = None) -> tuple[MetricSpec, ...]:
    return Experiment("batch").add_metric(name, every=every, ema=ema).metrics


def test_a_per_step_metric_keeps_one_value_in_every_n_steps() -> None:
    outputs, _ = _run_batch(_train, _declared("curve", every=2), [_Toy(steps=5)], [0])

    np.testing.assert_allclose(outputs["curve"], [[0.0, 2.0, 4.0]])


def test_a_per_step_metric_is_smoothed_before_it_is_thinned() -> None:
    outputs, _ = _run_batch(_train, _declared("curve", ema=0.5, every=2), [_Toy(steps=4)], [0])

    # z = 0.5 z + 0.5 x over x = 0, 1, 2, 3 gives 0, 0.5, 1.25, 2.125; steps 0 and 2 are kept.
    np.testing.assert_allclose(outputs["curve"], [[0.0, 1.25]])


@pytest.mark.parametrize(("every", "ema"), [(2, None), (1, 0.9)])
def test_a_per_run_value_takes_no_sampling(every: int, ema: float | None) -> None:
    with pytest.raises(ValueError, match="'count' is one value per run"):
        _run_batch(_train, _declared("count", every=every, ema=ema), [_Toy()], [0])


@pytest.mark.parametrize(("every", "ema"), [(2, None), (1, 0.9)])
def test_a_runner_timing_takes_no_sampling(every: int, ema: float | None) -> None:
    with pytest.raises(ValueError, match="'runner/execute_seconds' is one value per batch"):
        _run_batch(_train, _declared("runner/execute_seconds", every=every, ema=ema), [_Toy()], [0])


def test_declared_runner_timings_are_returned_as_batch_scalars() -> None:
    outputs, _ = _run_batch(_train, _metrics("count", "runner/compile_seconds", "runner/execute_seconds"), [_Toy(), _Toy()], [0, 1])

    assert outputs["runner/compile_seconds"].shape == ()
    assert outputs["runner/compile_seconds"] > 0
    assert outputs["runner/execute_seconds"] > 0


def test_undeclared_runner_timings_are_dropped() -> None:
    outputs, _ = _run_batch(_train, _metrics("count", "runner/execute_seconds"), [_Toy()], [0])

    assert set(outputs) == {"count", "runner/execute_seconds"}


def test_an_unknown_runner_metric_is_not_emitted() -> None:
    with pytest.raises(ValueError, match="'runner/steps_per_second' is declared but not emitted"):
        _run_batch(_train, _metrics("runner/steps_per_second"), [_Toy()], [0])


def test_float64_array_choices_require_x64_and_preserve_dtype() -> None:
    """Float64 choice data is rejected when JAX would truncate it and retained when x64 is enabled."""
    original_x64 = jax.config.x64_enabled
    choices = {"series": {"first": np.array([1.25, 2.5], dtype=np.float64)}}
    config = _build_config(_ArrayChoice(), choices, {"series": "first"})

    def train(config: _ArrayChoice, key: jax.Array) -> tuple[None, dict[str, jax.Array]]:
        del key
        if config.series is None:
            raise ValueError("series choice was not applied")
        return None, {"series": jnp.sum(config.series)}

    try:
        jax.config.update("jax_enable_x64", False)
        with pytest.raises(ValueError, match="traced field 'series'.*jax_enable_x64 is disabled"):
            _run_batch(train, _metrics("series"), [config], [0])
        assert jax.config.x64_enabled is False

        jax.config.update("jax_enable_x64", True)
        output = _run_batch(train, _metrics("series"), [config], [0])[0]["series"]
        assert output.dtype == np.float64
        np.testing.assert_array_equal(output, [3.75])
    finally:
        jax.config.update("jax_enable_x64", original_x64)


def test_array_pytree_choices_stack_per_run() -> None:
    """Named tuple choices become per-run traced values without flattening their structure."""
    choices = {
        "pair": {
            "first": (np.array([1.0, 2.0], dtype=np.float32), np.array([3.0], dtype=np.float32)),
            "second": (np.array([4.0, 5.0], dtype=np.float32), np.array([6.0], dtype=np.float32)),
        }
    }
    configs = [_build_config(_PytreeChoice(), choices, {"pair": name}) for name in ("first", "second")]

    def train(config: _PytreeChoice, key: jax.Array) -> tuple[None, dict[str, jax.Array]]:
        del key
        if config.pair is None:
            raise ValueError("pair choice was not applied")
        return None, {"total": jnp.sum(config.pair[0]) + jnp.sum(config.pair[1])}

    output = _run_batch(train, _metrics("total"), configs, [0, 1])[0]["total"]

    np.testing.assert_array_equal(output, [6.0, 15.0])


def test_a_uniform_traced_field_reaches_train_as_a_python_value() -> None:
    """A traced field equal across the batch is concrete at trace time; a field that varies is a tracer."""
    seen: dict[str, bool] = {}

    def train(config: _Toy, key: jax.Array) -> tuple[None, dict[str, jax.Array]]:
        del key
        seen["scale"] = isinstance(config.scale, jax.core.Tracer)
        seen["count"] = isinstance(config.count, jax.core.Tracer)
        return None, {"count": jnp.asarray(config.count)}

    _run_batch(train, _metrics("count"), [_Toy(scale=1.0, count=2), _Toy(scale=1.0, count=5)], [0, 1])

    assert seen == {"scale": False, "count": True}


def test_a_batch_with_a_uniform_field_matches_each_config_run_alone() -> None:
    """Sharing a uniform traced field across the batch gives each run the metrics it gets when run alone."""
    metrics = _metrics("curve", "count", "noise")
    configs = [_Toy(scale=2.0, count=2), _Toy(scale=2.0, count=5)]

    batched, _ = _run_batch(_train, metrics, configs, [0, 1])

    for index, config in enumerate(configs):
        alone, _ = _run_batch(_train, metrics, [config], [index])
        for name in ("curve", "count", "noise"):
            np.testing.assert_allclose(batched[name][index], alone[name][0])


def test_a_uniform_pytree_choice_reaches_train_with_concrete_arrays() -> None:
    """A pytree choice shared by every run is applied as concrete arrays, with its structure intact."""
    choices = {"pair": {"first": (np.array([1.0, 2.0], dtype=np.float32), np.array([3.0], dtype=np.float32))}}
    configs = [_build_config(_PytreeChoice(), choices, {"pair": "first"}) for _ in range(2)]
    seen: list[bool] = []

    def train(config: _PytreeChoice, key: jax.Array) -> tuple[None, dict[str, jax.Array]]:
        del key
        if config.pair is None:
            raise ValueError("pair choice was not applied")
        seen.append(isinstance(config.pair[0], jax.core.Tracer))
        return None, {"total": jnp.sum(config.pair[0]) + jnp.sum(config.pair[1])}

    output = _run_batch(train, _metrics("total"), configs, [0, 1])[0]["total"]

    assert seen and not any(seen)
    np.testing.assert_array_equal(output, [6.0, 6.0])


def _start(config: _Toy, key: jax.Array):
    del config
    return key, jnp.zeros((), jnp.float32)


def _advance_by(steps: int):
    def advance(config: _Toy, state: tuple[jax.Array, jax.Array], first_step: jax.Array):
        def body(carry: tuple[jax.Array, jax.Array], step: jax.Array):
            key, total = carry
            key, draw = jax.random.split(key)
            total = total + step * config.scale + jax.random.uniform(draw)
            return (key, total), total

        state, curve = jax.lax.scan(body, state, first_step + jnp.arange(steps))
        return state, {"curve": curve, "count": jnp.asarray(config.count)}

    return advance


def _whole(config: _Toy, key: jax.Array):
    return _advance_by(config.steps)(config, _start(config, key), jnp.zeros((), jnp.int32))


def _chunked(chunk: int):
    return ChunkedTrain(start=_start, advance=_advance_by(chunk), steps=lambda config: config.steps, chunk=chunk)


class TestChunkedTrain:
    def test_chunks_reproduce_the_one_call_run(self) -> None:
        """Carried state, step numbering, thinning and per-run metrics match one uninterrupted call exactly."""
        experiment = Experiment("batch")
        experiment.add_metric("curve", every=2)
        experiment.add_metric("count")
        configs = [_Toy(scale=1.0, count=2, steps=8), _Toy(scale=3.0, count=5, steps=8)]

        whole, _ = _run_batch(_whole, experiment.metrics, configs, [0, 1])
        chunked, _ = _run_batch(_chunked(4), experiment.metrics, configs, [0, 1])

        assert chunked["curve"].shape == (2, 4)
        np.testing.assert_array_equal(chunked["curve"], whole["curve"])
        np.testing.assert_array_equal(chunked["count"], whole["count"])

    def test_a_chunk_must_divide_the_run(self) -> None:
        """A run that ends partway through a chunk is refused rather than silently cut short."""
        with pytest.raises(ValueError, match="a chunk of 3 steps must divide the run's 8 steps"):
            _run_batch(_chunked(3), _metrics("curve"), [_Toy(steps=8)], [0])

    def test_a_kept_step_interval_must_divide_the_chunk(self) -> None:
        """Thinning restarts at each chunk, so an interval that straddles chunks would keep the wrong steps."""
        experiment = Experiment("batch")
        experiment.add_metric("curve", every=3)
        with pytest.raises(ValueError, match="'curve' keeps every 3 steps, which must divide the 4-step chunk"):
            _run_batch(_chunked(4), experiment.metrics, [_Toy(steps=8)], [0])

    def test_a_smoothed_metric_is_refused(self) -> None:
        """Each chunk would restart the moving average from zero."""
        experiment = Experiment("batch")
        experiment.add_metric("curve", ema=0.9)
        with pytest.raises(ValueError, match="'curve' takes no ema in a chunked train"):
            _run_batch(_chunked(4), experiment.metrics, [_Toy(steps=8)], [0])

    def test_max_chunks_stops_after_that_many_chunks(self) -> None:
        """A three-chunk run capped at two runs two chunks and returns only their steps."""
        reported: list[ChunkProgress] = []

        outputs, timing = _run_batch(_chunked(2), _metrics("curve"), [_Toy(steps=6)], [0], on_chunk=reported.append, max_chunks=2)

        assert len(timing.chunk_seconds) == 2
        assert [p.chunk for p in reported] == [1, 2]
        assert outputs["curve"].shape == (1, 4)

    def test_max_chunks_beyond_the_run_runs_every_chunk(self) -> None:
        """A cap larger than the run's chunk count changes nothing."""
        outputs, timing = _run_batch(_chunked(2), _metrics("curve"), [_Toy(steps=6)], [0], max_chunks=10)

        assert len(timing.chunk_seconds) == 3
        assert outputs["curve"].shape == (1, 6)

    @pytest.mark.parametrize("max_chunks", [0, -1])
    def test_max_chunks_below_one_is_rejected(self, max_chunks: int) -> None:
        """A chunked train must run at least one chunk."""
        with pytest.raises(ValueError, match=f"max_chunks must be at least 1, got {max_chunks}"):
            _run_batch(_chunked(2), _metrics("curve"), [_Toy(steps=6)], [0], max_chunks=max_chunks)

    def test_max_chunks_is_rejected_for_a_plain_train(self) -> None:
        """A plain train runs in one call and cannot stop early."""
        with pytest.raises(ValueError, match="only a chunked train can stop after some chunks"):
            _run_batch(_train, _metrics("count"), [_Toy()], [0], max_chunks=1)


def test_each_chunk_reports_progress_as_it_completes() -> None:
    """A three-chunk run reports chunks 1 to 3 in order, with the steps done so far against the total."""
    reported: list[ChunkProgress] = []

    _run_batch(_chunked(2), _metrics("curve"), [_Toy(steps=6)], [0], on_chunk=reported.append)

    assert [(p.chunk, p.chunks, p.done_steps, p.total_steps) for p in reported] == [(1, 3, 2, 6), (2, 3, 4, 6), (3, 3, 6, 6)]
    assert all(p.seconds >= 0 for p in reported)


def test_a_plain_train_never_reports_progress() -> None:
    """A plain train has no chunk boundaries, so the progress callback is never called."""
    reported: list[ChunkProgress] = []

    _run_batch(_train, _metrics("count"), [_Toy()], [0], on_chunk=reported.append)

    assert reported == []


def test_a_chunked_train_times_its_compile_and_each_chunk() -> None:
    """A run of three chunks reports one compile span and one wall time per chunk call."""
    _, timing = _run_batch(_chunked(2), _metrics("curve"), [_Toy(steps=6)], [0])

    assert timing.compile_seconds >= 0
    assert len(timing.chunk_seconds) == 3
    assert all(seconds >= 0 for seconds in timing.chunk_seconds)


def test_a_plain_train_times_one_execution_span() -> None:
    """A plain train has no chunks, so its single execute span is the only chunk entry."""
    _, timing = _run_batch(_train, _metrics("count"), [_Toy()], [0])

    assert timing.compile_seconds >= 0
    assert len(timing.chunk_seconds) == 1
