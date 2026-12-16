"""Run one batch of configs as a single compiled ``jit(vmap(train))``."""

from __future__ import annotations

import dataclasses
import os
import time
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from experiment_definition.metric import MetricSpec
from research_instrument.thinning import thin_metric

from .compilation_cache import configure_persistent_cache
from .config import _merge_traced, _split_traced, _walk
from .types import ChunkedTrain

configure_persistent_cache(os.environ)

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

type _Train[C] = Callable[[C, jax.Array], tuple[object, Mapping[str, jax.Array]]]

_DTYPES: dict[type, jax.typing.DTypeLike] = {bool: jnp.bool_, int: jnp.int32, float: jnp.float32}
_RUNNER_METRICS = ("runner/compile_seconds", "runner/execute_seconds")


@dataclasses.dataclass(frozen=True, slots=True)
class BatchTiming:
    """Wall seconds spent compiling a batch and running each chunk; a plain train has one chunk."""

    compile_seconds: float
    chunk_seconds: tuple[float, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class ChunkProgress:
    """A completed chunk of a chunked train; ``seconds`` is that chunk's wall time."""

    chunk: int
    chunks: int
    done_steps: int
    total_steps: int
    seconds: float


def _run_batch[C: DataclassInstance, S](
    train: _Train[C] | ChunkedTrain[C, S],
    metrics: Sequence[MetricSpec],
    configs: Sequence[C],
    seeds: Sequence[int],
    *,
    on_chunk: Callable[[ChunkProgress], None] | None = None,
    max_chunks: int | None = None,
) -> tuple[dict[str, np.ndarray], BatchTiming]:
    """Run every config with its seed in one ``jit(vmap(train))``; return each declared metric, run-major, and the timing.

    A :class:`ChunkedTrain` runs as one ``jit(vmap(start))`` and then one ``jit(vmap(advance))``
    call per chunk. With ``max_chunks`` it stops after that many chunks, and its outputs hold only those.

    The batch's own ``runner/compile_seconds`` and ``runner/execute_seconds`` are returned as
    scalars when declared.
    """
    if max_chunks is not None:
        if not isinstance(train, ChunkedTrain):
            raise ValueError("only a chunked train can stop after some chunks, so a plain train takes no max_chunks")
        if max_chunks < 1:
            raise ValueError(f"max_chunks must be at least 1, got {max_chunks}")
    if not configs:
        raise ValueError("a batch needs at least one config")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise TypeError(f"seeds must be integers, got {list(seeds)}")
    if len(configs) != len(seeds):
        raise ValueError(f"a batch needs one seed per config, got {len(configs)} configs and {len(seeds)} seeds")
    static, _ = _split_traced(configs[0])
    values = []
    for config in configs:
        other, traced = _split_traced(config)
        if other != static:
            raise ValueError(f"configs in one batch must differ only in traced fields; {_first_difference(static, other)} differs")
        values.append(traced)
    fixed: dict[str, object] = {}
    stacked: dict[str, object] = {}
    for path, field in _walk(static):
        column = [value[path] for value in values]
        if _is_uniform(column):
            _check_traced_values(column, path)
            fixed[path] = column[0]
        else:
            stacked[path] = _stack_values(column, field.default, path)
    static = _merge_traced(static, fixed)
    keys = jnp.stack([jax.random.PRNGKey(seed) for seed in seeds])
    for metric in metrics:
        if metric.name in _RUNNER_METRICS and (metric.every != 1 or metric.ema is not None):
            raise ValueError(f"metric {metric.name!r} is one value per batch, so it takes neither every nor ema")
    if isinstance(train, ChunkedTrain):
        return _run_chunked(train, metrics, static, stacked, keys, on_chunk, max_chunks=max_chunks)

    def one(traced: dict[str, jax.Array], key: jax.Array) -> dict[str, jax.Array]:
        _, emitted = train(_merge_traced(static, traced), key)
        return {metric.name: _record(metric, emitted) for metric in metrics if metric.name not in _RUNNER_METRICS}

    start = time.perf_counter()
    compiled = jax.jit(jax.vmap(one)).lower(stacked, keys).compile()
    compiled_at = time.perf_counter()
    outputs = {name: np.asarray(value) for name, value in jax.device_get(compiled(stacked, keys)).items()}
    execute_seconds = time.perf_counter() - compiled_at
    timing = BatchTiming(compile_seconds=compiled_at - start, chunk_seconds=(execute_seconds,))
    return outputs | _timings(metrics, timing.compile_seconds, execute_seconds), timing


def _run_chunked[C: DataclassInstance, S](
    train: ChunkedTrain[C, S],
    metrics: Sequence[MetricSpec],
    static: C,
    stacked: dict[str, object],
    keys: jax.Array,
    on_chunk: Callable[[ChunkProgress], None] | None,
    *,
    max_chunks: int | None = None,
) -> tuple[dict[str, np.ndarray], BatchTiming]:
    steps = train.steps(static)
    if steps % train.chunk:
        raise ValueError(f"a chunk of {train.chunk} steps must divide the run's {steps} steps")
    recorded = [metric for metric in metrics if metric.name not in _RUNNER_METRICS]
    for metric in recorded:
        if metric.ema is not None:
            raise ValueError(f"metric {metric.name!r} takes no ema in a chunked train, since each chunk would restart it")
        if train.chunk % metric.every:
            raise ValueError(f"metric {metric.name!r} keeps every {metric.every} steps, which must divide the {train.chunk}-step chunk")

    def begin(traced: dict[str, jax.Array], key: jax.Array):
        return train.start(_merge_traced(static, traced), key)

    def piece(traced: dict[str, jax.Array], state: S, first_step: jax.Array):
        state, emitted = train.advance(_merge_traced(static, traced), state, first_step)
        return state, {metric.name: _record(metric, emitted) for metric in recorded}

    start = time.perf_counter()
    state = jax.jit(jax.vmap(begin))(stacked, keys)
    # Donating the state lets each chunk reuse its buffers, so a large replay buffer is held once.
    advance = jax.jit(jax.vmap(piece, in_axes=(0, 0, None)), donate_argnums=1)
    compiled = advance.lower(stacked, state, jnp.zeros((), jnp.int32)).compile()
    compiled_at = time.perf_counter()
    pieces = []
    chunk_seconds = []
    chunks = steps // train.chunk
    stop = steps if max_chunks is None else min(steps, max_chunks * train.chunk)
    for index, first_step in enumerate(range(0, stop, train.chunk)):
        chunk_started = time.perf_counter()
        state, outputs = compiled(stacked, state, jnp.asarray(first_step, jnp.int32))
        pieces.append(jax.device_get(outputs))
        seconds = time.perf_counter() - chunk_started
        chunk_seconds.append(seconds)
        if on_chunk is not None:
            on_chunk(ChunkProgress(index + 1, chunks, first_step + train.chunk, steps, seconds))
    joined = {name: _join([np.asarray(piece[name]) for piece in pieces]) for name in pieces[0]}
    timing = BatchTiming(compile_seconds=compiled_at - start, chunk_seconds=tuple(chunk_seconds))
    return joined | _timings(metrics, timing.compile_seconds, time.perf_counter() - compiled_at), timing


def _join(pieces: Sequence[np.ndarray]) -> np.ndarray:
    """Per-step metrics, shaped (runs, steps), joined in time; a per-run metric, shaped (runs,), from the last chunk."""
    if pieces[0].ndim == 1:
        return pieces[-1]
    return np.concatenate(pieces, axis=1)


def _timings(metrics: Sequence[MetricSpec], compile_seconds: float, execute_seconds: float) -> dict[str, np.ndarray]:
    timings = {"runner/compile_seconds": compile_seconds, "runner/execute_seconds": execute_seconds}
    return {metric.name: np.asarray(timings[metric.name]) for metric in metrics if metric.name in timings}


def _check_traced_values(values: Sequence[object], path: str) -> None:
    structures = [jax.tree.structure(value) for value in values]
    if any(structure != structures[0] for structure in structures[1:]):
        raise ValueError("traced choices in one batch must have identical pytree structures")

    if not jax.config.x64_enabled and any(
        leaf.dtype == np.dtype(np.float64)
        for value in values
        for leaf in jax.tree.leaves(value)
        if isinstance(leaf, np.ndarray)
    ):
        raise ValueError(f"traced field {path!r} contains float64 arrays but jax_enable_x64 is disabled")


def _is_uniform(values: Sequence[object]) -> bool:
    """Whether every value equals the first: same pytree structure, and each leaf has the same dtype and contents."""
    first_leaves, first_tree = jax.tree.flatten(values[0])
    for value in values[1:]:
        leaves, tree = jax.tree.flatten(value)
        if tree != first_tree:
            return False
        for first, leaf in zip(first_leaves, leaves, strict=True):
            first_array, array = np.asarray(first), np.asarray(leaf)
            if first_array.dtype != array.dtype or not np.array_equal(first_array, array):
                return False
    return True


def _stack_values(values: Sequence[object], default: object, path: str) -> object:
    _check_traced_values(values, path)
    if isinstance(default, bool | int | float):
        return jnp.asarray(values, dtype=_DTYPES[type(default)])
    return jax.tree.map(_stack_tree_leaves, *values)


def _stack_tree_leaves(*leaves: object) -> jax.Array:
    return jnp.stack([jnp.asarray(leaf) for leaf in leaves])


def _record(metric: MetricSpec, emitted: Mapping[str, jax.Array]) -> jax.Array:
    """One run's declared metric: smoothed and thinned if per-step, as emitted if per-run."""
    if metric.name not in emitted:
        raise ValueError(f"metric {metric.name!r} is declared but not emitted; emitted metrics are {sorted([*emitted, *_RUNNER_METRICS])}")
    value = emitted[metric.name]
    if value.ndim > 0:
        return thin_metric(value, ema=metric.ema, every=metric.every)
    if metric.every != 1 or metric.ema is not None:
        raise ValueError(f"metric {metric.name!r} is one value per run, so it takes neither every nor ema")
    return value


def _first_difference(a: object, b: object, path: str = "") -> str | None:
    """The dotted path of the first field where two configs differ, or None if they are equal."""
    if dataclasses.is_dataclass(a) and not isinstance(a, type) and type(a) is type(b):
        for field in dataclasses.fields(a):
            found = _first_difference(getattr(a, field.name), getattr(b, field.name), f"{path}{field.name}.")
            if found is not None:
                return found
        return None
    return None if a == b else path.rstrip(".") or type(a).__name__
