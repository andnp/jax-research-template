"""Exact BSM1 control snapshots captured before the control-slot migration."""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from process_control.benchmarks.bsm1 import (
    BSM1_OPEN_LOOP_LAYER_TSS,
    bsm1_action_bounds,
    bsm1_combined_control,
    bsm1_long_term,
    bsm1_recycle_control,
    bsm1_reference_closed_loop,
    bsm1_sludge_control,
    bsm1_supervisory_control,
    make_bsm1_benchmark,
)
from process_control.benchmarks.bsm1_avn import BSM1AvNBenchmarkConfig, bsm1_avn_action_bounds, make_bsm1_avn_benchmark
from process_control.benchmarks.bsm1_avn_initial_state import BSM1AvNInitialState, avn_layout, seeded_reactors
from process_control.plants.activated_sludge import settled_state
from process_control.scenarios.tabular_influent import NO_RANDOMIZATION

_BASELINE_PATH = Path(__file__).with_name("bsm1_control_slot_baseline.json")


def _digest(value: object) -> str:
    hasher = hashlib.sha256()
    leaves, _ = jax.tree_util.tree_flatten_with_path(value)
    for path, leaf in leaves:
        if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key):
            leaf = jax.random.key_data(leaf)
        array = np.asarray(jax.device_get(leaf))
        hasher.update(jax.tree_util.keystr(path).encode())
        hasher.update(array.dtype.str.encode())
        hasher.update(repr(array.shape).encode())
        hasher.update(array.tobytes(order="C"))
    return hasher.hexdigest()


def _record(
    result: dict[str, str],
    prefix: str,
    state: object,
    observation: jax.Array,
    reward: jax.Array,
    done: jax.Array,
    info: Mapping[str, jax.Array],
) -> None:
    result[f"{prefix}/state"] = _digest(state)
    result[f"{prefix}/observation"] = _digest(observation)
    result[f"{prefix}/reward"] = _digest(reward)
    result[f"{prefix}/done"] = _digest(done)
    result[f"{prefix}/records"] = _digest(info)


def _capture_bsm1() -> dict[str, str]:
    builders = (
        ("reference", bsm1_reference_closed_loop),
        ("recycle", bsm1_recycle_control),
        ("combined", bsm1_combined_control),
        ("sludge", bsm1_sludge_control),
        ("supervisory", bsm1_supervisory_control),
        ("long_term", bsm1_long_term),
    )
    result: dict[str, str] = {}
    for config_index, (name, build_config) in enumerate(builders):
        config = build_config()
        reset, step = make_bsm1_benchmark(config)
        state, _ = reset(jax.random.key(700 + config_index))
        low, high = bsm1_action_bounds(config)
        low = jnp.asarray(low, dtype=jnp.float64)
        high = jnp.asarray(high, dtype=jnp.float64)
        for step_index, fraction in enumerate((0.25, 0.75)):
            action = low + (high - low) * fraction
            state, observation, reward, done, info = jax.jit(step)(
                state, action, jax.random.key(900 + config_index * 10 + step_index)
            )
            _record(result, f"bsm1/{name}/{step_index}", state, observation, reward, done, info)
    return result


def _capture_avn() -> dict[str, str]:
    reactors = jnp.asarray(seeded_reactors())
    layer_tss = jnp.asarray(BSM1_OPEN_LOOP_LAYER_TSS)
    settler = settled_state(avn_layout(), reactors, layer_tss)["settler"]
    initial_state = BSM1AvNInitialState(
        np.asarray(reactors), np.asarray(layer_tss), np.asarray(settler), np.asarray(0.0)
    )
    config = BSM1AvNBenchmarkConfig(initial_state=initial_state, influent=NO_RANDOMIZATION)
    reset, step = make_bsm1_avn_benchmark(config)
    state, _ = reset(jax.random.key(1700))
    low, high = bsm1_avn_action_bounds(config)
    action = jnp.asarray((2.0, 0.65, 0.0), dtype=jnp.float64)
    assert len(low) == len(high) == 3
    assert bool(jnp.all(action >= jnp.asarray(low))) and bool(jnp.all(action <= jnp.asarray(high)))

    result: dict[str, str] = {}
    for step_index in range(2):
        state, observation, reward, done, info = jax.jit(step)(state, action, jax.random.key(1800 + step_index))
        _record(result, f"avn/{step_index}", state, observation, reward, done, info)
    return result


def test_bsm1_and_avn_match_pre_migration_control_traces() -> None:
    """Fixed-seed state, observation, reward and records match the captured pre-migration values.

    `bsm1_control_slot_baseline.json` was generated on core commit 41264cd6 by hashing every
    pytree leaf from two fixed-action steps of each BSM1 preset and AvN's `[2.0, 0.65, 0.0]` trace.
    The AvN entries were regenerated at 2bbf41fe after three deliberate AvN changes: the temperature
    observation (8adca77d), the calendar-year levy (2f65b8cf) and the NOB inhibition fix (55ae0a81).
    """
    with jax.enable_x64(True):
        actual = _capture_bsm1() | _capture_avn()

    expected = json.loads(_BASELINE_PATH.read_text())
    assert actual == expected
