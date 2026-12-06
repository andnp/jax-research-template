import json
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import jax
import jax.numpy as jnp

State = TypeVar("State")
Reset = Callable[[jax.Array], tuple[State, jax.Array]]
Step = Callable[
    [State, jax.Array, jax.Array],
    tuple[State, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]],
]


def assert_legacy_trace(
    benchmark: str,
    reset: Reset[State],
    step: Step[State],
    ignored_info_fields: frozenset[str] = frozenset(),
) -> list[dict[str, jax.Array]]:
    fixture_path = Path(__file__).resolve().parents[1] / "fixtures" / "control_slot_legacy" / f"{benchmark}.json"
    trace = json.loads(fixture_path.read_text())
    state, _ = reset(jax.random.PRNGKey(trace["reset_seed"]))
    info_trace = []

    for index, expected in enumerate(trace["steps"]):
        state, observation, reward, done, info = step(
            state,
            jnp.asarray(expected["action"]),
            jax.random.PRNGKey(trace["step_seed_start"] + index),
        )
        expected_info = expected["info"]
        actual_info = {key: value for key, value in info.items() if key not in ignored_info_fields}

        assert jnp.array_equal(observation, jnp.asarray(expected["observation"]))
        assert jnp.array_equal(reward, jnp.asarray(expected["reward"]))
        assert jnp.array_equal(done, jnp.asarray(expected["done"]))
        assert actual_info.keys() == expected_info.keys()
        for key, expected_value in expected_info.items():
            assert jnp.array_equal(actual_info[key], jnp.asarray(expected_value))
        info_trace.append(info)

    return info_trace
