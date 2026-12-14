"""Share compiled XLA executables across test runs through a test-only persistent cache."""

import json
import os
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

_CACHE_ROOT = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
jax.config.update("jax_compilation_cache_dir", str(_CACHE_ROOT / "jax-tests" / "process-control"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_compilation_cache_max_size", 5 * 1024**3)

type Reset[State] = Callable[[jax.Array], tuple[State, jax.Array]]
type Step[State] = Callable[
    [State, jax.Array, jax.Array],
    tuple[State, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]],
]


@pytest.fixture
def assert_legacy_trace() -> Callable[..., list[dict[str, jax.Array]]]:
    def assert_trace[State](
        benchmark: str,
        reset: Reset[State],
        step: Step[State],
        ignored_info_fields: frozenset[str] = frozenset(),
    ) -> list[dict[str, jax.Array]]:
        fixture_path = Path(__file__).resolve().parent / "fixtures" / "control_slot_legacy" / f"{benchmark}.json"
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

    return assert_trace
