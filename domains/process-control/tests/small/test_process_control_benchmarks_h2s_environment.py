import jax
import jax.numpy as jnp
from process_control_benchmarks.h2s_scrubber.config import H2SScrubberConfig
from process_control_benchmarks.h2s_scrubber.scenario import advance_scenario, initial_scenario_state


def test_h2s_scenario_is_keyed_and_reproducible() -> None:
    """Synthetic operation is deterministic for a repeated scenario key.

    Reusing a key preserves the sampled influent; a distinct key changes it.
    """
    config = H2SScrubberConfig()
    scenario = initial_scenario_state(jax.random.key(31))
    _, first = advance_scenario(config, scenario, jax.random.key(32))
    _, repeated = advance_scenario(config, scenario, jax.random.key(32))
    _, other = advance_scenario(config, scenario, jax.random.key(33))

    assert jnp.array_equal(first["gas_flow"], repeated["gas_flow"])
    assert jnp.array_equal(first["inlet_h2s"], repeated["inlet_h2s"])
    assert not jnp.array_equal(first["gas_flow"], other["gas_flow"])
