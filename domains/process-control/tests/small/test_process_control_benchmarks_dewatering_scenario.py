import jax
import jax.numpy as jnp
from process_control_benchmarks.dewatering.config import DewateringConfig
from process_control_benchmarks.dewatering.scenario import (
    DewateringScenarioState,
    advance_scenario,
    default_scenario_params,
    initial_scenario_state,
)


def test_dewatering_scenario_repeats_for_the_same_key() -> None:
    """A scenario step returns identical feeds and polymer demand for a fixed key."""
    config = DewateringConfig()
    params = default_scenario_params(config)
    state = initial_scenario_state()

    first = advance_scenario(config, params, state, jax.random.PRNGKey(4))
    second = advance_scenario(config, params, state, jax.random.PRNGKey(4))

    assert jnp.array_equal(first.feed_tss, second.feed_tss)
    assert jnp.array_equal(first.inflow, second.inflow)
    assert jnp.array_equal(first.state.log_polymer_demand, second.state.log_polymer_demand)


def test_dewatering_scenario_keeps_randomized_feeds_within_bounds() -> None:
    """Bounded drift keeps sludge concentration, flow, and polymer demand inside their declared ranges."""
    config = DewateringConfig(feed_tss_drift_scale=1_000.0, q_in_drift_scale=10.0, polymer_demand_drift_scale=1.0)
    params = default_scenario_params(config)
    keys = jax.random.split(jax.random.PRNGKey(7), 32)

    def advance(
        state: DewateringScenarioState, key: jax.Array
    ) -> tuple[DewateringScenarioState, tuple[jax.Array, jax.Array, jax.Array]]:
        result = advance_scenario(config, params, state, key)
        return result.state, (result.feed_tss, result.inflow, jnp.exp(result.state.log_polymer_demand))

    def scan_steps(
        state: DewateringScenarioState, step_keys: jax.Array
    ) -> tuple[DewateringScenarioState, tuple[jax.Array, jax.Array, jax.Array]]:
        return jax.lax.scan(advance, state, step_keys)

    _, (feed_tss, inflow, polymer_demand) = jax.jit(scan_steps)(initial_scenario_state(), keys)

    assert jnp.all((feed_tss >= config.feed_tss_min) & (feed_tss <= config.feed_tss_max))
    assert jnp.all((inflow >= config.q_in_min) & (inflow <= config.q_in_max))
    assert jnp.all((polymer_demand >= jnp.exp(-config.polymer_demand_clip)) & (polymer_demand <= jnp.exp(config.polymer_demand_clip)))
