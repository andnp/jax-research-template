from dataclasses import replace

import jax
import jax.numpy as jnp
from process_control_benchmarks.h2s_scrubber.config import H2SScenario, H2SScrubberConfig
from process_control_benchmarks.h2s_scrubber.scenario import (
    H2SScrubberScenarioState,
    advance_scenario,
    initial_scenario_state,
)


def test_synthetic_scrubber_scenario_repeats_with_the_same_seed():
    """Repeat a synthetic gas sample from the same seed.

    Gas flow and concentration remain inside the configured source ranges.
    """
    config = H2SScrubberConfig()
    first, first_exogenous = advance_scenario(config, initial_scenario_state(jax.random.key(61)), jax.random.key(62))
    second, second_exogenous = advance_scenario(config, initial_scenario_state(jax.random.key(61)), jax.random.key(62))

    assert first.step_count == second.step_count == 1
    assert first_exogenous.keys() == second_exogenous.keys()
    for name in first_exogenous:
        assert jax.numpy.array_equal(first_exogenous[name], second_exogenous[name])
    assert config.gas_source.min_gas_flow <= first_exogenous["gas_flow"] <= config.gas_source.max_gas_flow
    assert config.gas_source.min_h2s_ppm <= first_exogenous["inlet_h2s"] <= config.gas_source.max_h2s_ppm


def test_load_shift_doubles_h2s_mass_load_without_changing_gas_flow():
    """Double pollutant load without changing gas flow.

    The load-shift scenario scales concentration and clips at the source limit.
    """
    nominal = H2SScrubberConfig()
    shifted = replace(nominal, scenario=H2SScenario.LOAD_SHIFT)
    state = replace(initial_scenario_state(jax.random.key(71)), step_count=jnp.asarray(2_000))
    _, base = advance_scenario(nominal, state, jax.random.key(72))
    _, load_shift = advance_scenario(shifted, state, jax.random.key(72))

    assert jnp.array_equal(load_shift["gas_flow"], base["gas_flow"])
    assert jnp.allclose(load_shift["gas_flow"] * load_shift["inlet_h2s"], 2.0 * base["gas_flow"] * base["inlet_h2s"])


def test_load_shift_clips_concentration_at_the_configured_gas_range():
    """Keep shifted concentration within the source range.

    Large load multipliers saturate at the configured H2S maximum.
    """
    config = replace(H2SScrubberConfig(), scenario=H2SScenario.LOAD_SHIFT)
    initial = initial_scenario_state(jax.random.key(81))

    def broadcast(value: jax.Array) -> jax.Array:
        return jnp.broadcast_to(value, (64, *value.shape))

    states = jax.tree.map(broadcast, initial)
    keys = jax.random.split(jax.random.key(82), 64)

    def advance(state: H2SScrubberScenarioState, key: jax.Array):
        return advance_scenario(config, state, key)

    _, exogenous = jax.vmap(advance)(states, keys)

    assert jnp.all(exogenous["inlet_h2s"] <= config.gas_source.max_h2s_ppm)
