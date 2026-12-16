import jax
from process_control_benchmarks.h2s_scrubber.config import H2SScrubberConfig
from process_control_benchmarks.h2s_scrubber.scenario import advance_scenario, initial_scenario_state


def test_synthetic_scrubber_scenario_repeats_with_the_same_seed():
    """The synthetic gas trajectory is reproducible and stays within configured ranges."""
    config = H2SScrubberConfig()
    first, first_exogenous = advance_scenario(config, initial_scenario_state(jax.random.key(61)), jax.random.key(62))
    second, second_exogenous = advance_scenario(config, initial_scenario_state(jax.random.key(61)), jax.random.key(62))

    assert first.step_count == second.step_count == 1
    assert first_exogenous.keys() == second_exogenous.keys()
    for name in first_exogenous:
        assert jax.numpy.array_equal(first_exogenous[name], second_exogenous[name])
    assert config.gas_source.min_gas_flow <= first_exogenous["gas_flow"] <= config.gas_source.max_gas_flow
    assert config.gas_source.min_h2s_ppm <= first_exogenous["inlet_h2s"] <= config.gas_source.max_h2s_ppm
