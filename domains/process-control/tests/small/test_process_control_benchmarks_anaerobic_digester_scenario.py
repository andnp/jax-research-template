import jax
import jax.numpy as jnp
from process_control_benchmarks.anaerobic_digester.config import AnaerobicDigesterConfig
from process_control_benchmarks.anaerobic_digester.scenario import (
    AnaerobicDigesterScenarioState,
    advance_scenario,
    default_scenario_params,
    initial_scenario_state,
)


def test_feed_cod_scenario_is_seeded_and_bounded() -> None:
    """Feed strength repeats for the same seed and stays within configured bounds."""
    config = AnaerobicDigesterConfig()
    params = default_scenario_params(config)
    state = initial_scenario_state()
    first = advance_scenario(config, params, state, jax.random.PRNGKey(9))
    repeated = advance_scenario(config, params, state, jax.random.PRNGKey(9))

    assert jnp.array_equal(first[1]["feed_cod"], repeated[1]["feed_cod"])
    assert config.feed_cod_min <= first[2] <= config.feed_cod_max
    assert first[0].step_count == 1


def test_feed_cod_drift_stays_clipped_over_short_scan() -> None:
    """A short scenario scan preserves the bounded COD stream contract."""
    config = AnaerobicDigesterConfig(feed_cod_drift_scale=5_000.0)
    params = default_scenario_params(config)
    keys = jax.random.split(jax.random.PRNGKey(3), 32)

    def advance(state: AnaerobicDigesterScenarioState, key: jax.Array):
        next_state, exogenous, _ = advance_scenario(config, params, state, key)
        return next_state, exogenous["feed_cod"]

    _, feed_cod = jax.jit(lambda: jax.lax.scan(advance, initial_scenario_state(), keys))()

    assert jnp.all(feed_cod >= config.feed_cod_min)
    assert jnp.all(feed_cod <= config.feed_cod_max)
