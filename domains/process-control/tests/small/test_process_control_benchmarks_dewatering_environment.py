import jax
import jax.numpy as jnp
import pytest
from process_control_benchmarks.dewatering.environment import _metrics, make_dewatering_environment


def test_dewatering_decisions_continue_without_reset() -> None:
    """Advance the same dewatering scenario across multiple environment decisions."""
    environment = make_dewatering_environment()
    params = environment.default_params()
    _, state = environment.reset(jax.random.key(0), params)
    action = jnp.asarray((0.5, 0.5))

    _, first_state, _, first_done, _ = environment.step(jax.random.key(1), state, action, params)
    _, second_state, _, second_done, second_info = environment.step(jax.random.key(2), first_state, action, params)

    assert not bool(first_done) and not bool(second_done)
    assert second_state.scenario_state.scenario.step_count == 2
    assert float(second_info["press_shortfall_volume"]) == 0.0


def test_dewatering_environment_declares_six_observations_and_two_actions() -> None:
    """The gymnax-compatible spaces retain the dewatering benchmark contract."""
    environment = make_dewatering_environment()

    assert environment.observation_space.shape == (6,)
    assert environment.action_space.shape == (2,)
    assert tuple(environment.observation_space.low) == (0.0,) * 6
    assert tuple(environment.observation_space.high) == (1.0,) * 6


def test_dewatering_cost_uses_interval_amounts() -> None:
    """Varying interval quantities are priced directly in the interval cost."""
    environment = make_dewatering_environment()
    constants = environment.default_params().constants
    sensors = {
        "dryness": jnp.asarray(0.5),
        "filtrate_tss": jnp.asarray(100.0),
        "filtrate_ideal": jnp.asarray(100.0),
        "polymer_dose": jnp.asarray(10.0),
        "tank_tss": jnp.asarray(100.0),
        "tank_volume": jnp.asarray(1.0),
        "throughput": jnp.asarray(2.0),
        "press_shortfall_volume": jnp.asarray(2.0),
        "cake_flow": jnp.asarray(0.4),
        "filtrate_flow": jnp.asarray(1.6),
        "overflow": jnp.asarray(0.2),
        "dryness_ideal": jnp.asarray(0.5),
        "polymer_mass": jnp.asarray(0.02),
        "cake_volume": jnp.asarray(0.02),
        "overflow_volume": jnp.asarray(0.01),
        "filtrate_solids_kg": jnp.asarray(0.16),
    }
    metrics = _metrics(sensors, constants, jnp.dtype(jnp.float32))
    expected = 5.0 * 0.02 + 80.0 * 0.02 + 15.0 * 0.01 + 1.0 * 0.16 + 15.0 * 2.0
    assert float(metrics.cost) == pytest.approx(expected)

    zero_amounts = {
        **sensors,
        "polymer_mass": jnp.asarray(0.0),
        "cake_volume": jnp.asarray(0.0),
        "overflow_volume": jnp.asarray(0.0),
        "filtrate_solids_kg": jnp.asarray(0.0),
        "press_shortfall_volume": jnp.asarray(0.0),
    }
    assert float(_metrics(zero_amounts, constants, jnp.dtype(jnp.float32)).cost) == 0.0
