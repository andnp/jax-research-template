import jax
import jax.numpy as jnp
import pytest
from process_control.conservation.balance import check_conservation
from process_control_benchmarks.equalization_tank import EqualizationTankConfig, make_equalization_environment


def test_equalization_starves_then_refills_across_two_interval_decisions() -> None:
    """Drain the available 15 m³, then refill 30 m³ and spill the remaining 7.5 m³.

    The final overflow rate would overstate the spill if applied to the whole decision.
    """
    config = EqualizationTankConfig(
        tank_min_level=2.0, tank_max_level=2.5, tank_area=60.0,
        min_flow=75.0, max_flow=75.0, mean_flow=75.0,
        pump_max_ramp_rate=1e6, decision_intervals=2, dt=0.25,
    )
    env = make_equalization_environment(config)
    params = env.default_params()
    _, state = env.reset(jax.random.key(201), params)
    step = jax.jit(env.step)
    _, state, _, done, drain = step(jax.random.key(202), state, jnp.array([150.0]), params)
    assert not done
    _, _, _, done, refill = step(jax.random.key(203), state, jnp.array([0.0]), params)
    assert not done
    assert drain["unmet_outlet_volume"] > 0
    assert float(drain["outlet_volume"]) == pytest.approx(52.5, abs=2e-4)
    assert float(refill["overflow_volume"]) == pytest.approx(7.5, abs=2e-4)
    assert float(refill["outlet_volume"]) == pytest.approx(0.0, abs=2e-4)

    def series(name: str):
        return jnp.stack((drain[name], refill[name]))

    inventory = jnp.append(135.0, series("true_level") * config.tank_area)
    valid = series("plant_valid") & ~series("held_last_good") & series("sensors_valid") & series("exogenous_valid")
    transfers = {"inlet": series("inlet_volume"), "draw": -series("outlet_volume")}
    balance = check_conservation(inventory, {**transfers, "spill": -series("overflow_volume")}, valid=valid, atol=2e-4)
    assert balance.passed.all()
    endpoint = -series("overflow_flow") * config.dt * config.decision_intervals
    wrong = check_conservation(inventory, {**transfers, "spill": endpoint}, valid=valid, atol=2e-4)
    assert not wrong.passed[1]
