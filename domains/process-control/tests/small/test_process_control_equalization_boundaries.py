import jax
import jax.numpy as jnp
from process_control.integration_records import AdvanceStatus
from process_control_benchmarks.equalization_tank import EqualizationTankConfig, make_equalization_environment


def test_equalization_capacity_and_minimum_interlock_remain_physical() -> None:
    """Capacity overflow and the minimum wet-volume interlock preserve tank limits.

    Fixed inflow and noise-free sensors isolate the two physical boundary transitions.
    """
    capacity_env = make_equalization_environment(
        EqualizationTankConfig(
            level_noise_std=0.0,
            diurnal_amplitude=0.0,
            min_flow=75.0,
            max_flow=75.0,
            demand_noise_std=0.0,
            drift_scale=0.0,
        )
    )
    capacity_params = capacity_env.default_params()
    _, capacity_state = capacity_env.reset(jax.random.key(80), capacity_params)
    capacity_step = jax.jit(capacity_env.step)
    overflow = jnp.asarray(0.0)
    for index in range(16):
        _, capacity_state, _, _, info = capacity_step(
            jax.random.fold_in(jax.random.key(81), index),
            capacity_state,
            jnp.asarray((0.0,)),
            capacity_params,
        )
        overflow = jnp.maximum(overflow, info["overflow_flow"])
        assert info["true_level"] <= capacity_env.config.tank_max_level + 1e-6
        assert info["integration_status"] == 0
        if info["overflow_flow"] > 0.0:
            assert info["overflow_penalty"] > 0.0
    assert overflow > 0.0

    minimum_env = make_equalization_environment(
        EqualizationTankConfig(
            mean_flow=0.001,
            level_noise_std=0.0,
            diurnal_amplitude=0.0,
            min_flow=0.001,
            max_flow=0.001,
            demand_noise_std=0.0,
            drift_scale=0.0,
            pump_max_ramp_rate=1_000.0,
        )
    )
    minimum_params = minimum_env.default_params()
    _, minimum_state = minimum_env.reset(jax.random.key(82), minimum_params)
    minimum_step = jax.jit(minimum_env.step)
    reached_interlock = False
    for index in range(8):
        action = 149.999 if index < 4 else 150.0 if index == 4 else 0.0
        _, minimum_state, _, _, info = minimum_step(
            jax.random.fold_in(jax.random.key(83), index),
            minimum_state,
            jnp.asarray((action,)),
            minimum_params,
        )
        if info["unmet_outlet_flow"] > 0.0:
            assert info["integration_status"] == AdvanceStatus.SUCCESS
            event_tolerance = (
                minimum_env.config.wet_volume_m3 + minimum_env.config.min_flow * minimum_env.config.dt
            ) / minimum_env.config.tank_area + 1e-8
            assert info["true_level"] <= event_tolerance
            assert info["unmet_outlet_flow"] > 0.0
            assert info["unmet_outlet_penalty"] > 0.0
            assert info["unmet_outlet_penalty"] == jnp.asarray(
                minimum_env.config.unmet_outlet_penalty
                * (info["unmet_outlet_flow"] / minimum_env.config.pump_max_flow) ** 2
            )
            reached_interlock = True
            break
        assert info["integration_status"] == AdvanceStatus.SUCCESS
    assert reached_interlock
