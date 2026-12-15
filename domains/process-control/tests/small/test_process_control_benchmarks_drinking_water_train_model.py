import jax
import jax.numpy as jnp
from process_control_benchmarks.drinking_water_train.config import DrinkingWaterTrainConfig
from process_control_benchmarks.drinking_water_train.environment import make_drinking_water_environment
from process_control_benchmarks.drinking_water_train.scenario import default_scenario_params, initial_exogenous


def test_bound_train_steps_with_declared_sensors() -> None:
    """The bound treatment train advances and returns finite named readings."""
    config = DrinkingWaterTrainConfig()
    environment = make_drinking_water_environment(config)
    params = environment.default_params()
    handle, sensors, status = environment.model.init(
        jax.random.PRNGKey(0),
        params.model_params,
        initial_exogenous(config, params.scenario_params),
    )

    next_handle, next_sensors, next_status = environment.model.step(
        handle,
        {"coagulant_dose": jnp.asarray(24.0), "backwash": jnp.asarray(0.0), "chlorine_dose": jnp.asarray(2.5)},
        initial_exogenous(config, default_scenario_params(config)),
        jax.random.PRNGKey(1),
        params.model_params,
    )

    assert status.plant_valid
    assert next_status.plant_valid
    assert jnp.isfinite(sensors["permeate_volume"])
    assert next_sensors["permeate_flow"] > 0.0
    assert next_sensors["post_coag_tss"] < sensors["post_coag_tss"] + 1e-6
    assert jnp.isfinite(next_sensors["cl2_ideal"])
    assert next_handle is not None
