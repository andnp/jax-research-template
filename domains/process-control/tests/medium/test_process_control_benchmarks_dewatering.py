import jax
import jax.numpy as jnp
from process_control.integration_records import AdvanceStatus
from process_control_benchmarks.dewatering.config import DewateringConfig
from process_control_benchmarks.dewatering.model import ATMOSPHERIC_PRESSURE_PA, TEMPERATURE_K, build_dewatering_model


def test_dewatering_bound_model_advances_with_declared_sensors() -> None:
    """A bound press step succeeds and returns its outlet measurements as sensors."""
    config = DewateringConfig(filtrate_noise_std=0.0, dryness_noise_std=0.0)
    model = build_dewatering_model(config)
    params = model.default_params()
    exogenous = {
        "feed": {
            "flow": jnp.asarray(config.q_in_mean),
            "components": jnp.asarray([config.feed_tss_mean]),
            "temperature_k": jnp.asarray(TEMPERATURE_K),
            "pressure_pa": jnp.asarray(ATMOSPHERIC_PRESSURE_PA),
        },
        "polymer_demand": jnp.asarray(1.0),
        "temperature": jnp.asarray(TEMPERATURE_K),
    }
    handle, _, initial_status = model.init(jax.random.PRNGKey(0), params, exogenous)

    _, sensors, status = model.step(
        handle,
        {"polymer_dose": jnp.asarray(90.0), "belt_flow": jnp.asarray(25.0)},
        exogenous,
        jax.random.PRNGKey(1),
        params,
    )

    assert initial_status.integration_status == AdvanceStatus.SUCCESS
    assert status.integration_status == AdvanceStatus.SUCCESS
    assert sensors["throughput"] > 0.0
    assert sensors["filtrate_ideal"] >= 0.0
    assert jnp.isfinite(sensors["tank_volume"])
