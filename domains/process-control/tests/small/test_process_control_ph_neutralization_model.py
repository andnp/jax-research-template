import jax
import jax.numpy as jnp
from process_control.integration_records import AdvanceStatus
from process_control_benchmarks.ph_neutralization.config import (
    HOURS_PER_MINUTE,
    PRESSURE_PA,
    PhNeutralizationConfig,
)
from process_control_benchmarks.ph_neutralization.model import _build_model
from process_control_benchmarks.ph_neutralization.model import _flow_sensor_high
from process_control_benchmarks.ph_neutralization.units import flow_lpm_to_m3h


def test_bound_flowsheet_initializes_and_advances_with_declared_pH_sensors() -> None:
    """
    The bound two-stage Flowsheet initializes and advances using instrument-produced pH readings.
    """
    config = PhNeutralizationConfig(
        flow_amplitude=0.0,
        acid_amplitude=0.0,
        flow_noise_std=0.0,
        ph_noise_std=0.0,
    )
    model = _build_model(config)
    params = model.default_params()
    high = flow_lpm_to_m3h(jnp.asarray(_flow_sensor_high(config)))
    flow = flow_lpm_to_m3h(jnp.asarray(config.mean_flow))
    alkalinity = jnp.asarray(config.alk_mean)
    exogenous = {
        "influent": {
            "flow": flow,
            "components": jnp.stack((alkalinity - config.acid_mean, alkalinity)),
            "temperature_k": jnp.asarray(config.temperature_k),
            "pressure_pa": jnp.asarray(PRESSURE_PA),
        },
        "temperature": jnp.asarray(config.temperature_k - 273.15),
    }

    handle, sensors, initial_status = model.init(jax.random.key(0), params, exogenous)
    _next_handle, next_sensors, status = model.step(
        handle,
        {"pump_1": jnp.asarray(0.5), "pump_2": jnp.asarray(0.2)},
        exogenous,
        jax.random.key(1),
        params,
    )

    assert initial_status.integration_status == AdvanceStatus.SUCCESS
    assert status.integration_status == AdvanceStatus.SUCCESS
    assert jnp.allclose(sensors["ph_1_reference"], 7.0, atol=1e-4)
    assert jnp.allclose(sensors["ph_2_reference"], 7.0, atol=1e-4)
    assert jnp.all((next_sensors["flow"] >= 0.0) & (next_sensors["flow"] <= high))
    assert jnp.all(jnp.isfinite(next_sensors["ph_2_reference"]))
    assert config.dt * HOURS_PER_MINUTE == model.control_period
    temperatures = [spec for spec in model.specs.exogenous if spec.shape is not None and spec.unit == "degC"]
    assert len(temperatures) == 1
    assert temperatures[0].name == "temperature"
    assert temperatures[0].target == "temperature_c"
