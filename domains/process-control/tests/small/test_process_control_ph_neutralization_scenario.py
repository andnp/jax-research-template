import jax
import jax.numpy as jnp
from process_control.disturbances.generator import DisturbanceState
from process_control.integration_records import AdvanceStatus
from process_control.model import StepStatus
from process_control.scenarios import pulse_train
from process_control_benchmarks.ph_neutralization.config import PhNeutralizationConfig
from process_control_benchmarks.ph_neutralization.model import _flow_sensor_high
from process_control_benchmarks.ph_neutralization.scenario import (
    PhMetrics,
    PhScenarioParams,
    PhScenarioState,
    _scenario_step,
)
from process_control_benchmarks.ph_neutralization.units import flow_lpm_to_m3h


def test_scenario_key_reproduces_one_stream_draw_and_changes_another() -> None:
    """
    Scenario streams are reproducible for a fixed key and vary across independent keys.
    """
    config = PhNeutralizationConfig()
    params = PhScenarioParams(
        mean_flow=jnp.asarray(config.mean_flow),
        flow_amplitude=jnp.asarray(config.flow_amplitude),
        min_flow=jnp.asarray(config.min_flow),
        max_flow=jnp.asarray(config.max_flow),
        flow_drift_scale=jnp.asarray(config.flow_drift_scale),
        flow_drift_clip=jnp.asarray(config.flow_drift_clip),
        acid_mean=jnp.asarray(config.acid_mean),
        acid_amplitude=jnp.asarray(config.acid_amplitude),
        acid_min=jnp.asarray(config.acid_min),
        acid_max=jnp.asarray(config.acid_max),
        acid_drift_scale=jnp.asarray(config.acid_drift_scale),
        acid_drift_clip=jnp.asarray(config.acid_drift_clip),
        alk_mean=jnp.asarray(config.alk_mean),
        alk_min=jnp.asarray(config.alk_min),
        alk_max=jnp.asarray(config.alk_max),
        alk_drift_scale=jnp.asarray(config.alk_drift_scale),
        alk_drift_clip=jnp.asarray(config.alk_drift_clip),
    )
    state = PhScenarioState(
        step_count=jnp.asarray(0, dtype=jnp.int32),
        flow_drift=jnp.asarray(0.0),
        acid_drift=jnp.asarray(0.0),
        alk_drift=jnp.asarray(0.0),
        flow_slug=pulse_train.reset(),
        acid_slug=pulse_train.reset(),
        disturbance_state=DisturbanceState.create(config.disturbance_specs, jax.random.key(0), config.disturbance_slot_count),
        initial_status=StepStatus(
            integration_status=jnp.asarray(AdvanceStatus.SUCCESS, dtype=jnp.int32),
            reason=jnp.asarray(0, dtype=jnp.int32),
            event_index=jnp.asarray(-1, dtype=jnp.int32),
            completed_time_h=jnp.asarray(0.0),
            retries=jnp.asarray(0, dtype=jnp.int32),
            segments=jnp.asarray(0, dtype=jnp.int32),
            location_iterations=jnp.asarray(0, dtype=jnp.int32),
            transitions=jnp.asarray(0, dtype=jnp.int32),
            plant_valid=jnp.asarray(True),
            sensors_valid=jnp.asarray(True),
            exogenous_valid=jnp.asarray(True),
            exogenous_in_range=jnp.asarray(True),
            held_last_good=jnp.asarray(False),
        ),
        last_observation=jnp.zeros((5,)),
        last_metrics=PhMetrics.zeros(jnp.float32),
    )

    ceiling = flow_lpm_to_m3h(jnp.asarray(_flow_sensor_high(config)))
    first = _scenario_step(config, params, state, jax.random.key(1), ceiling)
    repeated = _scenario_step(config, params, state, jax.random.key(1), ceiling)
    distinct = _scenario_step(config, params, state, jax.random.key(2), ceiling)

    assert jnp.array_equal(first[1]["influent"]["flow"], repeated[1]["influent"]["flow"])
    assert jnp.array_equal(first[1]["influent"]["components"], repeated[1]["influent"]["components"])
    assert not jnp.array_equal(first[1]["influent"]["flow"], distinct[1]["influent"]["flow"])
