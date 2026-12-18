from dataclasses import replace

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.disturbances.generator import (
    DisturbanceState,
    advance_disturbances,
    apply_disturbances,
)
from process_control.kinetics import ZERO_CELSIUS
from process_control.model import StepStatus
from process_control.scenarios import pulse_train
from process_control.scenarios.diurnal_phase import diurnal_phase
from process_control.scenarios.pulse_train import PulseTrainState
from process_control.scenarios.sinusoidal_channel import ChannelParams, channel_step
from process_control.transport import BulkProperties, Composition, Hydraulics, Transport

from process_control_benchmarks.ph_neutralization.config import (
    PRESSURE_PA,
    PhNeutralizationConfig,
)
from process_control_benchmarks.ph_neutralization.units import flow_lpm_to_m3h


@jax_dataclass
class PhScenarioParams:
    mean_flow: jax.Array
    flow_amplitude: jax.Array
    min_flow: jax.Array
    max_flow: jax.Array
    flow_drift_scale: jax.Array
    flow_drift_clip: jax.Array
    acid_mean: jax.Array
    acid_amplitude: jax.Array
    acid_min: jax.Array
    acid_max: jax.Array
    acid_drift_scale: jax.Array
    acid_drift_clip: jax.Array
    alk_mean: jax.Array
    alk_min: jax.Array
    alk_max: jax.Array
    alk_drift_scale: jax.Array
    alk_drift_clip: jax.Array


@jax_dataclass
class PhMetrics:
    reference_ph_1: jax.Array
    reference_ph_2: jax.Array
    measured_ph_1: jax.Array
    measured_ph_2: jax.Array
    flow: jax.Array
    realized_dose: jax.Array
    hrt_min: jax.Array
    acid: jax.Array
    alkalinity: jax.Array
    flow_pulse: jax.Array
    acid_pulse: jax.Array
    event_flow: jax.Array
    band_violation: jax.Array
    margin_violation: jax.Array
    band_cost: jax.Array
    naoh_cost: jax.Array

    @classmethod
    def zeros(cls, dtype: jax.typing.DTypeLike):
        zero = jnp.zeros((), dtype=dtype)
        return cls(
            reference_ph_1=zero,
            reference_ph_2=zero,
            measured_ph_1=zero,
            measured_ph_2=zero,
            flow=zero,
            realized_dose=jnp.zeros((2,), dtype=dtype),
            hrt_min=zero,
            acid=zero,
            alkalinity=zero,
            flow_pulse=zero,
            acid_pulse=zero,
            event_flow=zero,
            band_violation=zero,
            margin_violation=zero,
            band_cost=zero,
            naoh_cost=zero,
        )


@jax_dataclass
class PhScenarioState:
    step_count: jax.Array
    flow_drift: jax.Array
    acid_drift: jax.Array
    alk_drift: jax.Array
    flow_slug: PulseTrainState
    acid_slug: PulseTrainState
    disturbance_state: DisturbanceState
    initial_status: StepStatus
    last_observation: jax.Array
    last_metrics: PhMetrics


def _initial_exogenous(
    config: PhNeutralizationConfig,
    params: PhScenarioParams,
    components: jax.Array,
    flow_ceiling_m3h: jax.Array,
) -> dict[str, object]:
    flow_l_per_min = jnp.clip(params.mean_flow, params.min_flow, params.max_flow)
    return {
        "influent": {
            "flow": _influent_flow_m3h(flow_l_per_min, flow_ceiling_m3h),
            "components": components,
            "temperature_k": jnp.asarray(config.temperature_k),
            "pressure_pa": jnp.asarray(PRESSURE_PA),
        },
        "temperature": jnp.asarray(config.temperature_k - ZERO_CELSIUS),
    }


def _scenario_step(
    config: PhNeutralizationConfig,
    params: PhScenarioParams,
    state: PhScenarioState,
    key: jax.Array,
    flow_ceiling_m3h: jax.Array,
):
    flow_key, flow_slug_key, acid_key, acid_slug_key, alk_key = jax.random.split(key, 5)
    time = diurnal_phase(state.step_count, config.steps_per_day, config.steps_per_day)
    flow_params = ChannelParams(
        params.mean_flow,
        params.flow_amplitude,
        params.min_flow,
        params.max_flow,
        0.0,
        params.flow_drift_scale,
        params.flow_drift_clip,
    )
    acid_params = ChannelParams(
        params.acid_mean,
        params.acid_amplitude,
        params.acid_min,
        params.acid_max,
        0.0,
        params.acid_drift_scale,
        params.acid_drift_clip,
    )
    alk_params = ChannelParams(params.alk_mean, 0.0, params.alk_min, params.alk_max, 0.0, params.alk_drift_scale, params.alk_drift_clip)
    flow_drift, flow_base = channel_step(
        state.flow_drift,
        jnp.sin(2.0 * jnp.pi * time) + jnp.cos(4.0 * jnp.pi * time),
        flow_params,
        flow_key,
    )
    flow_slug_state, flow_pulse = pulse_train.step(state.flow_slug, config.flow_slug, flow_slug_key)
    disturbance_state = state.disturbance_state
    if config.disturbance_specs:
        disturbance_state, _ = advance_disturbances(
            disturbance_state,
            config.disturbance_specs,
            jax.random.fold_in(key, 5),
            arrival_weight=flow_base / params.mean_flow,
            max_arrival_weight=max(config.max_flow / config.mean_flow, 1e-6),
        )
    composition_dtype = jnp.result_type(flow_base, disturbance_state.magnitudes)
    zero_component = jnp.zeros((), dtype=composition_dtype)
    transport = Transport(
        Hydraulics(flow_base + flow_pulse),
        Composition(
            chlorine_residual=zero_component,
            demand=zero_component,
            ammonia=zero_component,
            turbidity=zero_component,
            organics=zero_component,
        ),
        BulkProperties.create(config.temperature_k - ZERO_CELSIUS),
    )
    if config.disturbance_specs:
        transport = apply_disturbances(disturbance_state, transport)
    flow_l_per_min = transport.hydraulics.flow
    acid_drift, acid = channel_step(state.acid_drift, jnp.sin(2.0 * jnp.pi * time), acid_params, acid_key)
    acid_slug_state, acid_pulse = pulse_train.step(state.acid_slug, config.acid_slug, acid_slug_key)
    acid = jnp.clip(acid + acid_pulse, params.acid_min, params.acid_max)
    alk_drift, alkalinity = channel_step(state.alk_drift, jnp.zeros(()), alk_params, alk_key)
    influent_components = jnp.stack((alkalinity - acid, alkalinity))
    exogenous = {
        "influent": {
            "flow": _influent_flow_m3h(flow_l_per_min, flow_ceiling_m3h),
            "components": influent_components,
            "temperature_k": jnp.asarray(config.temperature_k),
            "pressure_pa": jnp.asarray(PRESSURE_PA),
        },
        "temperature": jnp.asarray(config.temperature_k - ZERO_CELSIUS),
    }
    source_metrics = {
        "acid": acid,
        "alkalinity": alkalinity,
        "flow_pulse": flow_pulse,
        "acid_pulse": acid_pulse,
        "event_flow": flow_l_per_min - flow_base - flow_pulse,
    }
    return (
        replace(
            state,
            step_count=state.step_count + 1,
            flow_drift=flow_drift,
            acid_drift=acid_drift,
            alk_drift=alk_drift,
            flow_slug=flow_slug_state,
            acid_slug=acid_slug_state,
            disturbance_state=disturbance_state,
        ),
        exogenous,
        source_metrics,
    )


def _influent_flow_m3h(flow_l_per_minute: jax.Array, ceiling_m3h: jax.Array) -> jax.Array:
    converted = flow_lpm_to_m3h(flow_l_per_minute)
    ceiling = jnp.asarray(ceiling_m3h)
    return jnp.minimum(jnp.asarray(converted, dtype=ceiling.dtype), ceiling)
