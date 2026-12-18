from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.scenarios.diurnal_phase import diurnal_phase
from process_control.scenarios.sinusoidal_channel import ChannelParams, channel_step


@dataclass(frozen=True)
class DiurnalFlowParams:
    mean_flow: float | jax.Array
    diurnal_amplitude: float | jax.Array
    min_flow: float | jax.Array
    max_flow: float | jax.Array
    drift_scale: float | jax.Array
    steps_per_day: int


@jax_dataclass
class DiurnalFlowState:
    flow_drift: jax.Array

    @staticmethod
    def create() -> "DiurnalFlowState":
        return DiurnalFlowState(flow_drift=jnp.array(0.0))


def reset(rng_key: jax.Array) -> DiurnalFlowState:
    return DiurnalFlowState.create()


def step(
    state: DiurnalFlowState,
    step_count: jax.Array,
    params: DiurnalFlowParams,
    rng_key: jax.Array,
) -> tuple[DiurnalFlowState, jax.Array]:
    # The flow draw is the first of three split keys, so composition draws in callers use the others.
    k1, _, _ = jax.random.split(rng_key, 3)

    # Flow channel: double-harmonic diurnal waveform (sin + cos)
    t = diurnal_phase(step_count, params.steps_per_day, params.steps_per_day)
    diurnal_signal = jnp.sin(2.0 * jnp.pi * t) + jnp.cos(4.0 * jnp.pi * t)

    flow_channel = ChannelParams(
        mean=params.mean_flow,
        amplitude=params.diurnal_amplitude / 2.0,
        min_value=params.min_flow,
        max_value=params.max_flow,
        drift_scale=params.drift_scale,
        drift_clip=params.diurnal_amplitude / 2.0,
    )
    new_flow_drift, flow = channel_step(
        state.flow_drift,
        diurnal_signal,
        flow_channel,
        k1,
    )
    return DiurnalFlowState(flow_drift=new_flow_drift), flow
