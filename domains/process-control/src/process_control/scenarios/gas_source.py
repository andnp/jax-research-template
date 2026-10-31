"""Diurnal gas influent source for H₂S scrubber benchmarks.

Generates time-varying gas flow rate and H₂S concentration with:
  - sinusoidal diurnal pattern (peak during high-activity hours)
  - random-walk drift for slow baseline wander
  - per-step noise for turbulence / process variability
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.scenarios.sinusoidal_channel import ChannelParams, channel_step
from process_control.scheduling import held_sample


@dataclass(frozen=True)
class GasSourceParams:
    # ── Gas flow ──────────────────────────────────────────────────
    mean_gas_flow: float = 500.0  # m³/h nominal
    gas_flow_amplitude: float = 100.0  # diurnal swing ± (m³/h)
    min_gas_flow: float = 200.0
    max_gas_flow: float = 800.0
    gas_flow_noise_std: float = 10.0  # per-step noise (m³/h)
    gas_flow_drift_scale: float = 0.05  # random walk scale

    # ── H₂S concentration ────────────────────────────────────────
    mean_h2s_ppm: float = 50.0  # ppmv nominal
    h2s_amplitude: float = 20.0  # diurnal swing ± (ppmv)
    min_h2s_ppm: float = 5.0
    max_h2s_ppm: float = 200.0
    h2s_noise_std: float = 3.0  # per-step noise (ppmv)
    h2s_drift_scale: float = 0.1  # random walk scale

    # ── Diurnal timing ────────────────────────────────────────────
    steps_per_day: int = 288  # 5-min steps → 288/day
    h2s_phase_shift: float = 0.0  # phase offset (0–1) for H₂S vs gas flow
    load_shift_step: int | None = None
    load_shift_multiplier: float = 1.0


@jax_dataclass
class GasSourceState:
    gas_flow_drift: jax.Array
    h2s_drift: jax.Array


@dataclass(frozen=True, slots=True)
class GasSourceTrajectory:
    """Exogenous gas inputs for deterministic scenario replay."""

    gas_flow: jax.Array
    h2s_ppm: jax.Array
    temperature: jax.Array
    # Inlet CO2 (ppmv) where it was measured; without it the scenario's constant applies.
    co2_ppm: jax.Array | None = None

    def __post_init__(self) -> None:
        gas_flow = jnp.asarray(self.gas_flow)
        h2s_ppm = jnp.asarray(self.h2s_ppm)
        temperature = jnp.asarray(self.temperature)
        co2_ppm = gas_flow if self.co2_ppm is None else jnp.asarray(self.co2_ppm)
        if gas_flow.ndim != 1 or h2s_ppm.ndim != 1 or temperature.ndim != 1 or co2_ppm.ndim != 1:
            raise ValueError("gas replay trajectories must be one-dimensional")
        if gas_flow.shape != h2s_ppm.shape or gas_flow.shape != temperature.shape or gas_flow.shape != co2_ppm.shape:
            raise ValueError("gas replay trajectories must have equal lengths")
        if gas_flow.shape[0] == 0:
            raise ValueError("gas replay trajectories must not be empty")
        object.__setattr__(self, "gas_flow", gas_flow)
        object.__setattr__(self, "h2s_ppm", h2s_ppm)
        object.__setattr__(self, "temperature", temperature)
        if self.co2_ppm is not None:
            object.__setattr__(self, "co2_ppm", co2_ppm)


def reset(rng_key: jax.Array) -> GasSourceState:
    return GasSourceState(
        gas_flow_drift=jnp.array(0.0),
        h2s_drift=jnp.array(0.0),
    )


def trajectory_step(
    trajectory: GasSourceTrajectory,
    step_count: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return replay inputs, holding the final sample after exhaustion."""
    return held_sample((trajectory.gas_flow, trajectory.h2s_ppm, trajectory.temperature), step_count)


def step(
    state: GasSourceState,
    step_count: jax.Array,
    params: GasSourceParams,
    rng_key: jax.Array,
) -> tuple[GasSourceState, jax.Array, jax.Array]:
    """Advance gas source by one step.

    Returns:
        (new_state, gas_flow, h2s_ppm)
    """
    k1, k2 = jax.random.split(rng_key)

    phase = (step_count % params.steps_per_day) / params.steps_per_day * 2.0 * jnp.pi

    flow_channel = ChannelParams(
        mean=params.mean_gas_flow,
        amplitude=params.gas_flow_amplitude,
        min_value=params.min_gas_flow,
        max_value=params.max_gas_flow,
        noise_std=params.gas_flow_noise_std,
        drift_scale=params.gas_flow_drift_scale,
        drift_clip=params.gas_flow_amplitude,
    )
    new_flow_drift, gas_flow = channel_step(
        state.gas_flow_drift,
        jnp.sin(phase),
        flow_channel,
        k1,
    )

    h2s_channel = ChannelParams(
        mean=params.mean_h2s_ppm,
        amplitude=params.h2s_amplitude,
        min_value=params.min_h2s_ppm,
        max_value=params.max_h2s_ppm,
        noise_std=params.h2s_noise_std,
        drift_scale=params.h2s_drift_scale,
        drift_clip=params.h2s_amplitude,
    )
    h2s_phase = phase + params.h2s_phase_shift * 2.0 * jnp.pi
    new_h2s_drift, h2s_ppm = channel_step(
        state.h2s_drift,
        jnp.sin(h2s_phase),
        h2s_channel,
        k2,
    )
    if params.load_shift_step is not None:
        load_multiplier = jnp.where(step_count >= params.load_shift_step, params.load_shift_multiplier, 1.0)
        gas_flow *= load_multiplier
        h2s_ppm *= load_multiplier

    new_state = GasSourceState(
        gas_flow_drift=new_flow_drift,
        h2s_drift=new_h2s_drift,
    )
    return new_state, gas_flow, h2s_ppm
