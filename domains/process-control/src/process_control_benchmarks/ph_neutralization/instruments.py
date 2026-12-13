import math
from collections.abc import Mapping
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from process_control.actuators import metering_pump
from process_control.chemistry.aqueous import DEFAULT_REGISTRY
from process_control.chemistry.speciation import SolveControls, make_speciation_system
from process_control.kinetics import ZERO_CELSIUS
from process_control.sensors import flow_sensor
from process_control.sensors.ph_analyzer import CarbonatePHAnalyzer
from process_control.sensors.response_time import SensorClass, SensorParams, SensorState
from process_control.sensors.response_time import reset as sensor_reset
from process_control.sensors.response_time import step as sensor_step
from process_control.streams import Stream

from process_control_benchmarks.ph_neutralization.config import HOURS_PER_MINUTE, PhNeutralizationConfig
from process_control._jax_dataclass import jax_dataclass


@jax_dataclass
class PHInstrumentParams:
    t90: jax.Array
    low: jax.Array
    high: jax.Array
    noise_std: jax.Array


@jax_dataclass
class FlowInstrumentParams:
    low: jax.Array
    high: jax.Array
    noise_std: jax.Array


@jax_dataclass
class PumpInstrumentParams:
    max_output: jax.Array
    turndown: jax.Array
    delay: jax.Array


@dataclass(frozen=True)
class MeteringPumpInstrument:
    dt: float
    max_delay: float

    @property
    def history_steps(self) -> int:
        return math.ceil(self.max_delay / self.dt) + 1

    def _params(self, params: PumpInstrumentParams) -> metering_pump.MeteringPumpParams:
        return metering_pump.MeteringPumpParams(params.max_output, params.turndown, params.delay, self.dt)

    def reset(self, initial: jax.Array, params: PumpInstrumentParams) -> metering_pump.MeteringPumpState:
        return metering_pump.reset(self._params(params), initial, self.history_steps)

    def apply(
        self,
        state: metering_pump.MeteringPumpState,
        command: jax.Array,
        params: PumpInstrumentParams,
        dt: jax.Array,
    ) -> tuple[metering_pump.MeteringPumpState, jax.Array]:
        del dt
        next_state, _, delivered_mol_per_min = metering_pump.step(state, command, self._params(params))
        delay_valid = jnp.isfinite(params.delay) & (params.delay >= 0.0) & (params.delay <= self.max_delay)
        delivered_mol_per_min = jnp.where(delay_valid, delivered_mol_per_min, jnp.nan)
        return next_state, delivered_mol_per_min / HOURS_PER_MINUTE

    def commit(
        self,
        state: metering_pump.MeteringPumpState,
        realized: jax.Array,
        params: PumpInstrumentParams,
    ) -> metering_pump.MeteringPumpState:
        del realized, params
        return state

    def output(self, state: metering_pump.MeteringPumpState) -> jax.Array:
        return state.history[0] / HOURS_PER_MINUTE


@dataclass(frozen=True)
class CarbonatePHInstrument:
    order: int = 2
    noise_period: float = HOURS_PER_MINUTE

    def _params(self, params: PHInstrumentParams) -> SensorParams:
        return SensorParams(
            SensorClass(t90=params.t90, order=self.order),
            params.low,
            params.high,
            params.noise_std,
            noise_period=self.noise_period,
        )

    def reset(self, initial: jax.Array, key: jax.Array, params: PHInstrumentParams) -> SensorState:
        return sensor_reset(jnp.clip(initial, params.low, params.high), self._params(params), key)

    def reading(self, state: SensorState) -> jax.Array:
        return state.reading

    def sample(self, state: SensorState, value: jax.Array, params: PHInstrumentParams, dt: jax.Array, key: jax.Array):
        return sensor_step(state, value, self._params(params), dt, key)


@dataclass(frozen=True)
class FlowSensorInstrument:
    noise_dropout_probability: float = 0.0

    def reset(self, initial: jax.Array, key: jax.Array, params: FlowInstrumentParams) -> flow_sensor.FlowSensorState:
        del key
        return flow_sensor.FlowSensorState(held_value=jnp.clip(initial, params.low, params.high))

    def reading(self, state: flow_sensor.FlowSensorState) -> jax.Array:
        return state.held_value

    def sample(
        self,
        state: flow_sensor.FlowSensorState,
        value: jax.Array,
        params: FlowInstrumentParams,
        dt: jax.Array,
        key: jax.Array,
    ) -> tuple[flow_sensor.FlowSensorState, jax.Array]:
        del dt
        flow_params = flow_sensor.FlowSensorParams(params.noise_std, 0.0, self.noise_dropout_probability)
        next_state, reading = flow_sensor.step(state, value, flow_params, key)
        reading = jnp.clip(reading, params.low, params.high)
        return replace(next_state, held_value=reading), reading


@dataclass(frozen=True)
class PumpOutputInstrument:
    def reset(self, initial: jax.Array, key: jax.Array, params: None) -> jax.Array:
        del key, params
        return initial

    def reading(self, state: jax.Array) -> jax.Array:
        return state

    def sample(
        self, state: jax.Array, value: jax.Array, params: None, dt: jax.Array, key: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        del state, params, dt, key
        return value, value


def _ph_analyzer(config: PhNeutralizationConfig) -> CarbonatePHAnalyzer:
    controls = SolveControls(
        max_iterations=config.solver_iterations,
        rel_tol=config.solver_tolerance,
        ph_tol=config.solver_tolerance,
    )
    return CarbonatePHAnalyzer(make_speciation_system(DEFAULT_REGISTRY, ("carbonate",)), controls)


def _ph_read(analyzer: CarbonatePHAnalyzer, node: str):
    def read(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report,
    ) -> jax.Array:
        del inlets, report
        invariants = plant[node]
        if not isinstance(invariants, jax.Array):
            raise TypeError(f"reactor {node!r} state must be an array")
        result = analyzer.analyze(invariants, inputs["temperature_c"] + ZERO_CELSIUS)
        valid = (
            result.converged
            & result.bracket_ok
            & result.inputs_valid
            & result.constants_in_domain
            & result.model_ph_in_range
            & jnp.isfinite(result.ph)
        )
        return jnp.where(valid, result.ph, jnp.nan)

    return read


def _flow_read(
    plant: Mapping[str, object],
    inlets: Mapping[str, object],
    inputs: Mapping[str, jax.Array],
    report,
) -> jax.Array:
    del plant, inputs, report
    stream = inlets["influent"]
    if not isinstance(stream, Stream):
        raise TypeError("influent must be a stream")
    return stream.flow


def _dose_read(signal: str):
    def read(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report,
    ) -> jax.Array:
        del plant, inlets, report
        return inputs[signal] * HOURS_PER_MINUTE

    return read
