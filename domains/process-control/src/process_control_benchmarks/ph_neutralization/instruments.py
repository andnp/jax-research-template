import math
from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.actuators import metering_pump
from process_control.chemistry.aqueous import DEFAULT_REGISTRY
from process_control.chemistry.speciation import SolveControls, make_speciation_system
from process_control.flowsheet import FlowsheetReport
from process_control.kinetics import ZERO_CELSIUS
from process_control.measurements import (
    MeasurementReference,
)
from process_control.sensors.ph_analyzer import CarbonatePHAnalyzer

from process_control_benchmarks.ph_neutralization.config import HOURS_PER_MINUTE, PhNeutralizationConfig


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

    def reset(self, params: PumpInstrumentParams) -> metering_pump.MeteringPumpState:
        return metering_pump.reset(self._params(params), jnp.asarray(0.0), self.history_steps)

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


def _ph_analyzer(config: PhNeutralizationConfig) -> CarbonatePHAnalyzer:
    controls = SolveControls(
        max_iterations=config.solver_iterations,
        rel_tol=config.solver_tolerance,
        ph_tol=config.solver_tolerance,
    )
    return CarbonatePHAnalyzer(make_speciation_system(DEFAULT_REGISTRY, ("carbonate",)), controls)


TEMPERATURE = "stage_1.temperature"


@dataclass(frozen=True)
class CarbonatePHReference:
    analyzer: CarbonatePHAnalyzer
    node: str
    unit: str

    def resolve(
        self,
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del inlets, report
        invariants = plant[self.node]
        if not isinstance(invariants, jax.Array):
            raise TypeError(f"reactor {self.node!r} state must be an array")
        result = self.analyzer.analyze(invariants, inputs[TEMPERATURE] + ZERO_CELSIUS)
        valid = (
            result.converged
            & result.bracket_ok
            & result.inputs_valid
            & result.constants_in_domain
            & result.model_ph_in_range
            & jnp.isfinite(result.ph)
        )
        return jnp.where(valid, result.ph, jnp.nan)


def _ph_read(analyzer: CarbonatePHAnalyzer, node: str) -> MeasurementReference:
    return CarbonatePHReference(analyzer, node, "pH")
