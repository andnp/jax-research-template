"""Actuators whose output follows a bounded command through a chain of first-order lags.

Times are in hours. The BSM1 aeration preset follows Alex et al. (2008), Sec. 7.4 and Table 15:
https://www2.iea.lth.se/publications/Reports/LTH-IEA-7229.pdf
"""

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.flowsheet import ContinuousInput
from process_control.integration_policy import IntegrationPolicy
from process_control.integration_records import CheckResult, check_result
from process_control.lag_chain import time_constant_for_t90


@dataclass(frozen=True)
class LaggedActuatorParams:
    """Command bounds and a chain of `order` lags reaching 90 % of a step after `t90`."""

    t90: float
    order: int
    low: float
    high: float

    @property
    def time_constant(self) -> float | jax.Array:
        return time_constant_for_t90(self.t90, self.order)


BSM1_KLA_ACTUATOR = LaggedActuatorParams(t90=4.0 / 60.0, order=2, low=0.0, high=360.0 / 24.0)


@jax_dataclass
class LaggedActuatorState:
    stages: jax.Array


def reset(output: jax.Array, params: LaggedActuatorParams) -> LaggedActuatorState:
    """An actuator at rest at `output`."""
    return LaggedActuatorState(stages=jnp.full(params.order, jnp.asarray(output)))


def lag_chain_rates(stages: jax.Array, target: jax.Array, params: LaggedActuatorParams) -> jax.Array:
    """Stage rates of a lag chain whose first stage relaxes toward `target`."""
    inputs = jnp.concatenate((target[None], stages[:-1]))
    time_constant = jnp.asarray(params.time_constant, dtype=stages.dtype)
    return (inputs - stages) / time_constant


@dataclass(frozen=True)
class LaggedActuator:
    """Actuator whose output follows the command, clipped to the params limits, through a lag chain.

    It must be bound through `continuous_input`, so the lag stages integrate with the plant.
    """

    initial_output: float
    params: LaggedActuatorParams

    def reset(self, params: None) -> LaggedActuatorState:
        del params
        return reset(jnp.asarray(self.initial_output), self.params)

    def apply(
        self, state: LaggedActuatorState, command: jax.Array, params: None, dt: jax.Array
    ) -> tuple[LaggedActuatorState, jax.Array]:
        del state, command, params, dt
        raise RuntimeError("lagged actuators must be bound through continuous_input")

    def commit(self, state: LaggedActuatorState, realized: jax.Array, params: None) -> LaggedActuatorState:
        del realized, params
        return state

    def output(self, state: LaggedActuatorState) -> jax.Array:
        return state.stages[-1]

    def continuous_input(
        self,
        state_name: str,
        signal: str,
        state: LaggedActuatorState,
        command: jax.Array,
        params: None,
    ) -> ContinuousInput[LaggedActuatorState, None]:
        def no_checks(
            current: LaggedActuatorState,
            inputs: Mapping[str, jax.Array],
            actuator_params: None,
            modes: Mapping[str, jax.Array],
        ) -> CheckResult:
            del current, inputs, actuator_params, modes
            return check_result(())

        def derivative(
            current: LaggedActuatorState,
            actuator_command: jax.Array,
            actuator_params: None,
            modes: Mapping[str, jax.Array],
        ) -> LaggedActuatorState:
            del actuator_params, modes
            target = jnp.clip(actuator_command, self.params.low, self.params.high)
            return LaggedActuatorState(stages=lag_chain_rates(current.stages, target, self.params))

        return ContinuousInput(
            state_name=state_name,
            signal=signal,
            state=state,
            command=command,
            params=params,
            output=self.output,
            derivative=derivative,
            policy=IntegrationPolicy((), no_checks, finite_state=True),
        )
