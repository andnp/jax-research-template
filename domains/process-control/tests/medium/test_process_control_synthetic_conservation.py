"""Matched-start benchmark inventory checks using reported interval rates."""

from collections.abc import Mapping
from dataclasses import replace
from typing import Protocol

import jax
import jax.numpy as jnp
import numpy as np
from process_control.inventory import HoldupState
from process_control.model import Handle
from process_control_benchmarks.environment import EnvState
from process_control_benchmarks.equalization_tank import (
    EqualizationScenarioState,
    make_equalization_environment,
)
from process_control_benchmarks.ph_neutralization.config import PhNeutralizationConfig
from process_control_benchmarks.ph_neutralization.environment import (
    PhNeutralizationEnvironment,
    make_ph_neutralization_environment,
)
from process_control_benchmarks.ph_neutralization.scenario import PhScenarioState

MATCHED_STARTS = 8


class _BenchmarkEnvironment[S, P](Protocol):
    def default_params(self) -> P: ...

    def reset(self, key: jax.Array, params: P) -> tuple[jax.Array, S]: ...

    def step(
        self,
        key: jax.Array,
        state: S,
        action: jax.Array,
        params: P,
    ) -> tuple[jax.Array, S, jax.Array, jax.Array, Mapping[str, jax.Array]]: ...


def _starts[S, P](environment: _BenchmarkEnvironment[S, P], action: jax.Array) -> tuple[S, jax.Array]:
    params = environment.default_params()
    _, initial = environment.reset(jax.random.PRNGKey(31), params)
    keys = jax.random.split(jax.random.PRNGKey(33), MATCHED_STARTS)

    def advance(state: S, key: jax.Array) -> tuple[S, S]:
        _, next_state, _, _, _ = environment.step(key, state, action, params)
        return next_state, next_state

    def collect(state: S) -> tuple[S, S]:
        return jax.lax.scan(advance, state, keys)

    _, starts = jax.jit(collect)(initial)
    return starts, keys


def _step_starts[S, P](
    environment: _BenchmarkEnvironment[S, P], starts: S, keys: jax.Array, action: jax.Array
) -> tuple[S, Mapping[str, jax.Array]]:
    params = environment.default_params()

    def advance(state: S, key: jax.Array) -> tuple[S, tuple[S, Mapping[str, jax.Array]]]:
        _, next_state, _, _, info = environment.step(key, state, action, params)
        return next_state, (next_state, info)

    return jax.jit(jax.vmap(advance))(starts, keys)[1]


def _equalization_volumes(states: EnvState[Handle, EqualizationScenarioState]) -> jax.Array:
    tank = states.handle._state.plant["tank"]
    assert isinstance(tank, HoldupState)
    return tank.volume_m3


def test_equalization_inventory_matches_reported_interval_flows() -> None:
    """Tank volume change equals inlet less outlet and overflow on eight starts.

    The acceptance tolerance is ten times the measured RK4 ×128-to-×256
    inventory floor, with a dtype roundoff floor for an exact-zero residual.
    """
    action = jnp.asarray([75.0])
    configured = make_equalization_environment()
    start_environment = replace(configured, model=replace(configured.model, integrator="rk4", substeps=256))
    starts, keys = _starts(start_environment, action)
    next_states, info = _step_starts(configured, starts, keys, action)
    assert np.all(np.asarray(info["transitions"]) == 0)
    assert np.all(np.asarray(info["integration_status"]) == 0)
    before = np.asarray(_equalization_volumes(starts))
    after = np.asarray(_equalization_volumes(next_states))
    config = configured.config
    expected = config.dt * (
        np.asarray(info["inlet_flow"])
        - np.asarray(info["realized_outlet"])
        - np.asarray(info["overflow_flow"])
    )

    def fine_volumes(substeps: int) -> jax.Array:
        environment = replace(configured, model=replace(configured.model, integrator="rk4", substeps=substeps))
        return _equalization_volumes(_step_starts(environment, starts, keys, action)[0])

    floor = float(np.max(np.abs(np.asarray(fine_volumes(128)) - np.asarray(fine_volumes(256)))))
    floor = max(floor, np.finfo(before.dtype).eps * float(np.max(np.abs(before))))
    np.testing.assert_allclose(after - before, expected, rtol=0.0, atol=10.0 * floor)


def _ph_inventory(states: EnvState[Handle, PhScenarioState], config: PhNeutralizationConfig) -> np.ndarray:
    plant = states.handle._state.plant
    stage_1 = np.asarray(plant["stage_1"])
    stage_2 = np.asarray(plant["stage_2"])
    return np.stack(
        (
            config.volume_1 * stage_1[..., 1] + config.volume_2 * stage_2[..., 1],
            config.volume_1 * stage_1[..., 0] + config.volume_2 * stage_2[..., 0],
        ),
        axis=-1,
    )


def test_ph_inventory_matches_reported_interval_accounting() -> None:
    """Carbon and strong charge close across both tanks on eight matched starts.

    Interval flow, acid, and alkalinity come from benchmark step accounting;
    flow-meter noise is disabled because it is a measurement, and zero dosing
    isolates the inlet and effluent balance. Euler uses the interval's left-end
    effluent rate. Tolerance is ten times the measured RK4 ×128-to-×256
    inventory floor, plus dtype roundoff.
    """
    action = jnp.zeros((2,))
    configured = make_ph_neutralization_environment(PhNeutralizationConfig(flow_noise_std=0.0))
    assert isinstance(configured, PhNeutralizationEnvironment)
    start_environment = replace(configured, model=replace(configured.model, integrator="rk4", substeps=256))
    starts, keys = _starts(start_environment, action)
    interval_environment = replace(configured, model=replace(configured.model, integrator="euler", substeps=1))
    next_states, info = _step_starts(interval_environment, starts, keys, action)
    assert np.all(np.asarray(info["transitions"]) == 0)
    assert np.all(np.asarray(info["integration_status"]) == 0)
    before = _ph_inventory(starts, configured.config)
    after = _ph_inventory(next_states, configured.config)
    flow_m3_h = np.asarray(info["flow"]) * 0.06
    dt_h = configured.config.dt / 60.0
    carbon_in = np.asarray(info["alkalinity"])
    charge_in = carbon_in - np.asarray(info["acid"])
    effluent = np.asarray(starts.handle._state.plant["stage_2"])
    expected = dt_h * flow_m3_h[:, None] * np.stack(
        (carbon_in - effluent[..., 1], charge_in - effluent[..., 0]), axis=-1
    )

    def fine_inventory(substeps: int) -> np.ndarray:
        environment = replace(configured, model=replace(configured.model, integrator="rk4", substeps=substeps))
        result, _ = _step_starts(environment, starts, keys, action)
        return _ph_inventory(result, environment.config)

    floor = float(np.max(np.abs(fine_inventory(128) - fine_inventory(256))))
    floor = max(floor, np.finfo(before.dtype).eps * float(np.max(np.abs(before))))
    np.testing.assert_allclose(after - before, expected, rtol=0.0, atol=10.0 * floor)
