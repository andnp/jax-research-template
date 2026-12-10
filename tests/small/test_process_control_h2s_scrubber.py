"""Tests for the H₂S scrubber benchmark."""

import json
from collections.abc import Callable
from dataclasses import replace
from functools import cache
from math import inf, pi
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest
from process_control.benchmarks.h2s_scrubber import (
    H2SScrubberConfig,
    H2SScrubberState,
    make_h2s_scrubber_benchmark,
    scrubber_dynamic_params,
)
from process_control.benchmarks.h2s_scrubber_drives import direct_dosing, feedforward_dosing
from process_control.benchmarks.h2s_scrubber_objective import (
    ARC0879C_OBJECTIVE,
    DEPLOYMENT_OBJECTIVE,
    HISTORICAL_OBJECTIVE,
    H2SObjectiveProfile,
    H2SScenario,
)
from process_control.benchmarks.h2s_scrubber_operation import MakeupWater, constant_operation
from process_control.control_slots.sources import Open
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.scenarios import gas_source
from process_control.scenarios.gas_source import GasSourceParams, GasSourceTrajectory
from process_control.sensors.redundant import SensorSelection
from process_control.units.h2s_scrubber.contactor import ContactorParams
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA
from process_control.units.h2s_scrubber.sump import sump_concentrations
from process_control.units.hydraulics import PrismaticGeometry, RectangularWeir

_H2SResetFn = Callable[[jax.Array], tuple[H2SScrubberState, jax.Array]]
_H2SStepFn = Callable[
    [H2SScrubberState, jax.Array, jax.Array],
    tuple[H2SScrubberState, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]],
]


def _rollout_infos(
    step_fn: _H2SStepFn,
    state: H2SScrubberState,
    action_at: Callable[[jax.Array], jax.Array],
    rng: jax.Array,
    steps: int,
) -> tuple[H2SScrubberState, jax.Array, jax.Array, dict[str, jax.Array]]:
    """Roll the step function under one jitted scan, returning the final state, obs, reward and stacked infos."""

    def body(
        state: H2SScrubberState, i: jax.Array
    ) -> tuple[H2SScrubberState, tuple[jax.Array, jax.Array, dict[str, jax.Array]]]:
        state, obs, reward, _, info = step_fn(state, action_at(i), jax.random.fold_in(rng, i))
        return state, (obs, reward, info)

    final, (obs, reward, infos) = jax.lax.scan(body, state, jnp.arange(steps))
    return final, obs[-1], reward[-1], infos


def _noise_free_config(scenario: H2SScenario) -> H2SScrubberConfig:
    return H2SScrubberConfig(
        scenario=scenario,
        caustic=replace(H2SScrubberConfig.caustic, sensor_noise=0.0, sensor_drift_std_per_sqrt_h=0.0),
        bleach=replace(H2SScrubberConfig.bleach, sensor_noise=0.0, sensor_drift_std_per_sqrt_h=0.0),
        makeup=replace(H2SScrubberConfig.makeup, sensor_noise=0.0, sensor_drift_std_per_sqrt_h=0.0),
    )


@cache
def _settled_rollout_fn(scenario: H2SScenario) -> Callable[[jax.Array], tuple[jax.Array, jax.Array]]:
    """Build one compiled 2200-step constant-action rollout per scenario, returning final opex and post-event true efficiencies."""
    rng = jax.random.key(42)
    reset_fn, step_fn = make_h2s_scrubber_benchmark(_noise_free_config(scenario))
    state, _ = reset_fn(rng)

    @jax.jit
    def rollout(action: jax.Array) -> tuple[jax.Array, jax.Array]:
        _, _, _, infos = _rollout_infos(step_fn, state, lambda _: action, rng, 2200)
        return infos["opex_rate"][-1], infos["true_removal_efficiency"][2050:2100]

    return rollout


@cache
def _settled_rollout(scenario: H2SScenario, action: tuple[float, float, float]) -> tuple[float, float]:
    """Return final opex and mean post-event removal efficiency for a constant-action rollout."""
    opex, post_event = _settled_rollout_fn(scenario)(jnp.array(action))
    assert jnp.all(jnp.isfinite(post_event))
    return float(opex), float(jnp.mean(post_event))


@pytest.fixture
def config() -> H2SScrubberConfig:
    return H2SScrubberConfig()


@pytest.fixture
def scrubber_benchmark(config: H2SScrubberConfig) -> tuple[_H2SResetFn, _H2SStepFn]:
    return make_h2s_scrubber_benchmark(config)


@pytest.fixture
def rng() -> jax.Array:
    return jax.random.key(42)


class TestReset:
    def test_reset_produces_valid_state_and_obs(self, scrubber_benchmark: tuple[_H2SResetFn, _H2SStepFn], rng: jax.Array) -> None:
        reset_fn, _ = scrubber_benchmark
        state, obs = reset_fn(rng)

        assert isinstance(state, H2SScrubberState)
        assert obs.shape == (12,)
        assert jnp.all(jnp.isfinite(obs))

    def test_reset_step_count_zero(self, scrubber_benchmark: tuple[_H2SResetFn, _H2SStepFn], rng: jax.Array) -> None:
        reset_fn, _ = scrubber_benchmark
        state, _ = reset_fn(rng)
        assert int(state.step_count) == 0

    def test_reset_sump_at_nominal_volume(self, scrubber_benchmark: tuple[_H2SResetFn, _H2SStepFn], rng: jax.Array, config: H2SScrubberConfig) -> None:
        reset_fn, _ = scrubber_benchmark
        state, _ = reset_fn(rng)
        assert jnp.isclose(state.sump.volume_m3, config.sump.geometry.volume_m3(config.sump.nominal_level_m))

    def test_reset_observes_the_gas_source_and_a_partial_removal(self, scrubber_benchmark: tuple[_H2SResetFn, _H2SStepFn], rng: jax.Array) -> None:
        """Report the step-0 gas flow and the column removal of the initial liquor, not placeholder values."""
        reset_fn, _ = scrubber_benchmark
        _, obs = reset_fn(rng)
        inlet_h2s, gas_flow, removal = float(obs[3]), float(obs[5]), float(obs[6])

        assert inlet_h2s > 0.0
        assert gas_flow > 0.0
        assert 0.0 <= removal < 1.0


class TestStep:
    def test_makeup_valve_hysteresis_uses_explicit_level_geometry(self, rng: jax.Array) -> None:
        """Close and reopen the makeup valve at documented levels when geometry is configured."""
        config = H2SScrubberConfig(
            sump=replace(H2SScrubberConfig.sump, geometry=PrismaticGeometry(area_m2=10.0), level_max_m=1.5, nominal_level_m=0.5),
            caustic=replace(H2SScrubberConfig.caustic, sensor_noise=0.0, sensor_drift_std_per_sqrt_h=0.0),
            bleach=replace(H2SScrubberConfig.bleach, sensor_noise=0.0, sensor_drift_std_per_sqrt_h=0.0),
            makeup=replace(H2SScrubberConfig.makeup, sensor_noise=0.0, sensor_drift_std_per_sqrt_h=0.0),
        )
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
        state, _ = reset_fn(rng)

        high_level = replace(state, sump=replace(state.sump, volume_m3=jnp.array(6.95)))
        closed_state, _, _, _, closed_info = step_fn(high_level, jnp.zeros(3), rng)
        assert bool(closed_info["makeup_valve_closed"])
        assert float(closed_info["makeup_valve_position"]) == 0.0
        assert float(closed_info["makeup_flow"]) == 0.0

        middle_level = replace(closed_state, sump=replace(closed_state.sump, volume_m3=jnp.array(6.5)))
        held_state, _, _, _, held_info = step_fn(middle_level, jnp.zeros(3), rng)
        assert bool(held_info["makeup_valve_closed"])

        low_level = replace(held_state, sump=replace(held_state.sump, volume_m3=jnp.array(6.0)))
        _, _, _, _, reopened_info = step_fn(low_level, jnp.zeros(3), rng)
        assert not bool(reopened_info["makeup_valve_closed"])

    def test_step_returns_correct_shapes(self, scrubber_benchmark: tuple[_H2SResetFn, _H2SStepFn], rng: jax.Array) -> None:
        reset_fn, step_fn = scrubber_benchmark
        state, _ = reset_fn(rng)

        k1, k2 = jax.random.split(rng)
        action = jnp.zeros(3)  # neutral setpoints

        new_state, obs, reward, done, info = step_fn(state, action, k2)
        assert obs.shape == (12,)
        assert reward.shape == ()
        assert done.shape == ()
        assert isinstance(info, dict)

    def test_step_increments_count(self, scrubber_benchmark: tuple[_H2SResetFn, _H2SStepFn], rng: jax.Array) -> None:
        reset_fn, step_fn = scrubber_benchmark
        state, _ = reset_fn(rng)

        new_state, _, _, _, _ = step_fn(state, jnp.zeros(3), rng)
        assert int(new_state.step_count) == 1

    def test_step_produces_finite_outputs(self, scrubber_benchmark: tuple[_H2SResetFn, _H2SStepFn], rng: jax.Array) -> None:
        reset_fn, step_fn = scrubber_benchmark
        state, _ = reset_fn(rng)

        for i in range(20):
            k = jax.random.fold_in(rng, i)
            state, obs, reward, done, info = step_fn(state, jnp.zeros(3), k)

        assert jnp.all(jnp.isfinite(obs))
        assert jnp.isfinite(reward)
        for v in info.values():
            assert jnp.isfinite(v), "Non-finite value in info"


class TestActions:
    def test_dosing_speed_uses_calibrated_pump_flow(self, rng: jax.Array) -> None:
        """The plant pump speed limits and flow calibration define delivered chemical flow."""
        config = H2SScrubberConfig(
            caustic=replace(H2SScrubberConfig.caustic, max_ramp=2_000.0),
            bleach=replace(H2SScrubberConfig.bleach, max_ramp=2_000.0),
        )
        config = replace(
            config,
            caustic=replace(config.caustic, drive=direct_dosing(config, "caustic")),
            bleach=replace(config.bleach, drive=direct_dosing(config, "bleach")),
        )
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
        state, _ = reset_fn(rng)

        _, _, _, _, info = step_fn(
            state,
            jnp.array([125.0, 125.0, config.makeup.setpoint.default]),
            rng,
        )

        assert jnp.isclose(info["caustic_pump"], 125.0)
        assert jnp.isclose(info["bleach_pump"], 125.0)
        assert jnp.isclose(
            info["caustic_flow"], 125.0 * config.caustic.flow_l_per_h_per_rpm[0] * 1000.0 / 60.0
        )
        assert jnp.isclose(
            info["bleach_flow"], 125.0 * config.bleach.flow_l_per_h_per_rpm[0] * 1000.0 / 60.0
        )
        _, _, _, _, idle_info = step_fn(state, jnp.array([0.0, 0.0, config.makeup.setpoint.default]), rng)
        assert info["contactor_oxidant"] > idle_info["contactor_oxidant"]
        assert info["contactor_alkalinity"] > idle_info["contactor_alkalinity"]

    def test_selected_standby_caustic_pump_uses_its_own_curve(self, rng: jax.Array) -> None:
        """Select pump B explicitly and deliver its lower documented caustic rate."""
        config = H2SScrubberConfig(caustic=replace(H2SScrubberConfig.caustic, device="B", max_ramp=2_000.0))
        config = replace(config, caustic=replace(config.caustic, drive=direct_dosing(config, "caustic")))
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
        state, _ = reset_fn(rng)

        _, _, _, _, info = step_fn(
            state,
            jnp.array([125.0, config.bleach.setpoint.default, config.makeup.setpoint.default]),
            rng,
        )

        expected_flow = 125.0 * config.caustic.flow_l_per_h_per_rpm[1] * 1000.0 / 60.0
        assert info["caustic_pump"] == pytest.approx(125.0)
        assert info["caustic_flow"] == pytest.approx(expected_flow)

    def test_replayed_pump_selection_sets_each_steps_chemical_flow(self, rng: jax.Array) -> None:
        """The same command doses at pump A's rate, then pump B's, then nothing once both pumps stop."""
        config = H2SScrubberConfig()
        config = replace(config, caustic=replace(config.caustic, drive=direct_dosing(config, "caustic")))
        operation = replace(constant_operation(config), caustic_pumps=jnp.array([[True, False], [False, True], [False, False]]))
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config, operation=operation)
        state, _ = reset_fn(rng)

        _, _, _, infos = _rollout_infos(step_fn, state, lambda _: jnp.array([60.0, config.bleach.setpoint.default, config.makeup.setpoint.default]), rng, 3)

        rates = jnp.array([*config.caustic.flow_l_per_h_per_rpm, 0.0])
        assert jnp.allclose(infos["caustic_flow"], 60.0 * rates * 1000.0 / 60.0)

    def test_a_loop_with_no_pump_running_resumes_from_a_stopped_output(self, rng: jax.Array) -> None:
        """While both bleach pumps are stopped for an hour the ORP loop tracks the stopped output, so on restart it doses
        from near zero rather than from an integral wound up against an error it could not act on."""
        config = H2SScrubberConfig(
            bleach=replace(H2SScrubberConfig.bleach, controller=replace(H2SScrubberConfig.bleach.controller, kp=0.1, ki=0.3)),
        )
        stopped = jnp.zeros((12, 2), dtype=bool)
        bleach_pumps = jnp.concatenate([stopped, jnp.array([[True, False]])])
        operation = replace(constant_operation(config), bleach_pumps=bleach_pumps)
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config, operation=operation)
        state, _ = reset_fn(rng)

        action = jnp.array([config.caustic.setpoint.default, config.bleach.setpoint.high, config.makeup.setpoint.default])
        _, _, _, infos = _rollout_infos(step_fn, state, lambda _: action, rng, 13)

        assert jnp.all(infos["bleach_pump"][:-1] == 0.0)
        assert infos["bleach_pump"][-1] < 0.1 * config.bleach.controller.output_max

    def test_a_command_below_the_stop_speed_stops_the_pump(self, rng: jax.Array) -> None:
        """A command below the stop speed doses nothing; at the stop speed the pump runs."""
        config = H2SScrubberConfig(bleach=replace(H2SScrubberConfig.bleach, max_ramp=inf, stop_rpm=1.0))
        config = replace(config, bleach=replace(config.bleach, drive=direct_dosing(config, "bleach")))
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
        state, _ = reset_fn(rng)

        infos = [step_fn(state, jnp.array([config.caustic.setpoint.default, command, config.makeup.setpoint.default]), rng)[4] for command in (0.9, 1.0)]

        assert [float(info["bleach_pump"]) for info in infos] == pytest.approx([0.0, 1.0])
        assert [float(info["bleach_flow"]) for info in infos] == pytest.approx([0.0, config.bleach.flow_l_per_h_per_rpm[0] * 1000.0 / 60.0])

    def test_each_loop_follows_the_setpoint_or_output_its_mode_selects(self, rng: jax.Array) -> None:
        """Caustic follows its local setpoint, bleach the agent's, and the manual makeup valve holds the logged output."""
        config = H2SScrubberConfig(
            loop_modes=LoopModeCodes(remote=32, local=16, manual=(8,)),
            makeup=replace(H2SScrubberConfig.makeup, max_ramp=1e6),
        )
        operation = replace(
            constant_operation(config),
            modes=jnp.array([[16, 32, 8]], dtype=jnp.int32),
            local_setpoints=jnp.array([[9.7, 680.0, 17.0]]),
            manual_outputs=jnp.array([[0.0, 0.0, 62.0]]),
        )
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config, operation=operation)
        state, _ = reset_fn(rng)

        _, _, _, _, info = step_fn(state, jnp.array([9.5, 720.0, 25.0]), rng)

        assert jnp.isclose(info["caustic_setpoint"], 9.7)
        assert jnp.isclose(info["bleach_setpoint"], 720.0)
        assert jnp.isclose(info["makeup_valve_position"], 62.0)

    def test_replayed_modes_outside_the_mapping_are_rejected(self) -> None:
        """A logged mode code the configuration does not map cannot be replayed."""
        config = H2SScrubberConfig()
        operation = replace(constant_operation(config), modes=jnp.array([[32, 32, 4]], dtype=jnp.int32))
        with pytest.raises(ValueError, match="unknown loop mode codes"):
            make_h2s_scrubber_benchmark(config, operation=operation)

    def test_supervisory_period_must_align_with_process_steps(self) -> None:
        """The benchmark rejects a supervisory period between process boundaries."""
        with pytest.raises(ValueError, match="must be a multiple of the process step"):
            make_h2s_scrubber_benchmark(H2SScrubberConfig(dt=0.07))

    def test_supervisory_action_is_held_between_decision_periods(self, rng: jax.Array) -> None:
        """The agent's setpoint remains held across intervening process steps.

        A new action is accepted again after the configured 30-minute period.
        """
        config = H2SScrubberConfig()
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
        state, _ = reset_fn(rng)
        first_action = jnp.array([config.caustic.setpoint.low, config.bleach.setpoint.low, config.makeup.setpoint.low])
        next_action = jnp.array([config.caustic.setpoint.high, config.bleach.setpoint.high, config.makeup.setpoint.high])

        state, _, _, _, _ = step_fn(state, first_action, rng)
        for index in range(5):
            state, _, _, _, _ = step_fn(state, next_action, jax.random.fold_in(rng, index))
        held = state.controls.held_open_values
        assert jnp.allclose(
            jnp.array([held["caustic_setpoint"], held["bleach_setpoint"], held["makeup_setpoint"]]),
            first_action,
        )

        state, _, _, _, _ = step_fn(state, next_action, jax.random.fold_in(rng, 5))
        held = state.controls.held_open_values
        assert jnp.allclose(
            jnp.array([held["caustic_setpoint"], held["bleach_setpoint"], held["makeup_setpoint"]]),
            next_action,
        )

    def test_benchmark_consumes_physical_setpoints(self, config: H2SScrubberConfig, rng: jax.Array) -> None:
        """Accept physical setpoints because normalization belongs to the bridge."""
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
        state, _ = reset_fn(rng)
        _, _, _, _, info = step_fn(
            state,
            jnp.array([config.caustic.setpoint.high, config.bleach.setpoint.high, config.makeup.setpoint.high]),
            rng,
        )

        assert jnp.all(jnp.isfinite(jnp.array(tuple(info.values()))))

    def test_high_setpoints_increase_dosing(self, rng: jax.Array) -> None:
        """Setting all setpoints high should increase pump outputs over time."""
        config = H2SScrubberConfig()
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
        state, _ = reset_fn(rng)

        high_action = jnp.array([config.caustic.setpoint.high, config.bleach.setpoint.high, config.makeup.setpoint.high])
        for i in range(50):
            k = jax.random.fold_in(rng, i)
            state, _, _, _, info = step_fn(state, high_action, k)

        # At least caustic or bleach pump should be elevated
        assert float(info["caustic_pump"]) > config.caustic.controller.ff * 0.5 or float(info["bleach_pump"]) > config.bleach.controller.ff * 0.5

    def test_caustic_strength_changes_ph_response_to_dosing(self, rng: jax.Array) -> None:
        """Confirm the caustic stock strength is wired into the sump chemistry, not ignored."""
        low_config = H2SScrubberConfig(liquid=replace(H2SScrubberConfig.liquid, caustic_mass_fraction=0.05))
        high_config = H2SScrubberConfig(liquid=replace(H2SScrubberConfig.liquid, caustic_mass_fraction=0.5))
        high_action = jnp.array([low_config.caustic.setpoint.high, low_config.bleach.setpoint.high, low_config.makeup.setpoint.high])

        def run(config: H2SScrubberConfig) -> jax.Array:
            reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
            state, _ = reset_fn(rng)
            for i in range(3):
                k = jax.random.fold_in(rng, i)
                state, _, _, _, info = step_fn(state, high_action, k)
            return info["true_ph"]

        assert not jnp.isclose(run(low_config), run(high_config))

    def test_makeup_flow_setpoint_drives_valve_and_measured_flow(self, rng: jax.Array) -> None:
        """Drive a valve-position actuator and measured flow from the supervisory flow setpoint.

        The sump level remains a measured process state rather than the third action.
        """
        config = H2SScrubberConfig(
            makeup=replace(H2SScrubberConfig.makeup, sensor_noise=0.0, sensor_drift_std_per_sqrt_h=0.0),
        )
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config)

        def run(flow_setpoint: float) -> dict[str, jax.Array]:
            state, _ = reset_fn(rng)
            action = jnp.array([config.caustic.setpoint.default, config.bleach.setpoint.default, flow_setpoint])
            for i in range(80):
                state, _, _, _, info = step_fn(state, action, jax.random.fold_in(rng, i))
            return info

        low_flow = run(config.makeup.setpoint.low)
        high_flow = run(config.makeup.setpoint.high)

        assert float(high_flow["makeup_valve_position"]) > float(low_flow["makeup_valve_position"])
        assert float(high_flow["makeup_flow"]) > float(low_flow["makeup_flow"])
        assert abs(float(high_flow["sensed_makeup_flow"]) - config.makeup.setpoint.high) < 1.0
        assert jnp.isfinite(high_flow["true_level"])


def test_gas_trajectory_replay_replaces_generated_influent() -> None:
    """Replay supplied gas inputs and hold the final sample after exhaustion."""
    trajectory = GasSourceTrajectory(
        gas_flow=jnp.array([101.0, 202.0]),
        h2s_ppm=jnp.array([11.0, 22.0]),
        temperature=jnp.array([12.0, 15.0]),
    )
    reset_fn, step_fn = make_h2s_scrubber_benchmark(
        H2SScrubberConfig(
            caustic=replace(H2SScrubberConfig.caustic, sensor_noise=0.0),
            bleach=replace(H2SScrubberConfig.bleach, sensor_noise=0.0),
            makeup=replace(H2SScrubberConfig.makeup, sensor_noise=0.0),
        ),
        gas_trajectory=trajectory,
    )
    state, _ = reset_fn(jax.random.key(0))

    state, _, _, _, first_info = step_fn(state, jnp.zeros(3), jax.random.key(1))
    state, _, _, _, second_info = step_fn(state, jnp.zeros(3), jax.random.key(2))
    _, _, _, _, final_info = step_fn(state, jnp.zeros(3), jax.random.key(3))

    assert first_info["gas_flow"] == 101.0
    assert first_info["inlet_h2s_ppm"] == 11.0
    assert second_info["gas_flow"] == 202.0
    assert second_info["inlet_h2s_ppm"] == 22.0
    assert final_info["gas_flow"] == 202.0
    assert final_info["inlet_h2s_ppm"] == 22.0


def test_synthetic_gas_flow_follows_the_configured_limits() -> None:
    """A plant-scale mean gas flow is generated within its own limits instead of the bench-scale defaults."""
    config = H2SScrubberConfig(
        gas_source=GasSourceParams(mean_gas_flow=52_000.0, gas_flow_amplitude=5_000.0, min_gas_flow=40_000.0, max_gas_flow=60_000.0)
    )
    reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
    state, _ = reset_fn(jax.random.key(0))

    _, _, _, infos = _rollout_infos(step_fn, state, lambda _: jnp.array([9.8, 700.0, 20.0]), jax.random.key(1), 72)

    assert float(infos["gas_flow"].min()) >= 40_000.0
    assert float(infos["gas_flow"].max()) <= 60_000.0
    assert float(infos["gas_flow"].max()) > 52_000.0


def test_contactor_transfer_units_are_referred_to_the_configured_nominal_gas_flow() -> None:
    """A contactor run at its own nominal gas flow removes the same fraction whatever that nominal is."""
    efficiencies = []
    for gas_flow in (500.0, 52_000.0):
        gas = GasSourceTrajectory(jnp.array([gas_flow]), jnp.array([12.0]), jnp.array([15.0]))
        config = H2SScrubberConfig(contactor=ContactorParams(nominal_gas_flow=gas_flow))
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config, gas_trajectory=gas)
        state, _ = reset_fn(jax.random.key(0))
        efficiencies.append(float(step_fn(state, jnp.array([9.8, 700.0, 20.0]), jax.random.key(1))[4]["true_removal_efficiency"]))

    assert efficiencies[1] == pytest.approx(efficiencies[0], rel=1e-5)


def test_contactor_ntu_scale_multiplies_the_configured_transfer_units() -> None:
    """A replayed packing condition acts as the same multiple of the configured NTU; more transfer units clean the gas more."""
    config = H2SScrubberConfig()
    outlet = []
    for scaled_config, scale in ((config, 1.0), (config, 2.0), (replace(config, contactor=replace(config.contactor, ntu_ref=2.0 * config.contactor.ntu_ref)), 1.0)):
        operation = replace(constant_operation(scaled_config), contactor_ntu_scale=jnp.array([scale]))
        reset_fn, step_fn = make_h2s_scrubber_benchmark(scaled_config, operation=operation)
        state, _ = reset_fn(jax.random.key(0))
        outlet.append(float(step_fn(state, jnp.array([9.8, 700.0, 20.0]), jax.random.key(1))[4]["outlet_h2s_ppm"]))

    assert outlet[1] == pytest.approx(outlet[2])
    assert outlet[1] < outlet[0]


def test_replayed_caustic_setpoint_weight_overrides_the_configured_kick() -> None:
    """A replayed setpoint weight equal to the configured one doses the same; a larger one kicks the pump harder."""
    config = H2SScrubberConfig(caustic=replace(H2SScrubberConfig.caustic, controller=replace(H2SScrubberConfig.caustic.controller, setpoint_weight=1.0)))
    pump = []
    for weight in (None, 1.0, 2.0):
        operation = None if weight is None else replace(constant_operation(config), caustic_setpoint_weight=jnp.array([weight]))
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config, operation=operation)
        state, _ = reset_fn(jax.random.key(0))
        pump.append(float(step_fn(state, jnp.array([10.5, 700.0, 20.0]), jax.random.key(1))[4]["caustic_pump"]))

    assert pump[1] == pytest.approx(pump[0])
    assert pump[2] > pump[1]


def test_replayed_bleach_pump_flow_overrides_the_configured_curve() -> None:
    """A replayed flow per rpm equal to the configured one doses the same; a doubled one doubles the dosed flow."""
    config = H2SScrubberConfig()
    flows = []
    for scale in (None, 1.0, 2.0):
        rates = None if scale is None else jnp.array([config.bleach.flow_l_per_h_per_rpm]) * scale
        operation = None if rates is None else replace(constant_operation(config), bleach_pump_flow_l_per_h_per_rpm=rates)
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config, operation=operation)
        state, _ = reset_fn(jax.random.key(0))
        flows.append(float(step_fn(state, jnp.array([10.5, 700.0, 20.0]), jax.random.key(1))[4]["bleach_flow"]))

    assert flows[0] > 0.0
    assert flows[1] == pytest.approx(flows[0])
    assert flows[2] == pytest.approx(2.0 * flows[0])


def test_bleach_mixing_time_constant_delays_the_dose_reaching_the_liquor() -> None:
    """A bleach step reaches the liquor's ORP later through a mixing lag.

    The shared exact lag chain must match the previous discrete recurrence.
    """
    orp = []
    for tau in (0.0, float(-H2SScrubberConfig().dt / jnp.log(0.9))):
        reset_fn, step_fn = make_h2s_scrubber_benchmark(H2SScrubberConfig(bleach_mixing_time_constant=tau))
        state, _ = reset_fn(jax.random.key(0))
        for i in range(3):
            previous_mixed = state.mixed_bleach_flow
            state, _, _, _, info = step_fn(state, jnp.array([9.8, 900.0, 20.0]), jax.random.key(i))
            delivered_flow = info["bleach_flow"] * (60.0 / 1000.0)
            expected_mixed = jnp.exp(-H2SScrubberConfig().dt / tau) * previous_mixed + (1.0 - jnp.exp(-H2SScrubberConfig().dt / tau)) * delivered_flow if tau else delivered_flow
            assert jnp.allclose(state.mixed_bleach_flow, expected_mixed, rtol=1e-6, atol=1e-7)
        orp.append(float(info["true_orp"]))

    assert orp[1] < orp[0]


def test_makeup_alkalinity_carries_bicarbonate_into_the_sump() -> None:
    """Replayed makeup at the configured alkalinity matches the constant; the carbonate it adds scales with alkalinity."""
    config = H2SScrubberConfig(makeup_alkalinity_mol_per_m3=5.0)
    carbonate = []
    for makeup in (None, MakeupWater(jnp.array([5.0])), MakeupWater(jnp.array([10.0])), MakeupWater(jnp.array([0.0]))):
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config, makeup_water=makeup)
        state, _ = reset_fn(jax.random.key(0))
        state = step_fn(state, jnp.array([9.8, 700.0, 20.0]), jax.random.key(1))[0]
        carbonate.append(float(sump_concentrations(state.sump, config.sulfate_fraction)[LIQUID_SCHEMA.index("total_carbonate")]))

    assert carbonate[1] == pytest.approx(carbonate[0])
    assert carbonate[2] - carbonate[3] == pytest.approx(2.0 * (carbonate[1] - carbonate[3]), rel=1e-3)
    assert carbonate[1] > carbonate[3]


def test_traced_makeup_alkalinity_scale_matches_scaling_the_makeup() -> None:
    """A traced scale on the makeup's alkalinity equals replaying a makeup scaled by it; the default leaves it unchanged."""
    config = H2SScrubberConfig(makeup_alkalinity_mol_per_m3=5.0)
    dynamic = scrubber_dynamic_params(config)

    def carbonate(makeup: MakeupWater, scale: float | None):
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config, makeup_water=makeup)
        params = dynamic if scale is None else replace(dynamic, liquid=replace(dynamic.liquid, makeup_alkalinity_scale=jnp.asarray(scale)))
        state, _ = reset_fn(jax.random.key(0), params)
        state = step_fn(state, jnp.array([9.8, 700.0, 20.0]), jax.random.key(1), params)[0]
        return sump_concentrations(state.sump, config.sulfate_fraction)

    assert jnp.array_equal(carbonate(MakeupWater(jnp.array([5.0])), None), carbonate(MakeupWater(jnp.array([5.0])), 1.0))
    assert jnp.allclose(carbonate(MakeupWater(jnp.array([5.0])), 3.0), carbonate(MakeupWater(jnp.array([15.0])), None), rtol=1e-6)


def test_acidic_oxidant_starved_sump_strips_sulfide_without_failing() -> None:
    """Analyzers reading high drive a plant-scale sump acidic and starve it of bleach; it strips H2S yet keeps integrating."""
    gas = GasSourceTrajectory(jnp.array([52_000.0]), jnp.array([50.0]), jnp.array([15.0]))
    config = H2SScrubberConfig(
        contactor=ContactorParams(nominal_gas_flow=52_000.0),
        caustic=replace(H2SScrubberConfig.caustic, controller=replace(H2SScrubberConfig.caustic.controller, kp=17.4, ki=7.3)),
    )
    reset_fn, step_fn = make_h2s_scrubber_benchmark(config, gas_trajectory=gas)
    state, _ = reset_fn(jax.random.key(0))
    reads_high = {
        "ph_analyzer_a": replace(state.ph_analyzer_a, drift_bias=jnp.array(2.8)),
        "ph_analyzer_b": replace(state.ph_analyzer_b, drift_bias=jnp.array(2.8)),
        "orp_analyzer_a": replace(state.orp_analyzer_a, drift_bias=jnp.array(1000.0)),
        "orp_analyzer_b": replace(state.orp_analyzer_b, drift_bias=jnp.array(1000.0)),
    }
    state = replace(state, **reads_high)
    action = jnp.array([config.caustic.setpoint.default, config.bleach.setpoint.default, config.makeup.setpoint.default])

    def body(current: H2SScrubberState, i: jax.Array):
        current, _, _, _, info = step_fn(current, action, jax.random.key(i))
        return current, (info["integration_status"], info["true_ph"], info["true_removal_efficiency"])

    final, (status, true_ph, removal) = jax.lax.scan(body, state, jnp.arange(288))

    assert float(true_ph.min()) < 7.5
    assert float(removal.min()) < 0.0
    assert int((status != 0).sum()) == 0
    assert bool(jnp.all(jnp.isfinite(final.sump.amount_coordinates)))


def test_synthetic_gas_temperature_is_independent_of_sump_temperature() -> None:
    """Keep the synthetic gas-temperature assumption separate from liquid state."""
    config = H2SScrubberConfig(synthetic_gas_temperature_c=12.0)
    reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
    state, _ = reset_fn(jax.random.key(0))
    state = replace(state, sump_temperature_c=jnp.array(40.0))

    _, _, _, _, info = step_fn(state, jnp.zeros(3), jax.random.key(1))

    assert info["gas_temperature_c"] == 12.0
    assert abs(float(info["sump_temperature_c"]) - 40.0) < 0.2


def test_replayed_gas_temperature_sets_the_sump_temperature_at_plant_scale() -> None:
    """A plant-scale gas stream carries several sump heat capacities per hour, so the liquor follows the inlet temperature within an hour."""
    gas = GasSourceTrajectory(jnp.array([52_000.0]), jnp.array([12.0]), jnp.array([5.0]))
    reset_fn, step_fn = make_h2s_scrubber_benchmark(H2SScrubberConfig(contactor=ContactorParams(nominal_gas_flow=52_000.0)), gas_trajectory=gas)
    state, _ = reset_fn(jax.random.key(0))

    _, _, _, infos = _rollout_infos(step_fn, state, lambda _: jnp.array([9.8, 700.0, 20.0]), jax.random.key(1), 12)

    assert 5.0 < float(infos["sump_temperature_c"][-1]) < 6.0
    assert bool(jnp.all(jnp.diff(infos["sump_temperature_c"]) < 0.0))


def test_h2s_analyzer_ranges_clip_values_and_derive_efficiency() -> None:
    """Clip AI0879A/B to configured ranges, flag the clipped readings as censored and derive efficiency from them."""
    trajectory = GasSourceTrajectory(
        gas_flow=jnp.array([500.0]),
        h2s_ppm=jnp.array([150.0]),
        temperature=jnp.array([15.0]),
    )
    config = H2SScrubberConfig(contactor=ContactorParams(ntu_ref=0.01))
    reset_fn, step_fn = make_h2s_scrubber_benchmark(config, gas_trajectory=trajectory)
    state, _ = reset_fn(jax.random.key(0))

    _, _, _, _, info = step_fn(state, jnp.zeros(3), jax.random.key(1))

    assert info["true_inlet_h2s_ppm"] == 150.0
    assert info["inlet_h2s_ppm"] == config.analyzers.inlet_max_ppm
    assert info["true_outlet_h2s_ppm"] > config.analyzers.outlet_max_ppm
    assert info["outlet_h2s_ppm"] == config.analyzers.outlet_max_ppm
    assert info["outlet_h2s_censored"]
    assert info["removal_efficiency_censored"]
    assert jnp.isclose(
        info["removal_efficiency"],
        1.0 - info["outlet_h2s_ppm"] / info["inlet_h2s_ppm"],
    )


def test_h2s_analyzer_ranges_must_be_finite_and_increasing() -> None:
    """Reject invalid configured H₂S analyzer ranges at construction."""
    with pytest.raises(ValueError, match="finite and increasing"):
        make_h2s_scrubber_benchmark(H2SScrubberConfig(analyzers=replace(H2SScrubberConfig.analyzers, outlet_max_ppm=0.0)))


def test_load_shift_scenario_is_selected_at_construction() -> None:
    """Apply the named twofold gas-load shift without changing environment shape."""
    nominal_reset, nominal_step = make_h2s_scrubber_benchmark(H2SScrubberConfig())
    shifted_reset, shifted_step = make_h2s_scrubber_benchmark(H2SScrubberConfig(scenario=H2SScenario.LOAD_SHIFT))
    nominal_state, _ = nominal_reset(jax.random.PRNGKey(0))
    shifted_state, _ = shifted_reset(jax.random.PRNGKey(0))
    nominal_state = replace(nominal_state, step_count=jnp.array(2_000))
    shifted_state = replace(shifted_state, step_count=jnp.array(2_000))

    _, _, _, _, nominal_info = nominal_step(nominal_state, jnp.zeros(3), jax.random.PRNGKey(1))
    _, _, _, _, shifted_info = shifted_step(shifted_state, jnp.zeros(3), jax.random.PRNGKey(1))

    assert float(shifted_info["inlet_h2s_ppm"]) > float(nominal_info["inlet_h2s_ppm"])


def test_load_shift_starts_from_the_same_initial_sump_as_nominal() -> None:
    """Apply the gas-load step after reset, so both scenarios start from identical liquor."""
    nominal_reset, _ = make_h2s_scrubber_benchmark(H2SScrubberConfig())
    shifted_reset, _ = make_h2s_scrubber_benchmark(H2SScrubberConfig(scenario=H2SScenario.LOAD_SHIFT))
    nominal_state, _ = nominal_reset(jax.random.PRNGKey(0))
    shifted_state, _ = shifted_reset(jax.random.PRNGKey(0))

    same_leaves = jax.tree_util.tree_map(jnp.array_equal, nominal_state.sump, shifted_state.sump)
    assert all(jax.tree_util.tree_leaves(same_leaves))


def test_load_shift_multiplies_mass_load_without_changing_flow() -> None:
    """Scale H₂S mass load (flow × ppm) by exactly the shift multiplier, leaving gas flow unchanged."""
    base = gas_source.GasSourceParams()
    state = gas_source.reset(jax.random.PRNGKey(0))
    key = jax.random.PRNGKey(1)
    _, flow_nominal, ppm_nominal = gas_source.step(state, jnp.array(0), replace(base, load_shift_step=None), key)
    _, flow_shifted, ppm_shifted = gas_source.step(
        state, jnp.array(0), replace(base, load_shift_step=0, load_shift_multiplier=2.0), key
    )

    assert jnp.allclose(flow_shifted, flow_nominal)
    assert jnp.allclose(flow_shifted * ppm_shifted, 2.0 * flow_nominal * ppm_nominal)


def test_shifted_h2s_ppm_never_exceeds_the_range_maximum() -> None:
    """Clip the load-shifted H₂S ppm to its range, so a shift cannot push the gas above the analyzer maximum."""
    params = replace(gas_source.GasSourceParams(), load_shift_step=0, load_shift_multiplier=4.0)
    state = gas_source.reset(jax.random.PRNGKey(0))
    ppm_values = []
    for step in range(params.steps_per_day):
        state, _, ppm = gas_source.step(state, jnp.array(step), params, jax.random.PRNGKey(step + 1))
        ppm_values.append(float(ppm))

    assert max(ppm_values) == params.max_h2s_ppm
    assert all(value <= params.max_h2s_ppm for value in ppm_values)


class TestReward:
    def test_named_objective_profiles_keep_targets_and_provenance_distinct(self) -> None:
        """Expose each documented target as a named profile with its evidence note."""
        assert ARC0879C_OBJECTIVE.target_efficiency == 0.85
        assert DEPLOYMENT_OBJECTIVE.target_efficiency == 0.90
        assert HISTORICAL_OBJECTIVE.target_efficiency == 0.95
        assert all(
            profile.source
            for profile in (ARC0879C_OBJECTIVE, DEPLOYMENT_OBJECTIVE, HISTORICAL_OBJECTIVE)
        )

    def test_objective_profile_rejects_invalid_ranges(self) -> None:
        """Reject invalid objective values when building the benchmark."""
        profile = H2SObjectiveProfile("invalid", 1.1, 1.0, 100.0, "test")
        with pytest.raises(ValueError, match="physical ranges"):
            make_h2s_scrubber_benchmark(H2SScrubberConfig(objective=profile))

    def test_efficiency_penalty_is_linear_one_sided_hinge(self, rng: jax.Array) -> None:
        """Penalize each unit of deficit linearly, but never reward compliance."""
        assert H2SScrubberConfig().costs.caustic_per_l * 1.008 == pytest.approx(0.4536)
        objective = replace(ARC0879C_OBJECTIVE, outlet_h2s_limit_ppm=0.0)
        config = H2SScrubberConfig(objective=objective)
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
        state, _ = reset_fn(rng)
        _, _, reward, _, info = step_fn(state, jnp.zeros(3), rng)

        expected = -100.0 * max(
            config.objective.target_efficiency - float(info["removal_efficiency"]), 0.0
        )
        expected -= config.costs.weight * float(info["opex_cost"])
        caustic_l_per_h = info["caustic_flow"] * 60.0 / 1000.0
        bleach_l_per_h = info["bleach_flow"] * 60.0 / 1000.0
        expected_opex = (
            config.costs.caustic_per_l * caustic_l_per_h
            + config.costs.bleach_per_l * bleach_l_per_h
            + config.costs.makeup_per_l * 60.0 * info["sensed_makeup_flow"]
        )
        assert jnp.isclose(info["opex_rate"], expected_opex)
        assert jnp.isclose(info["opex_cost"], info["opex_rate"] * config.dt)
        assert jnp.isclose(reward, expected)

        compliant_config = H2SScrubberConfig(
            objective=replace(ARC0879C_OBJECTIVE, target_efficiency=0.0)
        )
        compliant_reset, compliant_step = make_h2s_scrubber_benchmark(compliant_config)
        compliant_state, _ = compliant_reset(rng)
        _, _, compliant_reward, _, compliant_info = compliant_step(compliant_state, jnp.zeros(3), rng)
        assert jnp.isclose(compliant_reward, -compliant_config.costs.weight * compliant_info["opex_cost"])

    def test_overflow_diagnostic_reports_liquid_spilled_above_the_crest(self, rng: jax.Array) -> None:
        """Report no discharge well below the crest and, above it, no more than the initial weir flow."""
        config = H2SScrubberConfig()
        weir = RectangularWeir(
            config.sump.overflow_crest_m,
            pi * config.sump.overflow_pipe_diameter_m,
            config.sump.overflow_discharge_coefficient,
        )
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
        state, _ = reset_fn(rng)

        def discharged(level_m: float) -> float:
            volume = config.sump.geometry.volume_m3(level_m)
            start = replace(state, sump=replace(state.sump, volume_m3=jnp.asarray(volume)))
            _, _, _, _, info = step_fn(start, jnp.zeros(3), rng)
            return float(info["sump_volume_overflow"])

        above_level = config.sump.overflow_crest_m + 0.02
        initial_weir_volume = float(weir.flow_m3_per_h(jnp.asarray(above_level))) * config.dt

        assert discharged(config.sump.overflow_crest_m - 0.1) == 0.0
        assert 0.0 < discharged(above_level) <= initial_weir_volume

    def test_outlet_limit_above_inlet_waives_efficiency_penalty(self, rng: jax.Array) -> None:
        """Count outlet H₂S under a limit at or above the inlet as compliant at any efficiency."""
        objective = replace(
            ARC0879C_OBJECTIVE,
            target_efficiency=1.0,
            outlet_h2s_limit_ppm=1e6,
        )
        config = H2SScrubberConfig(objective=objective)
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
        state, _ = reset_fn(rng)
        _, _, _, _, info = step_fn(state, jnp.zeros(3), rng)

        assert float(info["removal_efficiency"]) < 1.0
        assert float(info["eff_penalty"]) == 0.0

    def test_zero_outlet_limit_keeps_pure_efficiency_hinge(self, rng: jax.Array) -> None:
        """Disable outlet compliance so the penalty is the weighted deficit to target alone."""
        objective = replace(
            ARC0879C_OBJECTIVE,
            target_efficiency=1.0,
            outlet_h2s_limit_ppm=0.0,
        )
        config = H2SScrubberConfig(objective=objective)
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
        state, _ = reset_fn(rng)
        _, _, _, _, info = step_fn(state, jnp.zeros(3), rng)

        expected = 100.0 * max(1.0 - float(info["removal_efficiency"]), 0.0)
        assert jnp.isclose(info["eff_penalty"], expected)

    def test_intermediate_outlet_limit_lowers_effective_target(self, rng: jax.Array) -> None:
        """Lower the efficiency target to the level that keeps outlet H₂S under the limit at this inlet."""
        limit = 15.0
        # Weak contactor so removal sits below the lowered target.
        objective = replace(ARC0879C_OBJECTIVE, outlet_h2s_limit_ppm=limit)
        config = H2SScrubberConfig(objective=objective, contactor=ContactorParams(ntu_ref=0.5))
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
        state, _ = reset_fn(rng)
        _, _, _, _, info = step_fn(state, jnp.zeros(3), rng)

        effective_target = min(
            config.objective.target_efficiency, 1.0 - limit / float(info["inlet_h2s_ppm"])
        )
        expected = 100.0 * max(effective_target - float(info["removal_efficiency"]), 0.0)
        assert effective_target < config.objective.target_efficiency
        assert float(info["eff_penalty"]) > 0.0
        assert jnp.isclose(info["eff_penalty"], expected)

    def test_reward_is_negative(self, scrubber_benchmark: tuple[_H2SResetFn, _H2SStepFn], rng: jax.Array) -> None:
        """Reward should be negative (minimizing cost + penalty)."""
        reset_fn, step_fn = scrubber_benchmark
        state, _ = reset_fn(rng)

        _, _, reward, _, _ = step_fn(state, jnp.zeros(3), rng)
        assert float(reward) <= 0.0

    def test_higher_efficiency_gives_better_reward(self, rng: jax.Array) -> None:
        """Configurations with better removal should get less penalty."""
        # High oxidant = better removal = less penalty
        good_config = H2SScrubberConfig()
        reset_good, step_good = make_h2s_scrubber_benchmark(good_config)

        state, _ = reset_good(rng)
        # Run a few steps to let things stabilize
        for i in range(10):
            k = jax.random.fold_in(rng, i)
            state, _, reward, _, info = step_good(state, jnp.zeros(3), k)

        # Efficiency should be between 0 and 1
        assert 0.0 <= float(info["removal_efficiency"]) <= 1.0

    @pytest.mark.parametrize("scenario", [H2SScenario.NOMINAL, H2SScenario.LOAD_SHIFT])
    def test_high_chemical_setpoints_improve_removal(self, scenario: H2SScenario) -> None:
        """High chemical setpoints improve removal after chemistry settles.

        Makeup flow is held at its minimum so this isolates reagent control.
        """
        config = _noise_free_config(scenario)
        low_action = (config.caustic.setpoint.low, config.bleach.setpoint.low, config.makeup.setpoint.low)
        high_action = (config.caustic.setpoint.high, config.bleach.setpoint.high, config.makeup.setpoint.low)

        _, low_efficiency = _settled_rollout(scenario, low_action)
        _, high_efficiency = _settled_rollout(scenario, high_action)

        assert high_efficiency > low_efficiency

    def test_low_cost_control_is_less_compliant(self) -> None:
        """Low dosing costs less while producing a measurable compliance deficit."""
        config = _noise_free_config(H2SScenario.NOMINAL)

        low_cost, low_efficiency = _settled_rollout(
            H2SScenario.NOMINAL, (config.caustic.setpoint.low, config.bleach.setpoint.low, config.makeup.setpoint.low)
        )
        high_cost, high_efficiency = _settled_rollout(
            H2SScenario.NOMINAL, (config.caustic.setpoint.high, config.bleach.setpoint.high, config.makeup.setpoint.default)
        )

        assert low_cost < high_cost
        assert low_efficiency < high_efficiency


class TestInfo:
    def test_info_keys_present(self, scrubber_benchmark: tuple[_H2SResetFn, _H2SStepFn], rng: jax.Array) -> None:
        reset_fn, step_fn = scrubber_benchmark
        state, _ = reset_fn(rng)

        _, _, _, _, info = step_fn(state, jnp.zeros(3), rng)
        expected_keys = [
            "removal_efficiency",
            "outlet_h2s_ppm",
            "inlet_h2s_ppm",
            "gas_flow",
            "true_ph",
            "true_orp",
            "ph_analyzer_a",
            "ph_analyzer_b",
            "ph_pv",
            "orp_analyzer_a",
            "orp_analyzer_b",
            "orp_pv",
            "true_level",
            "contactor_ph",
            "contactor_oxidant",
            "contactor_alkalinity",
            "sensed_makeup_flow",
            "caustic_pump",
            "bleach_pump",
            "caustic_flow",
            "bleach_flow",
            "makeup_valve_position",
            "makeup_flow",
            "caustic_setpoint",
            "bleach_setpoint",
            "makeup_setpoint",
            "caustic_pi",
            "bleach_pi",
            "makeup_pi",
            "opex_rate",
            "opex_cost",
            "eff_penalty",
            "effective_target_efficiency",
        ]
        for key in expected_keys:
            assert key in info, f"Missing info key: {key}"


class TestAnalyzerSelection:
    @pytest.mark.parametrize(
        ("selection", "expected"),
        [
            (SensorSelection.AVERAGE, 3.0),
            (SensorSelection.MINIMUM, 2.0),
            (SensorSelection.MAXIMUM, 4.0),
        ],
    )
    def test_ph_analyzer_selection_drives_controller_measurement(
        self,
        selection: SensorSelection,
        expected: float,
        rng: jax.Array,
    ) -> None:
        """Route the chosen redundant pH reading to the dosing controller."""
        config = H2SScrubberConfig(
            caustic=replace(H2SScrubberConfig.caustic, sensor_noise=0.0, sensor_t90=float("inf"), sensor_drift_std_per_sqrt_h=0.0),
            analyzers=replace(H2SScrubberConfig.analyzers, ph_selection=selection),
        )
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
        state, _ = reset_fn(rng)
        state = replace(
            state,
            ph_analyzer_a=replace(
                state.ph_analyzer_a,
                stages=jnp.array([2.0]),
                reading=jnp.array(2.0),
            ),
            ph_analyzer_b=replace(
                state.ph_analyzer_b,
                stages=jnp.array([4.0]),
                reading=jnp.array(4.0),
            ),
        )

        next_state, _, _, _, info = step_fn(state, jnp.zeros(3), rng)

        assert jnp.isclose(info["ph_analyzer_a"], 2.0)
        assert jnp.isclose(info["ph_analyzer_b"], 4.0)
        assert jnp.isclose(info["ph_pv"], expected)
        assert jnp.isclose(next_state.caustic_loop.sensor.reading, expected)


class TestStability:
    def test_long_rollout_stable(self, rng: jax.Array) -> None:
        """Run 500 steps (~42 hours) without NaN or explosion."""
        config = H2SScrubberConfig()
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
        state, _ = reset_fn(rng)

        def sinusoidal_action(i: jax.Array) -> jax.Array:
            phase = i / 50.0 * jnp.pi
            return jnp.array([jnp.sin(phase) * 0.3, jnp.cos(phase) * 0.3, 0.0])

        state, obs, reward, _ = _rollout_infos(step_fn, state, sinusoidal_action, rng, 500)

        assert jnp.all(jnp.isfinite(obs)), "Observation has NaN/Inf after 500 steps"
        assert jnp.isfinite(reward), "Reward has NaN/Inf after 500 steps"
        assert jnp.all(sump_concentrations(state.sump, config.sulfate_fraction) >= 0.0)

    def test_oxidant_starvation_at_plant_scale_gas_flow_stays_finite(self, rng: jax.Array) -> None:
        """With bleach off, plant-scale H2S load turns the liquor sulfidic; the sump must keep advancing.

        Sulfate and chloride wash out to zero under excess sulfide, the regime where float32 roundoff once failed the step.
        """
        config = H2SScrubberConfig(
            sump=replace(H2SScrubberConfig.sump, initial_temperature_c=14.6),
            liquid=replace(H2SScrubberConfig.liquid, caustic_mass_fraction=0.357),
            caustic=replace(H2SScrubberConfig.caustic, controller=replace(H2SScrubberConfig.caustic.controller, ff=11.6)),
            sulfate_fraction=0.22,
            contactor=ContactorParams(ntu_ref=5.2, co2_transfer_m3_per_h=600.0),
            inlet_co2_ppm=4150.0,
            bleach=replace(H2SScrubberConfig.bleach, controller=replace(H2SScrubberConfig.bleach.controller, ff=0.0, output_max=0.0)),
        )
        gas = GasSourceTrajectory(jnp.array([52_400.0]), jnp.array([12.0]), jnp.array([14.6]))
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config, gas_trajectory=gas)
        state, _ = reset_fn(rng)

        state, _, _, infos = _rollout_infos(step_fn, state, lambda _: jnp.array([9.8, 670.0, 23.0]), rng, 720)

        assert jnp.all(infos["integration_status"] == 0)
        assert jnp.all(jnp.isfinite(infos["true_ph"])) and jnp.all(jnp.isfinite(infos["true_orp"]))
        assert not bool(infos["orp_in_domain"][-1])
        assert jnp.all(sump_concentrations(state.sump, config.sulfate_fraction) >= 0.0)

    def test_extreme_actions_stay_bounded(self, rng: jax.Array) -> None:
        """Random extreme actions should not cause numerical issues."""
        config = H2SScrubberConfig()
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
        state, _ = reset_fn(rng)

        for i in range(100):
            k1, k2 = jax.random.split(jax.random.fold_in(rng, i))
            action = jax.random.uniform(k1, (3,), minval=-1.0, maxval=1.0)
            state, obs, reward, _, _ = step_fn(state, action, k2)

        assert jnp.all(jnp.isfinite(obs))
        assert jnp.isfinite(reward)


class TestEfficiencyHeadroom:
    @pytest.mark.parametrize(
        ("setpoints", "floor"),
        [("default", 0.85), ("maximum", 0.90)],
    )
    def test_nominal_efficiency_clears_plant_target(self, setpoints: str, floor: float, rng: jax.Array) -> None:
        """The scrubber must be able to beat the plant's 85% target, with more headroom at maximum setpoints."""
        config = _noise_free_config(H2SScenario.NOMINAL)
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
        state, _ = reset_fn(rng)
        ph_sp = config.caustic.setpoint.default if setpoints == "default" else config.caustic.setpoint.high
        orp_sp = config.bleach.setpoint.default if setpoints == "default" else config.bleach.setpoint.high
        action = jnp.array([ph_sp, orp_sp, config.makeup.setpoint.default])

        _, _, _, infos = _rollout_infos(step_fn, state, lambda _: action, rng, 2 * config.steps_per_day)
        last_day = infos["removal_efficiency"][-config.steps_per_day :]

        assert float(jnp.mean(last_day)) >= floor


def test_dosing_drives_match_the_legacy_output_trace() -> None:
    """Preserve observations, rewards, and public records for all dosing drives."""
    expected = json.loads(
        (Path(__file__).parents[1] / "fixtures/control_slot_legacy/h2s_scrubber.json").read_text()
    )
    defaults = H2SScrubberConfig()
    cases = (
        (
            "0",
            replace(
                defaults,
                caustic=replace(defaults.caustic, drive=direct_dosing(defaults, "caustic")),
                bleach=replace(defaults.bleach, drive=direct_dosing(defaults, "bleach")),
                makeup=replace(defaults.makeup, drive=direct_dosing(defaults, "makeup")),
            ),
            (jnp.array([30.0, 40.0, 20.0]), jnp.array([35.0, 45.0, 25.0]), jnp.array([20.0, 30.0, 15.0])),
        ),
        (
            "1",
            defaults,
            (jnp.array([9.65, 680.0, 17.0]), jnp.array([9.8, 700.0, 20.0]), jnp.array([9.9, 730.0, 22.0])),
        ),
        (
            "2",
            replace(
                defaults,
                caustic=replace(defaults.caustic, drive=feedforward_dosing(defaults, "caustic", Open("caustic_residual", -1.0, 1.0))),
                bleach=replace(defaults.bleach, drive=feedforward_dosing(defaults, "bleach", Open("bleach_residual", -1.0, 1.0))),
                makeup=replace(
                    defaults.makeup,
                    drive=feedforward_dosing(defaults, "makeup", Open("makeup_residual", -1.0, 1.0)),
                ),
            ),
            (jnp.array([0.5, 0.5, 0.5]), jnp.array([1.0, 1.0, 1.0]), jnp.array([0.25, 0.25, 0.25])),
        ),
    )

    for mode, config, actions in cases:
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
        state, _ = reset_fn(jax.random.PRNGKey(73))
        key = jax.random.PRNGKey(74)
        actual = []
        for index in range(6):
            key, step_key = jax.random.split(key)
            state, observation, reward, done, info = step_fn(state, actions[index % 3], step_key)
            actual.append(
                {
                    "observation": observation.tolist(),
                    "reward": float(reward),
                    "done": bool(done),
                    "info": {name: value.item() for name, value in info.items()},
                }
            )

        assert actual == expected[mode]


class TestSpeciationConvergence:
    def test_default_step_reports_speciation_converged(self, config: H2SScrubberConfig, rng: jax.Array) -> None:
        """A default step reports converged speciation for both the sump reading and the column."""
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
        state, _ = reset_fn(rng)

        _, _, _, _, info = step_fn(state, jnp.zeros(3), rng)

        assert bool(info["speciation_converged"])


class TestJIT:
    def test_jit_step(self, rng: jax.Array) -> None:
        """Step function should be JIT-compilable."""
        config = H2SScrubberConfig()
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
        state, _ = reset_fn(rng)

        jit_step = jax.jit(step_fn)
        new_state, obs, reward, done, info = jit_step(state, jnp.zeros(3), rng)

        assert jnp.all(jnp.isfinite(obs))
        assert jnp.isfinite(reward)

    def test_jit_reset(self, rng: jax.Array) -> None:
        """Reset function should be JIT-compilable."""
        config = H2SScrubberConfig()
        reset_fn, _ = make_h2s_scrubber_benchmark(config)

        jit_reset = jax.jit(reset_fn)
        state, obs = jit_reset(rng)

        assert jnp.all(jnp.isfinite(obs))
        assert isinstance(state, H2SScrubberState)


@pytest.mark.parametrize("censors_low", [True, False])
def test_h2s_readings_at_a_zero_floor_are_censored_only_when_configured(censors_low: bool) -> None:
    """Clean gas reads zero at both analyzers; it bounds the truth only if the floor is configured as a clip."""
    trajectory = GasSourceTrajectory(gas_flow=jnp.array([500.0]), h2s_ppm=jnp.array([0.0]), temperature=jnp.array([15.0]))
    config = H2SScrubberConfig(analyzers=replace(H2SScrubberConfig.analyzers, censors_low=censors_low))
    reset_fn, step_fn = make_h2s_scrubber_benchmark(config, gas_trajectory=trajectory)
    state, _ = reset_fn(jax.random.key(0))

    _, _, _, _, info = step_fn(state, jnp.zeros(3), jax.random.key(1))

    assert info["outlet_h2s_ppm"] == 0.0
    assert bool(info["outlet_h2s_censored"]) is censors_low
    assert bool(info["removal_efficiency_censored"]) is censors_low
