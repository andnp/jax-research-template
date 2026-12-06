from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import pytest
from process_control.control_slots.action_space import ActionSpace
from process_control.control_slots.evaluation import ControlSlotsState, initial_state, latch_open_actions, step_controls
from process_control.control_slots.loop import Loop, PIControllerAdapter, PIDControllerAdapter
from process_control.control_slots.modulator import DutyCycle, Modulator, apply_modulator
from process_control.control_slots.sources import Fixed, Offset, Open, Schedule, evaluate_setpoint, evaluate_source
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.controllers.pi_controller import PIControllerParams, PIControllerState, step_with_diagnostics
from process_control.controllers.pid_controller import PIDControllerParams, PIDControllerState
from process_control.controllers.pid_controller import step_with_diagnostics as pid_step_with_diagnostics


@dataclass(frozen=True)
class _Context:
    shift: float


def _pi_state(state: ControlSlotsState, name: str = "kla") -> PIControllerState:
    loop_state = state.loop_states[name]
    if not isinstance(loop_state, PIControllerState):
        raise AssertionError("expected a PI loop state")
    return loop_state


def test_sources_resolve_fixed_scheduled_and_open_values() -> None:
    """Fixed, scheduled, and open sources resolve from their declared inputs."""
    schedule = Schedule(lambda time, context: time + _context_shift(context))
    context = _Context(shift=2.0)

    values = {
        "direct": jnp.asarray(3.5),
    }

    assert jnp.array_equal(evaluate_source(Fixed(1.25), values, jnp.asarray(4.0), context), jnp.asarray(1.25))
    assert jnp.array_equal(evaluate_source(schedule, values, jnp.asarray(4.0), context), jnp.asarray(6.0))
    assert jnp.array_equal(evaluate_source(Open("direct", 0.0, 5.0), values, jnp.asarray(4.0), context), values["direct"])


def test_offset_adds_open_delta_to_fixed_setpoint() -> None:
    """An open offset adjusts its fixed base setpoint."""
    source = Offset(Fixed(2.0), Open("delta", -1.0, 1.0))

    result = evaluate_setpoint(source, {"delta": jnp.asarray(0.25)}, jnp.asarray(0.0), None)

    assert jnp.array_equal(result, jnp.asarray(2.25))


def test_open_source_rejects_nonpositive_decision_period() -> None:
    """A configured decision period must advance by at least one interval."""
    with pytest.raises(ValueError, match="period must be positive"):
        Open("dose", 0.0, 1.0, period=0)


def test_action_space_collects_open_sources_in_declaration_order() -> None:
    """Only open declarations enter the action space, in source order."""
    space = ActionSpace.collect(
        (
            Fixed(1.0),
            Schedule(lambda time, context: time),
            Open("direct", 0.0, 2.0, period=12),
            Offset(Fixed(3.0), Open("delta", -1.0, 1.0)),
            Open("fast", 0.0, 1.0, period=8),
        ),
        default_period=60,
    )

    assert space.names == ("direct", "delta", "fast")
    assert space.periods == (12, 60, 8)
    assert space.env_step_period == 4


def test_action_space_requires_shared_open_names_to_match_bounds_and_periods() -> None:
    """Shared names can combine handles only when both bounds and timing agree."""
    with pytest.raises(ValueError, match="mismatched bounds"):
        ActionSpace.collect((Open("shared", 0.0, 1.0), Open("shared", 0.0, 2.0)), 1)
    with pytest.raises(ValueError, match="mismatched decision periods"):
        ActionSpace.collect((Open("shared", 0.0, 1.0, period=1), Open("shared", 0.0, 1.0, period=2)), 1)


def test_action_space_uses_passed_default_period_and_roundtrips_in_x64() -> None:
    """Omitted periods inherit the benchmark default and encoding preserves x64 values."""
    with jax.enable_x64(True):
        space = ActionSpace.collect((Open("fast", 0.0, 2.0, period=4),), default_period=6)
        default_space = ActionSpace.collect((Open("slow", -1.0, 1.0),), default_period=10)
        actions = {"fast": jnp.asarray(1.75, dtype=jnp.float64)}
        empty_space = ActionSpace.collect((Fixed(1.0),), default_period=10)

        encoded = space.encode(actions)
        decoded = space.decode(encoded)

        assert space.periods == (4,)
        assert space.env_step_period == 4
        assert default_space.periods == (10,)
        assert encoded.dtype == jnp.float64
        assert jnp.array_equal(encoded, jnp.asarray([1.75], dtype=jnp.float64))
        assert jnp.array_equal(decoded["fast"], actions["fast"])
        assert empty_space.encode({}).dtype == jnp.asarray(0.0).dtype


def test_empty_action_space_keeps_benchmark_default_step_period() -> None:
    """A declaration set without open sources still has a valid environment cadence."""
    space = ActionSpace.collect((Fixed(1.0),), default_period=5)

    assert space.names == ()
    assert space.env_step_period == 5


def test_pi_loop_matches_shared_diagnostics_with_zero_residual() -> None:
    """The slot adapter preserves the existing PI state and output when residual is zero."""
    params = PIControllerParams(2.0, 0.5, 1.0, 0.0, 10.0, max_integral=20.0)
    adapter = PIControllerAdapter(params)
    state = PIControllerState(integral=jnp.asarray(0.5))
    loop = Loop(
        adapter,
        "measurement",
        Fixed(4.0),
        LoopModeCodes(remote=1, local=0),
        residual=Open("residual", -1.0, 1.0),
    )

    actual_state, record = adapter.step_with_diagnostics(
        state, jnp.asarray(2.0), jnp.asarray(4.0), jnp.asarray(0.0), 0.0, 10.0, jnp.asarray(0.25)
    )
    expected_state, expected = step_with_diagnostics(state, jnp.asarray(2.0), jnp.asarray(4.0), params, jnp.asarray(0.25))

    assert loop.mode == 0
    assert jnp.array_equal(actual_state.integral, expected_state.integral)
    assert jnp.array_equal(record.raw, expected.raw)
    assert jnp.array_equal(record.applied, expected.saturated)
    assert jnp.array_equal(record.saturated, expected.is_saturated)


def test_pi_loop_initial_output_seeds_bumpless_controller_state() -> None:
    """The adapter starts its loop state at the requested resting output."""
    params = PIControllerParams(kp=2.0, ki=1.0, ff=5.0, output_min=0.0, output_max=10.0)
    adapter = PIControllerAdapter(params, initial_output=8.0)
    state = adapter.reset(jax.random.PRNGKey(0))

    _, result = adapter.step_with_diagnostics(
        state,
        measurement=jnp.array(0.0),
        setpoint=jnp.array(0.0),
        residual=jnp.array(0.0),
        low=0.0,
        high=10.0,
        dt=jnp.array(0.1),
    )

    assert jnp.allclose(result.applied, 8.0)


def test_pi_loop_residual_shifts_output_before_handle_clipping() -> None:
    """A residual changes the applied command while diagnostics retain the raw PI output."""
    params = PIControllerParams(0.0, 0.0, 2.0, 0.0, 10.0, max_integral=0.0)
    adapter = PIControllerAdapter(params)

    _, record = adapter.step_with_diagnostics(
        PIControllerState.create(), jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(1.5), 0.0, 10.0, jnp.asarray(1.0)
    )

    assert jnp.array_equal(record.raw, jnp.asarray(2.0))
    assert jnp.array_equal(record.applied, jnp.asarray(3.5))
    assert not bool(record.saturated)


def test_pi_loop_backcalculates_against_residual_limited_command() -> None:
    """Integral tracking includes residual saturation and does not fight the applied command."""
    params = PIControllerParams(0.0, 1.0, 4.0, 0.0, 10.0, tracking_time=1.0)
    adapter = PIControllerAdapter(params)
    state = PIControllerState.create()
    measurement = jnp.asarray(0.0)
    setpoint = jnp.asarray(0.0)
    dt = jnp.asarray(1.0)

    tracked, saturated = adapter.step_with_diagnostics(
        state, measurement, setpoint, jnp.asarray(8.0), 0.0, 10.0, dt
    )
    _, recovered = adapter.step_with_diagnostics(
        tracked, measurement, setpoint, jnp.asarray(0.0), 0.0, 10.0, dt
    )
    expected, expected_saturated = step_with_diagnostics(
        state, measurement, setpoint, replace(params, ff=params.ff + 8.0), dt
    )
    _, expected_recovered = step_with_diagnostics(expected, measurement, setpoint, params, dt)

    assert bool(saturated.saturated)
    assert jnp.array_equal(saturated.applied, jnp.asarray(10.0))
    assert jnp.array_equal(tracked.integral, expected.integral)
    assert jnp.array_equal(saturated.applied, expected_saturated.saturated)
    assert jnp.array_equal(recovered.applied, expected_recovered.saturated)


def test_pid_loop_adapter_preserves_pid_residual_semantics() -> None:
    """
    Apply the residual through the same PID saturation and state update as the controller.
    """
    params = PIDControllerParams(2.0, 0.5, 0.25, 1.0, 0.0, 10.0, max_integral=20.0)
    adapter = PIDControllerAdapter(params)
    state = PIDControllerState.create()
    measurement = jnp.asarray(2.0)
    setpoint = jnp.asarray(4.0)
    residual = jnp.asarray(1.5)
    dt = jnp.asarray(0.25)

    actual_state, actual = adapter.step_with_diagnostics(state, measurement, setpoint, residual, 0.0, 10.0, dt)
    expected_state, expected = pid_step_with_diagnostics(state, measurement, setpoint, replace(params, ff=params.ff + residual), dt)

    assert jnp.array_equal(actual_state.pi.integral, expected_state.pi.integral)
    assert jnp.array_equal(actual_state.derivative.previous_measurement, expected_state.derivative.previous_measurement)
    assert jnp.array_equal(actual.raw, expected.raw - residual)
    assert jnp.array_equal(actual.applied, expected.saturated)


def test_duty_cycle_modulator_gates_each_declared_handle() -> None:
    """The open fraction gates every modulated handle and leaves others intact."""
    modulator = Modulator(("kla_3", "kla_4"), DutyCycle(period=4.0), Open("fraction", 0.0, 1.0))
    commands = {
        "kla_3": jnp.asarray([5.0, 5.0, 5.0, 5.0]),
        "kla_4": jnp.asarray([3.0, 3.0, 3.0, 3.0]),
        "q_a": jnp.asarray([2.0, 2.0, 2.0, 2.0]),
    }

    active = modulator.active({"fraction": jnp.asarray(0.5)}, jnp.arange(4.0), None)
    actual = apply_modulator(modulator, commands, active)

    assert jnp.array_equal(actual["kla_3"], jnp.asarray([5.0, 5.0, 0.0, 0.0]))
    assert jnp.array_equal(actual["kla_4"], jnp.asarray([3.0, 3.0, 0.0, 0.0]))
    assert jnp.array_equal(actual["q_a"], commands["q_a"])


def test_duty_cycle_holds_modulated_pi_integral_while_off() -> None:
    """A loop on an off handle preserves its integral using the shared PI hold semantics."""
    params = PIControllerParams(0.0, 1.0, 0.0, 0.0, 10.0, max_integral=100.0)
    drive = Loop(
        PIControllerAdapter(params),
        "oxygen",
        Fixed(2.0),
        LoopModeCodes(remote=1, local=0),
    )
    drives = {"kla": drive}
    modulator = Modulator(("kla",), DutyCycle(period=4.0), Fixed(0.0))
    modulators = (modulator,)
    space = ActionSpace.collect((drive, modulator), default_period=1)
    state = initial_state(drives, space, jax.random.PRNGKey(4))
    dt = jnp.asarray(1.0)

    result = step_controls(
        drives,
        modulators,
        {"kla": (0.0, 10.0)},
        state,
        jnp.asarray(0.0),
        None,
        {"oxygen": jnp.asarray(0.0)},
        dt,
    )
    expected_state, expected = step_with_diagnostics(_pi_state(state), jnp.asarray(0.0), jnp.asarray(2.0), params, dt, hold=True)

    assert jnp.array_equal(_pi_state(result.state).integral, expected_state.integral)
    assert jnp.array_equal(_pi_state(result.state).integral, _pi_state(state).integral)
    assert jnp.array_equal(result.loops["kla"].raw_output, expected.raw)
    assert jnp.array_equal(result.commands["kla"], jnp.asarray(0.0))


def test_open_sources_hold_values_until_their_own_decision_period() -> None:
    """Open values latch per environment step while loops advance each control interval."""
    drive = Loop(
        PIControllerAdapter(PIControllerParams(0.0, 1.0, 0.0, -100.0, 100.0, max_integral=100.0)),
        "oxygen",
        Open("setpoint", 0.0, 10.0, period=4),
        LoopModeCodes(remote=1, local=0),
        residual=Open("residual", -2.0, 2.0, period=2),
    )
    drives = {"kla": drive}
    space = ActionSpace.collect((drive,), default_period=12)
    state = initial_state(drives, space, jax.random.PRNGKey(0))
    env_actions = (
        {"setpoint": jnp.asarray(2.0), "residual": jnp.asarray(1.0)},
        {"setpoint": jnp.asarray(9.0), "residual": jnp.asarray(0.5)},
        {"setpoint": jnp.asarray(9.0), "residual": jnp.asarray(0.0)},
    )
    env_results = []
    for env_step, actions in enumerate(env_actions):
        state = latch_open_actions(space, state, actions)
        result = step_controls(
            drives,
            (),
            {"kla": (-100.0, 100.0)},
            state,
            jnp.asarray(env_step * space.env_step_period),
            None,
            {"oxygen": jnp.asarray(0.0)},
            jnp.asarray(1.0),
        )
        state = result.state
        for control_offset in range(1, space.env_step_period):
            result = step_controls(
                drives,
                (),
                {"kla": (-100.0, 100.0)},
                state,
                jnp.asarray(env_step * space.env_step_period + control_offset),
                None,
                {"oxygen": jnp.asarray(0.0)},
                jnp.asarray(1.0),
            )
            state = result.state
        env_results.append(result)

    first, second, third = env_results

    assert space.env_step_period == 2
    assert jnp.array_equal(first.state.held_open_values["setpoint"], jnp.asarray(2.0))
    assert jnp.array_equal(first.state.steps_until_decision["setpoint"], jnp.asarray(1))
    assert jnp.array_equal(second.state.held_open_values["setpoint"], jnp.asarray(2.0))
    assert jnp.array_equal(second.state.steps_until_decision["setpoint"], jnp.asarray(0))
    assert jnp.array_equal(second.state.held_open_values["residual"], jnp.asarray(0.5))
    assert jnp.array_equal(first.commands["kla"], jnp.asarray(5.0))
    assert jnp.array_equal(_pi_state(first.state).integral, jnp.asarray(4.0))
    assert jnp.array_equal(second.commands["kla"], jnp.asarray(8.5))
    assert jnp.array_equal(_pi_state(second.state).integral, jnp.asarray(8.0))
    assert jnp.array_equal(third.state.held_open_values["setpoint"], jnp.asarray(9.0))
    assert jnp.array_equal(_pi_state(third.state).integral, jnp.asarray(26.0))
    assert bool(second.loops["kla"].saturated == jnp.asarray(False))
    assert jnp.array_equal(third.loops["kla"].mode, jnp.asarray(1, dtype=jnp.int32))


def test_jitted_vmap_control_evaluation_matches_each_lane() -> None:
    """Batched control evaluation preserves per-lane commands, records, and held values."""
    with jax.enable_x64(True):
        drive = Loop(
            PIControllerAdapter(PIControllerParams(1.5, 0.25, 0.5, 0.0, 5.0, max_integral=10.0)),
            "oxygen",
            Offset(Fixed(2.0), Open("offset", -1.0, 1.0, period=2)),
            LoopModeCodes(remote=1, local=0),
            residual=Open("residual", -1.0, 1.0),
        )
        drives = {"kla": drive, "carbon": Open("carbon", 0.0, 4.0)}
        modulators = (Modulator(("carbon",), DutyCycle(4.0), Open("fraction", 0.0, 1.0)),)
        space = ActionSpace.collect((*drives.values(), *modulators), default_period=4)
        state = initial_state(drives, space, jax.random.PRNGKey(3))
        actions = {
            "offset": jnp.asarray([0.1, -0.2, 0.3], dtype=jnp.float64),
            "residual": jnp.asarray([0.0, 0.2, -0.1], dtype=jnp.float64),
            "carbon": jnp.asarray([1.0, 2.0, 3.0], dtype=jnp.float64),
            "fraction": jnp.asarray([0.5, 0.75, 1.0], dtype=jnp.float64),
        }
        oxygen = jnp.asarray([0.5, 1.0, 1.5], dtype=jnp.float64)

        def evaluate_lane(lane_actions: dict[str, jax.Array], lane_oxygen: jax.Array):
            latched = latch_open_actions(space, state, lane_actions)
            return step_controls(
                drives,
                modulators,
                {"kla": (0.0, 5.0), "carbon": (0.0, 4.0)},
                latched,
                jnp.asarray(1.0, dtype=jnp.float64),
                None,
                {"oxygen": lane_oxygen},
                jnp.asarray(0.25, dtype=jnp.float64),
            )

        batched = jax.jit(jax.vmap(evaluate_lane))(actions, oxygen)
        individual = [evaluate_lane({name: values[index] for name, values in actions.items()}, oxygen[index]) for index in range(3)]

        for index, result in enumerate(individual):
            assert jnp.allclose(batched.commands["kla"][index], result.commands["kla"], rtol=1e-12, atol=1e-12)
            assert jnp.allclose(batched.commands["carbon"][index], result.commands["carbon"], rtol=1e-12, atol=1e-12)
            assert jnp.allclose(
                batched.loops["kla"].applied_command[index], result.loops["kla"].applied_command, rtol=1e-12, atol=1e-12
            )
            assert jnp.allclose(
                batched.state.held_open_values["offset"][index], result.state.held_open_values["offset"], rtol=1e-12, atol=1e-12
            )


def _context_shift(context: object) -> jnp.ndarray:
    if not isinstance(context, _Context):
        raise TypeError("context must be _Context")
    return jnp.asarray(context.shift)
