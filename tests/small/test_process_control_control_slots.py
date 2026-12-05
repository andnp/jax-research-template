from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import pytest
from process_control.control_slots.action_space import ActionSpace
from process_control.control_slots.loop import Loop, PIControllerAdapter
from process_control.control_slots.modulator import DutyCycle, Modulator, apply_modulator
from process_control.control_slots.sources import Fixed, Offset, Open, Schedule, evaluate_setpoint, evaluate_source
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.controllers.pi_controller import PIControllerParams, PIControllerState, step_with_diagnostics


@dataclass(frozen=True)
class _Context:
    shift: float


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


def _context_shift(context: object) -> jnp.ndarray:
    if not isinstance(context, _Context):
        raise TypeError("context must be _Context")
    return jnp.asarray(context.shift)
