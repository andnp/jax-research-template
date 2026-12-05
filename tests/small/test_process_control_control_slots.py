from dataclasses import dataclass

import jax
import jax.numpy as jnp
import pytest
from process_control.control_slots.action_space import ActionSpace
from process_control.control_slots.sources import Fixed, Offset, Open, Schedule, evaluate_setpoint, evaluate_source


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


def _context_shift(context: object) -> jnp.ndarray:
    if not isinstance(context, _Context):
        raise TypeError("context must be _Context")
    return jnp.asarray(context.shift)
