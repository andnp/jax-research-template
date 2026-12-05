from dataclasses import dataclass

import jax.numpy as jnp
import pytest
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


def _context_shift(context: object) -> jnp.ndarray:
    if not isinstance(context, _Context):
        raise TypeError("context must be _Context")
    return jnp.asarray(context.shift)
