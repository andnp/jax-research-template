import jax
import jax.numpy as jnp
import pytest
from process_control.scheduling import Schedule, held_sample, periodic_event, sample_and_hold


def test_schedule_evaluates_its_function_at_time_with_context() -> None:
    """A schedule passes the step time and context to its function unchanged."""
    schedule = Schedule(lambda time, context: time + context["shift"])

    assert schedule.function(jnp.asarray(4.0), {"shift": jnp.asarray(2.0)}) == 6.0


def test_periodic_event_respects_period_and_phase() -> None:
    """A periodic task fires only on its configured phase within each period."""
    steps = jnp.arange(13)
    actual = jax.jit(periodic_event, static_argnums=(1, 2))(steps, 6, 2)

    assert jnp.array_equal(actual, jnp.array([False, False, True, False, False, False, False, False, True, False, False, False, False]))


def test_periodic_event_rejects_nonpositive_period() -> None:
    """A zero-length cadence is rejected before it reaches JAX modulo."""
    with pytest.raises(ValueError, match="period_steps must be positive"):
        periodic_event(jnp.array(0), 0)


def test_sample_and_hold_updates_or_retains_nested_signals() -> None:
    """Nested signal values update together or retain their prior sample under JIT."""
    held = {"flow": jnp.array(2.0), "chemistry": (jnp.array(8.5),)}
    sampled = {"flow": jnp.array(4.0), "chemistry": (jnp.array(9.0),)}
    update = jax.jit(sample_and_hold)

    retained = update(held, sampled, jnp.array(False))
    refreshed = update(held, sampled, jnp.array(True))

    assert jnp.allclose(retained["flow"], held["flow"])
    assert jnp.allclose(retained["chemistry"][0], held["chemistry"][0])
    assert jnp.allclose(refreshed["flow"], sampled["flow"])
    assert jnp.allclose(refreshed["chemistry"][0], sampled["chemistry"][0])


def test_held_sample_indexes_each_leaf_and_holds_its_last_sample() -> None:
    """Every leaf is read at the step, and a step past a leaf's end reads its final sample."""
    trajectory = {"flow": jnp.array([1.0, 2.0, 3.0]), "modes": jnp.array([[32, 16], [16, 16], [8, 32]])}
    sample = jax.jit(held_sample)

    assert float(sample(trajectory, jnp.array(1))["flow"]) == 2.0
    assert sample(trajectory, jnp.array(7))["modes"].tolist() == [8, 32]
