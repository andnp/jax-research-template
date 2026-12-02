import jax.numpy as jnp
from process_control.compliance.composite_sample import advance, reset


def test_composite_sample_closes_after_a_flow_weighted_window() -> None:
    """
    A two-hour composite closes at its boundary and weights each concentration by sampled flow.
    """
    state = reset()
    state, first = advance(state, jnp.asarray(2.0), jnp.asarray(1.0), jnp.asarray(12.0), 1.0, 2.0)
    assert not first.closed

    state, second = advance(state, jnp.asarray(10.0), jnp.asarray(3.0), jnp.asarray(12.0), 1.0, 2.0)

    assert second.closed
    assert second.assessed
    assert jnp.allclose(second.value, 8.0)
    assert state.elapsed == 0.0


def test_cold_composite_closes_without_assessment() -> None:
    """
    A closed composite at reactor temperature below 12 °C is not assessed.
    """
    state = reset()
    state, _ = advance(state, jnp.asarray(8.0), jnp.asarray(1.0), jnp.asarray(12.0), 1.0, 2.0)

    _, output = advance(state, jnp.asarray(9.0), jnp.asarray(1.0), jnp.asarray(11.9), 1.0, 2.0)

    assert output.closed
    assert not output.assessed
