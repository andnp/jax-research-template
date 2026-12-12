import jax.numpy as jnp
from process_control.compliance.rolling_average import advance, mean, reset


def test_rolling_average_is_flow_weighted_and_evicts_old_samples() -> None:
    """
    A full window averages by flow, then replaces the oldest sample on the next update.
    """
    state = reset(2)
    state = advance(state, jnp.asarray(2.0), jnp.asarray(1.0))
    state = advance(state, jnp.asarray(10.0), jnp.asarray(3.0))
    assert jnp.allclose(mean(state), 8.0)

    state = advance(state, jnp.asarray(6.0), jnp.asarray(1.0))

    assert jnp.allclose(mean(state), 9.0)


def test_rolling_average_reports_partial_windows() -> None:
    """
    A partially filled window returns the mean of the samples received so far.
    """
    state = advance(reset(3), jnp.asarray(4.0), jnp.asarray(2.0))

    assert jnp.allclose(mean(state), 4.0)
