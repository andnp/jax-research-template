"""Tests for slow, bounded parameter drift."""

import jax
import jax.numpy as jnp
import numpy as np
from process_control.scenarios.drift import ou_ar1_step
from process_control.scenarios.parameter_drift import bounded_around, drift_reset, slow_drift


def _rollout(timescales: list[float], steps: int, seed: int = 0):
    drift = slow_drift(timescales)
    key = jax.random.key(seed)
    persistence = drift.persistence

    def body(excursion: jax.Array, i: jax.Array):
        excursion = ou_ar1_step(
            excursion,
            persistence,
            jnp.sqrt(1.0 - persistence**2),
            jax.random.fold_in(key, i),
        )
        return excursion, excursion

    return np.asarray(jax.lax.scan(body, drift_reset(drift, jax.random.fold_in(key, steps)), jnp.arange(steps))[1])


class TestSlowDrift:
    def test_excursions_are_stationary_with_unit_spread(self) -> None:
        """Long rollouts keep zero mean and unit spread, so a draw's drift neither grows nor dies away."""
        path = _rollout([50.0, 200.0], 200_000)

        assert path.shape == (200_000, 2)
        assert np.allclose(path.mean(axis=0), 0.0, atol=0.1)
        assert np.allclose(path.std(axis=0), 1.0, atol=0.1)

    def test_autocorrelation_falls_to_one_over_e_at_the_timescale(self) -> None:
        """The lag-τ autocorrelation is about e⁻¹ for each parameter's own τ."""
        timescales = [50.0, 200.0]
        path = _rollout(timescales, 200_000)

        for column, timescale in enumerate(timescales):
            lag = int(timescale)
            correlation = np.corrcoef(path[:-lag, column], path[lag:, column])[0, 1]
            assert abs(correlation - np.exp(-1.0)) < 0.05

    def test_rollout_is_deterministic_given_the_key(self) -> None:
        """The same key replays the same excursions; another key does not."""
        assert np.array_equal(_rollout([10.0], 100, seed=3), _rollout([10.0], 100, seed=3))
        assert not np.array_equal(_rollout([10.0], 100, seed=3), _rollout([10.0], 100, seed=4))


class TestBoundedAround:
    def test_zero_excursion_returns_the_centre_exactly(self) -> None:
        """No excursion leaves the drawn value bit-identical."""
        centre = jnp.array([0.3, -404.2])

        assert jnp.array_equal(bounded_around(centre, jnp.zeros(2), jnp.array([0.0, -423.0]), jnp.array([1.0, -403.0])), centre)

    def test_extreme_excursions_stay_inside_the_bounds(self) -> None:
        """However large the excursion, the value stays within [low, high] and moves toward the excursion's bound."""
        centre, low, high = jnp.full(4, 0.8), jnp.zeros(4), jnp.ones(4)
        values = bounded_around(centre, jnp.array([-50.0, -1.0, 1.0, 50.0]), low, high)

        assert jnp.all((values >= low) & (values <= high))
        assert values[0] < values[1] < 0.8 < values[2] < values[3]
