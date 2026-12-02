"""Numerical stability of the flowsheet-based combined N+P benchmark across its action space."""

import itertools
from collections.abc import Callable

import jax
import jax.numpy as jnp
from process_control.benchmarks.combined_np import CombinedNPConfig, make_combined_np_benchmark

_DO_INDEX = 7
_TOL = 1e-3


def _action_corners(n_dims: int) -> jax.Array:
    return jnp.array(list(itertools.product([0.0, 1.0], repeat=n_dims)))


def _rollout_zone_states(reset: Callable, step: Callable, action: jax.Array, n_steps: int, seed: int):
    state, _ = reset(jax.random.PRNGKey(seed))

    def scan(state: object, key: jax.Array):
        state, _obs, _reward, _done, _info = step(state, action, key)
        zones = jnp.stack([state.anaerobic_state, state.anoxic_state, state.aerobic_state])
        return state, zones

    def run(state: object):
        return jax.lax.scan(scan, state, jax.random.split(jax.random.PRNGKey(seed + 1), n_steps))

    _, zones = jax.jit(run)(state)
    return zones  # (n_steps, 3, N_COMPONENTS)


def _assert_finite_and_bounded(zones: jax.Array, s_o_sat: float) -> None:
    assert bool(jnp.all(jnp.isfinite(zones)))
    assert bool(jnp.all(zones >= -_TOL))
    do = zones[..., _DO_INDEX]
    assert bool(jnp.all(do <= s_o_sat + _TOL))


class TestCombinedNPStabilityAcrossActionSpace:
    def test_states_stay_finite_and_bounded_at_action_corners(self) -> None:
        """Combined N/P additionally action-controls kLa itself (up to
        config.kla_max), so this sweeps all 16 corners of the 4D action space."""
        config = CombinedNPConfig()
        reset, step = make_combined_np_benchmark(config)
        n_steps = 2 * config.steps_per_day

        for action in _action_corners(4):
            zones = _rollout_zone_states(reset, step, action, n_steps, seed=0)
            _assert_finite_and_bounded(zones, config.s_o_sat)

    def test_worst_corner_stays_finite_and_bounded_across_seeds(self) -> None:
        """Full aeration and recycle with no dosing (the corner that previously overshot DO)
        stays finite and physically bounded for every noise seed over one day."""
        config = CombinedNPConfig()
        reset, step = make_combined_np_benchmark(config)
        action = jnp.array([1.0, 1.0, 0.0, 0.0])

        for seed in range(5):
            zones = _rollout_zone_states(reset, step, action, config.steps_per_day, seed=seed)
            _assert_finite_and_bounded(zones, config.s_o_sat)
