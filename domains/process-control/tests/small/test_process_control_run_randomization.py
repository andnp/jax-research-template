"""Tests for per-run draws with slow drift wrapped around a benchmark's traced parameters."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from process_control.benchmarks.h2s_scrubber import H2SDynamicParams, H2SScrubberConfig, make_h2s_scrubber_benchmark, scrubber_dynamic_params
from process_control.chemistry.redox import ElectrodeCalibration
from process_control.scenarios.parameter_drift import SlowDrift, slow_drift
from process_control.scenarios.run_randomization import randomize

ACTION = jnp.array([9.8, 700.0, 20.0])


@dataclass(frozen=True)
class OrpOffsetRandomization:
    """The ORP offset drawn per run within ±spread of the configured one, plus `gain` mV per unit excursion."""

    drift: SlowDrift
    spread: float
    gain: float

    def draw(self, key: jax.Array):
        return jax.random.uniform(key, minval=-self.spread, maxval=self.spread)

    def params(self, config: H2SScrubberConfig, run: jax.Array, excursion: jax.Array) -> H2SDynamicParams:
        base = scrubber_dynamic_params(config)
        if self.spread == 0.0 and self.gain == 0.0:
            return base
        electrode = ElectrodeCalibration(config.liquid.electrode.offset_mv + run + self.gain * excursion[0], config.liquid.electrode.slope_factor)
        return replace(base, liquid=replace(base.liquid, electrode=electrode))


def _orp_trace(reset: Callable[..., tuple], step: Callable[..., tuple], seed: int, steps: int = 3):
    state, _ = reset(jax.random.key(seed))
    orp = []
    for i in range(steps):
        state, _, _, _, info = step(state, ACTION, jax.random.key(100 + i))
        orp.append(float(info["true_orp"]))
    return orp, state


def _randomized(randomization: OrpOffsetRandomization):
    config = H2SScrubberConfig()
    return randomize(*make_h2s_scrubber_benchmark(config), config, randomization)


class TestRandomize:
    def test_no_randomization_reproduces_the_plain_benchmark(self) -> None:
        """Parameters equal to the configuration's give the plain benchmark's trace exactly: the plant's noise is untouched."""
        plain, _ = _orp_trace(*make_h2s_scrubber_benchmark(H2SScrubberConfig()), seed=0)
        wrapped, _ = _orp_trace(*_randomized(OrpOffsetRandomization(slow_drift([10.0]), 0.0, 0.0)), seed=0)

        assert wrapped == plain

    def test_draw_is_held_for_the_run_while_the_excursion_moves(self) -> None:
        """Stepping keeps the run's draw and advances its drift."""
        reset, step = _randomized(OrpOffsetRandomization(slow_drift([10.0]), 30.0, 5.0))
        initial, _ = reset(jax.random.key(0))
        _, stepped = _orp_trace(reset, step, seed=0)

        assert jnp.array_equal(stepped.run, initial.run)
        assert stepped.excursion.shape == (1,)
        assert not jnp.array_equal(stepped.excursion, initial.excursion)

    def test_draws_are_deterministic_given_the_key_and_reach_the_plant(self) -> None:
        """The same reset key gives the same draw and trace; another key gives another draw and a different ORP."""
        reset, step = _randomized(OrpOffsetRandomization(slow_drift([10.0]), 30.0, 5.0))
        first, first_state = _orp_trace(reset, step, seed=0)
        again, again_state = _orp_trace(reset, step, seed=0)
        other, other_state = _orp_trace(reset, step, seed=1)

        assert first == again and jnp.array_equal(first_state.run, again_state.run)
        assert not jnp.array_equal(first_state.run, other_state.run)
        assert first != other
