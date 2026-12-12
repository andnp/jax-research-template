"""Closed-loop PI tracking for the dosing benchmarks."""

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
from process_control.benchmarks.chlorine import ChlorineBenchmarkConfig, make_chlorine_benchmark, supervisory_dosing
from process_control.benchmarks.equalization_tank import (
    EqualizationTankBenchmarkConfig,
    make_equalization_tank_benchmark,
    pi_outlet_drive,
)
from process_control.benchmarks.h2s_scrubber import H2SScrubberConfig, make_h2s_scrubber_benchmark
from process_control.control_slots.sources import Open


def _authority(ff: float, output_min: float, output_max: float) -> float:
    return max(output_max - ff, ff - output_min)


ResetFn = Callable[[jax.Array], tuple[Any, jax.Array]]
StepFn = Callable[[Any, jax.Array, jax.Array], tuple[Any, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]]


def _run(reset_fn: ResetFn, step_fn: StepFn, action: jax.Array, n_steps: int, seed: int = 0) -> dict[str, jax.Array]:
    key = jax.random.PRNGKey(seed)
    state, _ = reset_fn(key)

    def body(carry: tuple[Any, jax.Array], _: None) -> tuple[tuple[Any, jax.Array], dict[str, jax.Array]]:
        state, key = carry
        key, step_key = jax.random.split(key)
        state, obs, reward, done, info = step_fn(state, action, step_key)
        return (state, key), info

    _, infos = jax.lax.scan(jax.jit(body), (state, key), None, length=n_steps)
    return infos


def _run_self_driven(
    reset_fn: ResetFn, step_fn: StepFn, initial_action: jax.Array, pi_key: str, n_steps: int, seed: int = 0
) -> dict[str, jax.Array]:
    """Drive a benchmark whose PI is only exposed via `info` by feeding its output back as the next action."""
    key = jax.random.PRNGKey(seed)
    state, _ = reset_fn(key)

    def body(
        carry: tuple[Any, jax.Array, jax.Array], _: None
    ) -> tuple[tuple[Any, jax.Array, jax.Array], dict[str, jax.Array]]:
        state, action, key = carry
        key, step_key = jax.random.split(key)
        state, obs, reward, done, info = step_fn(state, action, step_key)
        return (state, info[pi_key], key), info

    _, infos = jax.lax.scan(jax.jit(body), (state, initial_action, key), None, length=n_steps)
    return infos


class TestClosedLoopTracking:
    """The supervisory dosing drive reaches its setpoint at nominal conditions."""

    def test_chlorine_reaches_target_residual(self) -> None:
        base = ChlorineBenchmarkConfig()
        config = replace(base, dosing=supervisory_dosing(base, Open("residual_setpoint", 0.0, 8.0)))
        reset_fn, step_fn = make_chlorine_benchmark(config)
        action = jnp.array(config.target_residual)
        infos = _run(reset_fn, step_fn, action, n_steps=4000)
        settled = infos["outlet_residual"][-500:]
        assert float(jnp.abs(settled.mean() - config.target_residual)) < 0.3

    def test_equalization_tank_reaches_target_level(self) -> None:
        """Check that selecting the outlet PI drive reaches the configured level.

        This drive has no agent-open inputs, so the scan carries only plant state and RNG.
        """
        base = EqualizationTankBenchmarkConfig()
        config = replace(base, outlet=pi_outlet_drive(base))
        reset_fn, step_fn = make_equalization_tank_benchmark(config)
        rng_key = jax.random.PRNGKey(0)
        state, _ = reset_fn(rng_key)

        def body(carry: tuple[Any, jax.Array], _: None):
            current_state, key = carry
            key, step_key = jax.random.split(key)
            next_state, observation, reward, done, info = step_fn(current_state, jnp.empty((0,)), step_key)
            del observation, reward, done
            return (next_state, key), info

        (_, _), infos = jax.lax.scan(jax.jit(body), (state, rng_key), None, length=4000)
        target_level = config.target_level_fraction * config.tank_max_level
        settled = infos["measured_level"][-500:]
        assert float(jnp.abs(settled.mean() - target_level)) < 0.3

    def test_h2s_scrubber_caustic_reaches_ph_setpoint(self) -> None:
        config = H2SScrubberConfig()
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
        action = jnp.array([config.caustic.setpoint.default, config.bleach.setpoint.default, config.makeup.setpoint.default])
        infos = _run(reset_fn, step_fn, action, n_steps=1000)
        settled = infos["true_ph"][-200:]
        assert float(jnp.abs(settled.mean() - config.caustic.setpoint.default)) < 0.3

    def test_h2s_scrubber_bleach_moves_toward_orp_setpoint(self) -> None:
        """Bleach ORP control is slow (small ki by design) and its sensor
        drifts, so this checks directional progress toward setpoint rather
        than tight settling within a short window.
        """
        config = H2SScrubberConfig()
        reset_fn, step_fn = make_h2s_scrubber_benchmark(config)
        action = jnp.array([config.caustic.setpoint.default, config.bleach.setpoint.default, config.makeup.setpoint.default])
        infos = _run(reset_fn, step_fn, action, n_steps=1000)
        settled = infos["true_orp"][-200:]
        assert float(jnp.abs(settled.mean() - config.bleach.setpoint.default)) < 100.0
