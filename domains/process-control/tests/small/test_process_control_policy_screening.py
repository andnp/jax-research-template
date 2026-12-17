"""Contracts for matched policy screening across model vectors and regimes."""

import jax
import jax.numpy as jnp
from process_control_benchmarks.screening import (
    RolloutScore,
    ScreeningDesign,
    screen_policies,
)


def test_screen_policies_matches_keys_across_models_and_regimes() -> None:
    """
    Pair policies on identical keys while preserving raw scalar diagnostics.

    Candidate deltas include only its declared model and regime effects.
    """
    design = ScreeningDesign(
        jnp.asarray([[1.0, 10.0], [2.0, 20.0]]),
        ("low", "high"),
        (11, 23, 47),
    )

    def rollout(regime: str, vector: jax.Array, key: jax.Array) -> RolloutScore:
        noise = jax.random.normal(key)
        return RolloutScore(
            noise + vector[0] * (regime == "high"),
            jnp.asarray(0),
            {"constraint": vector[1] + noise},
        )

    def candidate(regime: str, vector: jax.Array, key: jax.Array) -> RolloutScore:
        result = rollout(regime, vector, key)
        effect = vector[0] + (0.5 if regime == "low" else -0.25)
        return result._replace(score=result.score + effect)

    screened = screen_policies(design, incumbent=rollout, candidate=candidate)
    noise = jnp.stack([jax.random.normal(jax.random.key(seed)) for seed in design.seeds])
    for regime, regime_effect in (("low", 0.5), ("high", -0.25)):
        paired = screened[regime]
        assert paired.delta.shape == (2, 3)
        expected_delta = design.vectors[:, 0, None] + regime_effect
        assert jnp.allclose(paired.delta, expected_delta)
        assert jnp.allclose(paired.incumbent.score, noise[None, :] + design.vectors[:, 0, None] * (regime == "high"))
        assert jnp.allclose(paired.incumbent.metrics["constraint"], noise[None, :] + design.vectors[:, 1, None])
