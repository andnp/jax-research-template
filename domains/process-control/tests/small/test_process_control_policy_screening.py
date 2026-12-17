"""Contracts for matched policy screening across model vectors and regimes."""

import jax
import jax.numpy as jnp
import pytest
from process_control_benchmarks.screening import (
    PairedScores,
    RolloutScore,
    ScreeningDesign,
    has_rank_reversal,
    reversing_models,
    screen_policies,
    summarize_regime,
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


def test_summarize_regime_reports_coverage_and_reversals() -> None:
    """
    Summaries retain wins, losses, ties, and failed-seed coverage.
    """
    incumbent = RolloutScore(jnp.zeros((4, 2)), jnp.zeros((4, 2), dtype=jnp.int32), {})
    candidate = RolloutScore(
        jnp.asarray([[1.0, 3.0], [-1.0, -1.0], [1.0, -1.0], [100.0, 100.0]]),
        jnp.asarray([[0, 0], [0, 0], [0, 0], [0, 1]], dtype=jnp.int32),
        {},
    )
    summary = summarize_regime(PairedScores(incumbent, candidate))

    assert (summary.valid_pairs, summary.invalid_pairs) == (7, 1)
    assert summary.model_deltas == (2.0, -1.0, 0.0, None)
    assert summary.mean_delta == 1.0 / 3.0
    assert summary.worst_delta == -1.0
    assert summary.win_fraction == 1.0 / 3.0
    assert has_rank_reversal(summary.model_deltas)
    reverse = summarize_regime(PairedScores(candidate, incumbent))
    assert reversing_models({"low": summary, "high": reverse}) == (0, 1)


def test_invalid_scores_have_no_complete_model_aggregates() -> None:
    """
    Nonfinite scores, diagnostics, and failure codes invalidate seed pairs.

    An incomplete model cannot win or create a rank reversal.
    """
    incumbent = RolloutScore(jnp.zeros((2, 2)), jnp.zeros((2, 2), dtype=jnp.int32), {})
    candidate = RolloutScore(
        jnp.asarray([[jnp.nan, 1.0], [2.0, 3.0]]),
        jnp.asarray([[0, 0], [1, 0]], dtype=jnp.int32),
        {"metric": jnp.asarray([[0.0, jnp.nan], [0.0, 0.0]])},
    )
    summary = summarize_regime(PairedScores(incumbent, candidate))

    assert (summary.valid_pairs, summary.invalid_pairs) == (1, 3)
    assert summary.model_deltas == (None, None)
    assert summary.mean_delta is None and summary.worst_delta is None and summary.win_fraction is None
    assert not has_rank_reversal(summary.model_deltas)


def test_screening_design_and_rollout_shape_validation() -> None:
    """
    Reject ambiguous designs and vector-valued scalar diagnostics.
    """
    with pytest.raises(ValueError):
        ScreeningDesign(jnp.ones((1, 1)), ("low",), (1, 1))
    with pytest.raises(ValueError):
        ScreeningDesign(jnp.ones((1, 1)), (" ",), (1,))
    with pytest.raises(ValueError):
        ScreeningDesign(jnp.asarray([[jnp.nan]]), ("low",), (1,))

    def malformed(regime: str, vector: jax.Array, key: jax.Array) -> RolloutScore:
        del regime, vector, key
        return RolloutScore(jnp.asarray(0.0), jnp.asarray(0), {"bad": jnp.ones(2)})

    with pytest.raises(ValueError, match="model-by-seed"):
        screen_policies(ScreeningDesign(jnp.ones((1, 1)), ("low",), (1,)), incumbent=malformed, candidate=malformed)
