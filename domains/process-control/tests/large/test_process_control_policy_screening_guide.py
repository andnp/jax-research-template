"""Execute the policy-screening guide as a complete workflow."""

import re
from pathlib import Path

import jax.numpy as jnp
from process_control_benchmarks.screening import PairedScores, RegimeSummary


def test_policy_screening_guide_runs_matched_regime_evaluation() -> None:
    """
    The documented workflow produces complete finite paired results.

    Both regimes should execute all model and seed pairs with different dynamics.
    """
    guide = Path(__file__).parents[2] / "docs" / "policy-screening.md"
    block = re.search(r"```python\n(.*?)\n```", guide.read_text(), re.DOTALL)
    assert block is not None
    namespace: dict[str, object] = {}
    exec(compile(block.group(1), str(guide), "exec"), namespace)

    summaries = namespace["summaries"]
    screened = namespace["screened"]
    assert isinstance(summaries, dict) and isinstance(screened, dict)
    assert set(summaries) == {"low", "high"}
    for regime in summaries:
        summary = summaries[regime]
        scores = screened[regime]
        assert isinstance(summary, RegimeSummary)
        assert isinstance(scores, PairedScores)
        assert (summary.valid_pairs, summary.invalid_pairs) == (4, 0)
        for rollout in (scores.incumbent, scores.candidate):
            overflow = rollout.metrics["peak_overflow_flow"]
            assert overflow.shape == (2, 2)
            assert jnp.all(jnp.isfinite(overflow))
    assert summaries["low"].model_deltas != summaries["high"].model_deltas
