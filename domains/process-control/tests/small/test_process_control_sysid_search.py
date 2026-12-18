"""Contracts for Sobol and cross-entropy parameter search."""

import jax
import jax.numpy as jnp
from process_control.model import Params
from process_control.sysid.calibration_residuals import replay_rmse_sum
from process_control.sysid.parameter_space import ParameterCoordinate, ParameterSpace
from process_control.sysid.search import (
    SearchResult,
    SearchState,
    _sobol_unit_points,
    score_candidates,
    sobol_candidates,
)
from process_control.sysid.search_refine import cross_entropy_search, near_optimal_parameters


def _space_and_params() -> tuple[ParameterSpace, Params]:
    params = Params(nodes={"n": {"gain": jnp.array(2.0)}}, instruments={})
    space = ParameterSpace((ParameterCoordinate("gain", ".nodes['n']['gain']", 0.0, 4.0),), params)
    return space, params


def _objective(params: Params) -> jax.Array:
    node = params.nodes["n"]
    assert isinstance(node, dict)
    gain = node["gain"]
    assert isinstance(gain, jax.Array)
    return (gain - 1.0) ** 2


def test_sobol_candidates_and_batched_scores_are_bounded() -> None:
    """Generate repeatable in-bounds candidates and score each Params pytree."""
    space, params = _space_and_params()
    candidates = sobol_candidates(space, 8, seed=7)

    scores = score_candidates(space, params, candidates, _objective)

    assert candidates.shape == (8, 1)
    assert jnp.all((candidates >= 0.0) & (candidates <= 4.0))
    assert scores.shape == (8,)
    assert jnp.array_equal(candidates, sobol_candidates(space, 8, seed=7))


def test_unscrambled_sobol_points_match_known_sequences() -> None:
    """Construct the published first points in two and three dimensions."""
    expected = jnp.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.75, 0.25, 0.25],
            [0.25, 0.75, 0.75],
            [0.375, 0.375, 0.625],
            [0.875, 0.875, 0.125],
            [0.625, 0.125, 0.875],
            [0.125, 0.625, 0.375],
        ]
    )

    assert jnp.array_equal(_sobol_unit_points(3, 8, seed=0, scramble=False), expected)
    assert jnp.array_equal(_sobol_unit_points(2, 8, seed=0, scramble=False), expected[:, :2])


def test_cross_entropy_returns_near_optimal_ranges_from_scored_sets() -> None:
    """Keep search candidates bounded and derive ranges from explicit selection."""
    space, params = _space_and_params()
    generations: list[tuple[int, jax.Array, jax.Array, SearchState]] = []

    def record_generation(
        index: int, candidates: jax.Array, scores: jax.Array, state: SearchState
    ) -> None:
        generations.append((index, candidates, scores, state))

    result = cross_entropy_search(
        space,
        params,
        _objective,
        jax.random.key(3),
        16,
        0.25,
        3,
        generation_callback=record_generation,
    )

    selected = near_optimal_parameters(result, space, score_excess=0.1, quantiles=(0.0, 1.0))

    assert result.candidates.shape == (48, 1)
    assert result.scores.shape == (48,)
    assert jnp.all((result.candidates >= 0.0) & (result.candidates <= 4.0))
    assert selected.vectors.shape[0] > 0
    assert selected.ranges[0].sample_count == selected.vectors.shape[0]
    assert selected.ranges[0].lower <= selected.ranges[0].upper
    assert len(generations) == 3
    assert [generation for generation, _, _, _ in generations] == [1, 2, 3]
    assert all(candidates.shape == (16, 1) for _, candidates, _, _ in generations)
    assert all(scores.shape == (16,) for _, _, scores, _ in generations)


def test_cross_entropy_excludes_failed_replays_from_state_updates() -> None:
    """Keep failed finite-looking replays in raw history without letting them become elites.

    A failed candidate must not change the best score or the next sampling distribution.
    """
    space, params = _space_and_params()

    def objective(candidate: Params) -> jax.Array:
        gain = space.encode(candidate)[0]
        failure_count = (gain < 2.0).astype(jnp.int32)
        return replay_rmse_sum(
            gain[None, None], jnp.ones((1, 1), dtype=bool), failure_count=failure_count
        )

    result = cross_entropy_search(
        space, params, objective, jax.random.key(17), 32, 1.0, 1, smoothing=0.0
    )
    assert result.state is not None
    valid = result.candidates[:, 0] >= 2.0
    eligible = result.candidates[valid, 0]
    assert jnp.any(~valid)
    assert jnp.all(jnp.isnan(result.scores[~valid]))
    assert jnp.allclose(result.state.mean, eligible.mean())
    assert jnp.allclose(
        result.state.scale, eligible.std()
    )
    assert jnp.allclose(result.best_vector[0], eligible.min())
    assert jnp.allclose(result.best_score, eligible.min())


def test_cross_entropy_resume_matches_uninterrupted_search() -> None:
    """Resume from a two-generation checkpoint and match one four-generation run bitwise.

    Generation callbacks restart numbering at one on each resumed invocation.
    """
    space, params = _space_and_params()
    whole = cross_entropy_search(space, params, _objective, jax.random.key(11), 8, 0.25, 4)
    first = cross_entropy_search(space, params, _objective, jax.random.key(11), 8, 0.25, 2)
    resumed_generations: list[int] = []

    def record_generation(
        index: int, candidates: jax.Array, scores: jax.Array, state: SearchState
    ) -> None:
        resumed_generations.append(index)

    resumed = cross_entropy_search(
        space,
        params,
        _objective,
        jax.random.key(999),
        8,
        0.25,
        2,
        initial_state=first.state,
        generation_callback=record_generation,
    )

    assert jnp.array_equal(whole.candidates, jnp.concatenate((first.candidates, resumed.candidates)))
    assert jnp.array_equal(whole.scores, jnp.concatenate((first.scores, resumed.scores)))
    assert whole.state is not None
    assert resumed.state is not None
    assert jnp.array_equal(jax.random.key_data(whole.state.key), jax.random.key_data(resumed.state.key))
    assert jnp.array_equal(whole.state.mean, resumed.state.mean)
    assert jnp.array_equal(whole.state.scale, resumed.state.scale)
    assert resumed_generations == [1, 2]


def test_near_optimal_selection_ignores_non_finite_scores() -> None:
    """Keep invalid objective values out of empirical parameter ranges."""
    space, params = _space_and_params()
    candidates = jnp.asarray([[1.0], [3.0]])

    def objective(candidate: Params) -> jax.Array:
        node = candidate.nodes["n"]
        assert isinstance(node, dict)
        gain = node["gain"]
        assert isinstance(gain, jax.Array)
        return jnp.where(gain < 2.0, 0.0, jnp.nan)

    scores = score_candidates(space, params, candidates, objective)
    result = SearchResult(candidates, scores, candidates[0], scores[0], (0.0,))
    selected = near_optimal_parameters(result, space, score_excess=0.1, quantiles=(0.0, 1.0))

    assert scores[0] == 0.0
    assert jnp.isnan(scores[1])
    assert jnp.array_equal(selected.vectors, candidates[:1])
