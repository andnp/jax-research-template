from collections.abc import Mapping

import jax
import jax.numpy as jnp
import pytest
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA
from process_control.units.residual_rate import ResidualRate, ResidualRateParams, feature_ranges, zero_residual

CARBONATE = "total_carbonate"
CHLORIDE = "chloride"
SULFIDE = "total_sulfide"


def _state(**amounts: float) -> jax.Array:
    state = jnp.zeros(len(LIQUID_SCHEMA.names))
    for name, value in amounts.items():
        state = state.at[LIQUID_SCHEMA.index(name)].set(value)
    return state


def _rate(
    *,
    stoichiometry: tuple[tuple[str, float], ...] = ((CARBONATE, 1.0),),
    concentration: tuple[str, ...] = (),
    signal: tuple[tuple[str, str], ...] = (),
    temperature: bool = False,
) -> ResidualRate:
    return ResidualRate(
        "test",
        LIQUID_SCHEMA,
        stoichiometry,
        concentration_features=concentration,
        signal_features=signal,
        temperature_feature=temperature,
    )


def _add(
    rate: ResidualRate,
    params: ResidualRateParams,
    state: jax.Array,
    features: Mapping[str, jax.Array] | None = None,
    temperature_k: float = 293.15,
) -> jax.Array:
    total = jnp.zeros_like(state)
    signals: dict[str, jax.Array] = params.signals(rate)
    signals.update(features or {})
    return rate.add_to(total, state, signals, jnp.asarray(temperature_k), jnp.zeros(()), jnp.ones(()))


def test_zero_weights_add_exactly_nothing() -> None:
    """An unfitted residual leaves the rate bitwise unchanged."""
    rate = _rate(concentration=(CHLORIDE,), temperature=True)
    state = _state(**{CHLORIDE: 30.0, CARBONATE: 4.0})

    total = _add(rate, zero_residual(rate), state)

    assert bool(jnp.all(total == 0.0))


def test_rate_moves_only_declared_channels_in_declared_ratio() -> None:
    """The intercept rate is scaled by each stoichiometric coefficient and touches no other channel."""
    rate = _rate(stoichiometry=((SULFIDE, -1.0), (CARBONATE, 2.0)))
    params = ResidualRateParams(jnp.array([0.5]), jnp.zeros(0), jnp.zeros(0))

    total = _add(rate, params, _state(**{SULFIDE: 1e6}))

    assert jnp.allclose(total[LIQUID_SCHEMA.index(SULFIDE)], -0.5)
    assert jnp.allclose(total[LIQUID_SCHEMA.index(CARBONATE)], 1.0)
    untouched = [i for i, name in enumerate(LIQUID_SCHEMA.names) if name not in (SULFIDE, CARBONATE)]
    assert bool(jnp.all(total[jnp.array(untouched)] == 0.0))


def test_features_outside_their_range_are_held_at_the_bound() -> None:
    """A feature above its fitted upper bound contributes the rate at that bound, not its extrapolation."""
    rate = _rate(concentration=(CHLORIDE,))
    params = ResidualRateParams(jnp.array([2.0, 0.0]), jnp.array([0.0]), jnp.array([1.0]))

    inside = _add(rate, params, _state(**{CHLORIDE: 1.0}))
    above = _add(rate, params, _state(**{CHLORIDE: 5.0}))
    below = _add(rate, params, _state(**{CHLORIDE: -3.0}))

    assert jnp.allclose(inside[LIQUID_SCHEMA.index(CARBONATE)], 2.0)
    assert jnp.allclose(above[LIQUID_SCHEMA.index(CARBONATE)], 2.0)
    assert jnp.allclose(below[LIQUID_SCHEMA.index(CARBONATE)], 0.0)


def test_signal_and_temperature_features_enter_linearly() -> None:
    """Signal and temperature features are weighted in declared order, with the intercept last."""
    rate = _rate(signal=(("flow_signal", "m3/h"),), temperature=True)
    params = ResidualRateParams(jnp.array([0.1, 0.01, 1.0]), jnp.array([-jnp.inf, -jnp.inf]), jnp.array([jnp.inf, jnp.inf]))

    total = _add(rate, params, _state(), features={"flow_signal": jnp.asarray(10.0)}, temperature_k=300.0)

    assert jnp.allclose(total[LIQUID_SCHEMA.index(CARBONATE)], 0.1 * 10.0 + 0.01 * 300.0 + 1.0)


def test_removal_scales_with_the_monod_factor_of_the_removed_channel() -> None:
    """Removal halves at the half-saturation concentration and stops at or below zero, for every channel in the vector."""
    rate = _rate(stoichiometry=((SULFIDE, -1.0), (CARBONATE, 2.0)))
    params = ResidualRateParams(jnp.array([0.5]), jnp.zeros(0), jnp.zeros(0))
    indices = jnp.array([LIQUID_SCHEMA.index(SULFIDE), LIQUID_SCHEMA.index(CARBONATE)])

    half = _add(rate, params, _state(**{SULFIDE: rate.half_saturation}))
    empty = _add(rate, params, _state())
    negative = _add(rate, params, _state(**{SULFIDE: -1.0}))

    assert jnp.allclose(half[indices], jnp.array([-0.25, 0.5]))
    assert bool(jnp.all(empty == 0.0))
    assert bool(jnp.all(negative == 0.0))


def test_production_does_not_depend_on_the_produced_channel() -> None:
    """A residual that only adds a channel runs at its full rate even when none is present."""
    rate = _rate()
    params = ResidualRateParams(jnp.array([0.5]), jnp.zeros(0), jnp.zeros(0))

    total = _add(rate, params, _state())

    assert jnp.allclose(total[LIQUID_SCHEMA.index(CARBONATE)], 0.5)


def test_sustained_removal_never_drives_a_channel_negative() -> None:
    """Hours of strong constant removal empty the channel but leave it non-negative."""
    rate = _rate()
    params = ResidualRateParams(jnp.array([-16.0]), jnp.zeros(0), jnp.zeros(0))
    step_h = 1.0 / 192.0

    def advance(state: jax.Array, _: None) -> tuple[jax.Array, jax.Array]:
        following = state + step_h * _add(rate, params, state)
        return following, following[LIQUID_SCHEMA.index(CARBONATE)]

    _, carbonate = jax.lax.scan(advance, _state(**{CARBONATE: 4.7}), None, length=192 * 6)

    assert bool(jnp.all(carbonate >= 0.0))
    assert float(carbonate[-1]) < 1e-3


@pytest.mark.parametrize("half_saturation", [0.0, -1.0, float("inf"), float("nan")])
def test_construction_rejects_unusable_half_saturation(half_saturation: float) -> None:
    """The availability factor needs a positive finite half-saturation."""
    with pytest.raises(ValueError, match="half_saturation"):
        ResidualRate("test", LIQUID_SCHEMA, ((CARBONATE, 1.0),), half_saturation=half_saturation)


def test_leading_batch_axes_broadcast_per_row() -> None:
    """Each row of a batched state gets its own features."""
    rate = _rate(concentration=(CHLORIDE,))
    params = ResidualRateParams(jnp.array([3.0, 0.0]), jnp.array([-jnp.inf]), jnp.array([jnp.inf]))
    states = jnp.stack([_state(**{CHLORIDE: 1.0}), _state(**{CHLORIDE: 2.0})])

    total = _add(rate, params, states)

    assert jnp.allclose(total[:, LIQUID_SCHEMA.index(CARBONATE)], jnp.array([3.0, 6.0]))


def test_feature_ranges_ignore_nan_over_leading_axes() -> None:
    """Fitted bounds come from the observed minimum and maximum of each feature."""
    features = jnp.array([[1.0, jnp.nan], [4.0, 2.0], [-1.0, 5.0]])

    lower, upper = feature_ranges(features)

    assert jnp.allclose(lower, jnp.array([-1.0, 2.0]))
    assert jnp.allclose(upper, jnp.array([4.0, 5.0]))


def test_construction_rejects_unknown_or_repeated_channels() -> None:
    """A residual may only name schema channels, each at most once in its stoichiometry."""
    with pytest.raises(ValueError, match="not in its schema"):
        _rate(stoichiometry=(("not_a_channel", 1.0),))
    with pytest.raises(ValueError, match="repeats a stoichiometric channel"):
        _rate(stoichiometry=((CARBONATE, 1.0), (CARBONATE, -1.0)))
    with pytest.raises(ValueError, match="non-empty"):
        _rate(stoichiometry=())
