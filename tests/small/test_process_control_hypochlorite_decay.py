import jax
import jax.numpy as jnp
import pytest
from process_control.units.h2s_scrubber.hypochlorite_decay import HypochloriteDecay, HypochloriteDecayParams
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA


def _rates(params: HypochloriteDecayParams, temperature_k: float) -> jax.Array:
    state = jnp.zeros(len(LIQUID_SCHEMA.names)).at[LIQUID_SCHEMA.index("free_chlorine")].set(8.0)
    return HypochloriteDecay().add_to(jnp.zeros_like(state), state, params.signals(), jnp.asarray(temperature_k))


def test_hypochlorite_decay_conserves_chlorine_atoms_as_chloride() -> None:
    """At the reference temperature, first-order loss from chlorine appears in chloride."""
    rates = _rates(HypochloriteDecayParams(rate_per_h=0.05, activation_temperature_k=9000.0), 293.15)

    assert rates[LIQUID_SCHEMA.index("free_chlorine")] == pytest.approx(-0.4)
    assert rates[LIQUID_SCHEMA.index("chloride")] == pytest.approx(0.4)


def test_hypochlorite_decay_uses_its_arrhenius_temperature_factor() -> None:
    """The rate increases with temperature according to the configured activation term."""
    params = HypochloriteDecayParams(rate_per_h=0.05, activation_temperature_k=9000.0)
    cold = _rates(params, 293.15)[LIQUID_SCHEMA.index("free_chlorine")]
    warm = _rates(params, 303.15)[LIQUID_SCHEMA.index("free_chlorine")]

    assert warm / cold == pytest.approx(2.753, rel=1e-3)
