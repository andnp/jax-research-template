import jax.numpy as jnp
import pytest
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.units.monod_uptake import MonodUptakeSource

SCHEMA = ComponentSchema(
    names=("ammonia_n", "nitrate_n"),
    particulate=(False, False),
    tss_factor=(0.0, 0.0),
    bases=(
        ComponentBasis("mg/L as N", Quantity.PROXY, "N"),
        ComponentBasis("mg/L as N", Quantity.PROXY, "N"),
    ),
)
SOURCE = MonodUptakeSource(SCHEMA, "ammonia_n", "nitrification_max_rate", "ammonia_half_saturation")
PARAMS = {"nitrification_max_rate": jnp.asarray(9.5), "ammonia_half_saturation": jnp.asarray(1.0)}


def _uptake(ammonia: float) -> jnp.ndarray:
    return SOURCE.add_to(jnp.zeros(2), jnp.asarray((ammonia, 5.0)), PARAMS, jnp.asarray(293.15), jnp.asarray(800.0), jnp.asarray(4000.0))


@pytest.mark.parametrize(("ammonia", "expected"), [(1.0, -4.75), (3.0, -7.125), (0.0, 0.0), (-0.5, 0.0)])
def test_uptake_follows_the_saturating_rate_and_never_creates_substrate(ammonia: float, expected: float) -> None:
    """Half the maximum rate at the half-saturation concentration; a negative state takes nothing."""
    rates = _uptake(ammonia)

    assert rates[0] == pytest.approx(expected)
    assert rates[1] == 0.0


def test_uptake_reads_its_parameters_under_the_declared_names() -> None:
    """The reactor passes the parameters named by the source, so two uptakes can share one reactor."""
    assert SOURCE.parameter_names == ("nitrification_max_rate", "ammonia_half_saturation")
    assert SOURCE.signals == ()
