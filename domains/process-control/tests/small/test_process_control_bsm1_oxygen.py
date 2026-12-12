import jax.numpy as jnp
from process_control.units.bsm1_oxygen import BSM1_PRESSURE_PA, bsm1_oxygen_saturation


def test_bsm1_oxygen_saturation_matches_the_reference_temperature() -> None:
    """The BSM1 convention returns 8 g/m3 at its 15 C calibration point."""
    assert BSM1_PRESSURE_PA == 101325.0
    assert jnp.allclose(bsm1_oxygen_saturation(jnp.array(15.0)), 8.0)


def test_bsm1_oxygen_saturation_decreases_as_water_warms() -> None:
    """The scaled solubility correlation retains its temperature direction."""
    cold = bsm1_oxygen_saturation(jnp.array(10.0))
    warm = bsm1_oxygen_saturation(jnp.array(20.0))

    assert cold > 8.0 > warm
