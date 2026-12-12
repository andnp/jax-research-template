import jax.numpy as jnp
from process_control.economics.membrane_energy import membrane_energy


def test_pump_energy_is_hydraulic_work_over_efficiency() -> None:
    """Pump energy uses TMP times permeate volume divided by efficiency and joules per kWh."""
    pump, scour = membrane_energy(jnp.array(1e5), jnp.array(2.0), 0.1, 0.8, 0.02, 100.0, jnp.array(0.0))

    assert jnp.allclose(pump, 1e5 * 2.0 * 0.1 / 0.8 / 3.6e6)
    assert float(scour) == 0.0


def test_scour_energy_scales_with_intensity_and_area() -> None:
    """Air-scour energy is rated power density times area, intensity, and run time."""
    pump, scour = membrane_energy(jnp.array(0.0), jnp.array(0.0), 0.05, 0.7, 0.02, 100.0, jnp.array(0.5))

    assert float(pump) == 0.0
    assert jnp.allclose(scour, 0.02 * 100.0 * 0.5 * 0.05)
