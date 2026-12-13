import jax.numpy as jnp

from process_control.fields import PrescribedContext


def test_prescribed_context_derives_kelvin_from_the_shared_celsius_signal() -> None:
    """A context can use the same Celsius signal as the reactor and convert its outlet to Kelvin."""
    context = PrescribedContext(
        pressure_pa=101_325.0,
        temperature_signal="temperature_c",
        temperature_offset_k=273.15,
    )

    group = context.group(("outlet",))
    result = context.evaluate(("outlet",), {"temperature_c": jnp.asarray(25.0)})

    assert group.input_names == ("temperature_c",)
    assert jnp.allclose(result.values[0], 298.15)
