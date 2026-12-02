import jax.numpy as jnp
from process_control.units.asm1 import ASM1_ACCESS
from process_control.units.asm1_parameters import ASM1Params
from process_control.units.asm1_rates import ASM1Kinetics, asm1_reaction_rates


def test_rate_kernel_maps_read_vectors_to_declared_write_vectors() -> None:
    """A batch of ASM1 reads produces finite rates for each declared write channel."""
    reads = jnp.zeros((2, len(ASM1_ACCESS.reads))).at[:, 0].set(5.0).at[:, 2].set(2500.0).at[:, 4].set(2.0)

    rates = asm1_reaction_rates(reads, ASM1Params())

    assert rates.shape == (2, len(ASM1_ACCESS.writes))
    assert jnp.all(jnp.isfinite(rates))


def test_kinetics_at_reference_temperature_uses_uncorrected_parameters() -> None:
    """At 15 C the wrapped kinetics match the direct reaction-rate evaluation."""
    reads = jnp.array([5.0, 60.0, 2500.0, 150.0, 2.0, 6.0, 4.0, 1.0, 4.0])
    params = ASM1Params()

    actual = ASM1Kinetics().rates(reads, jnp.array(288.15), params)
    expected = asm1_reaction_rates(reads, params)

    assert jnp.array_equal(actual, expected)
