import jax.numpy as jnp
from process_control.units.asm2d import ASM2dParams, reactions_asm2d
from process_control.units.asm2d_kinetics import ASM2D_ACCESS, ASM2D_SCHEMA, ASM2dKinetics


def test_kinetics_adapter_preserves_all_reaction_rates() -> None:
    """The kinetic source returns the existing ASM2d rates in the established 17-channel order."""
    state = jnp.array([30.0, 7.0, 900.0, 80.0, 2400.0, 120.0, 440.0, 1.5, 6.0, 9.0, 1.0, 3.0, 5.0, 4.0, 500.0, 100.0, 90.0])
    params = ASM2dParams()

    rates = ASM2dKinetics().rates(state, jnp.asarray(298.15), params)

    assert rates.shape == (17,)
    assert jnp.array_equal(rates, reactions_asm2d(state, params))


def test_kinetics_access_matches_the_component_schema() -> None:
    """The binding reads and writes every ASM2d component with its declared basis."""
    assert tuple(requirement.name for requirement in ASM2D_ACCESS.reads) == ASM2D_SCHEMA.names
    assert tuple(requirement.name for requirement in ASM2D_ACCESS.writes) == ASM2D_SCHEMA.names
