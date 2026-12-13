import jax
import jax.numpy as jnp
import pytest

from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.units.chlorine_dose import ChlorineDoseSource


def _schema(chlorine_basis: ComponentBasis | None = None) -> ComponentSchema:
    return ComponentSchema(
        names=("free_chlorine",),
        particulate=(False,),
        tss_factor=(0.0,),
        bases=(chlorine_basis or ComponentBasis("mg/L as Cl2", Quantity.PROXY, "Cl2"),),
    )


def test_dose_source_scales_concentration_by_inlet_flow_and_volume() -> None:
    """
    Convert an mg/L-as-Cl2 pump command into the segment's concentration rate.
    The flow and volume factors preserve the commanded inlet concentration.
    """
    schema = _schema()
    source = ChlorineDoseSource.bind(schema, "free_chlorine", "dose")
    total = jnp.zeros((1,), dtype=jnp.float32)
    state = jnp.zeros((1,), dtype=jnp.float32)
    signals = {"dose": jnp.asarray(2.0, dtype=jnp.float32)}

    rates = jax.jit(source.add_to)(
        total,
        state,
        signals,
        jnp.asarray(293.15),
        jnp.asarray(3.0),
        jnp.asarray(6.0),
    )

    assert jnp.allclose(rates, jnp.asarray((1.0,), dtype=jnp.float32))


def test_dose_source_rejects_a_different_chlorine_basis() -> None:
    """
    Prevent a chlorine dose from being interpreted on an unrelated component basis.
    The conversion is valid only for residuals reported as Cl2 mass.
    """
    schema = _schema(ComponentBasis("mol/m3", Quantity.SPECIES, "Cl2"))

    with pytest.raises(ValueError, match="mg/L as Cl2"):
        ChlorineDoseSource.bind(schema, "free_chlorine", "dose")
