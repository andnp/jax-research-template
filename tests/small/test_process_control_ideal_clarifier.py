import jax.numpy as jnp
from process_control.fields import LocalField, PrescribedContext, StreamField
from process_control.units.asm2d_kinetics import ASM2D_SCHEMA
from process_control.units.ideal_clarifier import IdealClarifier


def test_ideal_clarifier_splits_soluble_and_particulate_components() -> None:
    """Solubles pass to both outlets while particulate mass is removed from effluent and concentrated in sludge."""
    clarifier = IdealClarifier(ASM2D_SCHEMA, PrescribedContext(pressure_pa=101325.0))
    flow = jnp.asarray(100.0)
    feed = jnp.arange(1.0, 18.0)
    flow_result = clarifier.evaluate_group(
        "flow", None, {LocalField("feed", StreamField.FLOW): flow}, {"q_ras": jnp.asarray(40.0), "q_waste": jnp.asarray(10.0)}, None
    )
    composition_result = clarifier.evaluate_group(
        "composition", None, {LocalField("feed", StreamField.COMPONENTS): feed, LocalField("feed", StreamField.FLOW): flow},
        {"q_ras": jnp.asarray(40.0), "q_waste": jnp.asarray(10.0)}, None,
    )
    effluent, returned, wasted = composition_result.values
    particulate = ASM2D_SCHEMA.particulate_mask

    assert jnp.array_equal(jnp.array(flow_result.values), jnp.array([50.0, 40.0, 10.0]))
    assert jnp.array_equal(effluent, jnp.where(particulate, 0.0, feed))
    assert jnp.array_equal(returned, jnp.where(particulate, feed * 2.0, feed))
    assert jnp.array_equal(wasted, returned)


def test_ideal_clarifier_bounds_concentration_factor_at_low_flow() -> None:
    """The historical denominator floor keeps the particulate concentration factor finite."""
    clarifier = IdealClarifier(ASM2D_SCHEMA, PrescribedContext(pressure_pa=101325.0))
    feed = jnp.ones(17)
    result = clarifier.evaluate_group(
        "composition", None,
        {LocalField("feed", StreamField.COMPONENTS): feed, LocalField("feed", StreamField.FLOW): jnp.asarray(0.25)},
        {"q_ras": jnp.asarray(0.1), "q_waste": jnp.asarray(0.1)}, None,
    )

    assert jnp.all(jnp.isfinite(result.values[1]))
