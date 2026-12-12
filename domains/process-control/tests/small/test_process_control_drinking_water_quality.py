import jax.numpy as jnp
from process_control.chemistry.coagulation import CoagulationParams, coagulate
from process_control.chemistry.drinking_water_quality import coagulated_tss, permeate_doc


def test_coagulated_tss_matches_the_benchmark_conversion() -> None:
    """Turbidity-to-TSS scaling is applied before the existing coagulation law."""
    turbidity = jnp.array(18.0)
    dose = jnp.array(24.0)
    params = CoagulationParams()

    result, efficiency = coagulated_tss(turbidity, dose, jnp.array(2.5), params)
    expected = coagulate(turbidity * 2.5, turbidity, dose, params)

    assert jnp.allclose(result, expected[0])
    assert jnp.allclose(efficiency, expected[1])


def test_permeate_doc_falls_with_coagulant_dose() -> None:
    """Higher dose removes a larger saturating fraction of dissolved organics."""
    low = permeate_doc(jnp.array(10.0), 10.0, jnp.array(4.0), 0.25, jnp.array(5.0), 0.4, 15.0)
    high = permeate_doc(jnp.array(10.0), 10.0, jnp.array(4.0), 0.25, jnp.array(30.0), 0.4, 15.0)

    assert float(high) < float(low)


def test_permeate_doc_tracks_turbidity_with_source_water_bounds() -> None:
    """The benchmark DOC estimate rises with turbidity and clips to its assumed range."""
    low = permeate_doc(jnp.array(0.0), 10.0, jnp.array(4.0), 0.25, jnp.array(0.0), 0.4, 15.0)
    high = permeate_doc(jnp.array(100.0), 10.0, jnp.array(4.0), 0.25, jnp.array(0.0), 0.4, 15.0)

    assert float(low) == 2.0
    assert float(high) == 10.0
