import jax.numpy as jnp
from process_control.chemistry.coagulation import CoagulationParams, coagulate
from process_control.chemistry.drinking_water_quality import chlorine_demand, coagulated_tss, permeate_doc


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


def test_coagulation_removal_peaks_at_optimal_dose() -> None:
    """The shared dose response removes less TSS below and above its optimum."""
    params = CoagulationParams()
    feed_tss = jnp.asarray(100.0)
    turbidity = jnp.asarray(10.0)
    _, at_optimum = coagulate(feed_tss, turbidity, jnp.asarray(params.dose_opt_base), params)
    _, underdosed = coagulate(feed_tss, turbidity, jnp.asarray(params.dose_opt_base * 0.3), params)
    _, overdosed = coagulate(feed_tss, turbidity, jnp.asarray(params.dose_opt_base * 3.0), params)

    assert at_optimum > underdosed
    assert at_optimum > overdosed


def test_high_turbidity_shifts_optimal_coagulant_dose() -> None:
    """At fixed dose, higher turbidity shifts the optimum upward and lowers removal."""
    params = CoagulationParams()
    feed_tss = jnp.asarray(200.0)
    _, low_turbidity_removal = coagulate(feed_tss, jnp.asarray(5.0), jnp.asarray(30.0), params)
    _, high_turbidity_removal = coagulate(feed_tss, jnp.asarray(30.0), jnp.asarray(30.0), params)

    assert high_turbidity_removal < low_turbidity_removal


def test_chlorine_demand_uses_permeate_tss_and_dissolved_doc() -> None:
    """Chlorine demand includes membrane-passing TSS and all dissolved DOC."""
    demand = chlorine_demand(jnp.asarray(0.1), jnp.asarray(3.0), 0.02, 0.4)

    assert jnp.allclose(demand, 1.202)
