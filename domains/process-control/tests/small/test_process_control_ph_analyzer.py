import jax
import jax.numpy as jnp
import pytest
from process_control.chemistry.aqueous import DEFAULT_REGISTRY
from process_control.chemistry.speciation import (
    evaluate_constants,
    make_speciation_system,
    strong_ion_charge_for_ph,
)
from process_control.sensors.ph_analyzer import CarbonatePHAnalyzer


def test_analyzer_recovers_requested_carbonate_ph_eager_and_under_jit() -> None:
    """Recover carbonate pH from the declared invariant measurement basis.

    Check both eager and compiled use of the reusable analyzer.
    """
    system = make_speciation_system(DEFAULT_REGISTRY, ("carbonate",))
    temperature_k = jnp.float32(298.15)
    constants = evaluate_constants(system, temperature_k)
    analyzer = CarbonatePHAnalyzer(system)
    pH = jnp.array([6.5, 7.0, 8.25], dtype=jnp.float32)
    carbon = jnp.full_like(pH, 3.0)
    charge = strong_ion_charge_for_ph(system, carbon[:, None], constants, pH)
    invariants = jnp.stack((charge, carbon), axis=-1)

    eager = analyzer.analyze(invariants, temperature_k)
    compiled = jax.jit(analyzer.analyze)(invariants, temperature_k)

    assert eager.ph.shape == (3,)
    assert jnp.allclose(eager.ph, pH, atol=2e-3)
    assert jnp.allclose(compiled.ph, eager.ph, atol=1e-5)


def test_analyzer_requires_two_trailing_invariants() -> None:
    """Reject malformed input before interpreting it as [S, Ct].

    The trailing dimension defines the analyzer's invariant contract.
    """
    system = make_speciation_system(DEFAULT_REGISTRY, ("carbonate",))
    analyzer = CarbonatePHAnalyzer(system)

    with pytest.raises(ValueError, match=r"\[S, Ct\]"):
        analyzer.analyze(jnp.zeros((3,)), jnp.float32(298.15))


def test_analyzer_builds_initial_charge_for_requested_ph() -> None:
    """Build a strong-ion charge that balances carbonate at the requested pH.

    This is used to initialize the benchmark's reference operating state.
    """
    system = make_speciation_system(DEFAULT_REGISTRY, ("carbonate",))
    analyzer = CarbonatePHAnalyzer(system)
    temperature_k = jnp.float32(298.15)
    totals = jnp.array([3.0], dtype=jnp.float32)
    target_ph = jnp.float32(7.0)

    strong_charge = analyzer.strong_ion_charge(totals, target_ph, temperature_k)
    result = analyzer.analyze(jnp.stack((strong_charge, totals[0])), temperature_k)

    assert jnp.allclose(result.ph, target_ph, atol=2e-3)
