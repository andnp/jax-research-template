import jax.numpy as jnp
from process_control.chemistry.demand_model import BREAKPOINT_CL2_TO_NH3_N_MASS_RATIO
from process_control_benchmarks.chlorine.composition import compute_demand


def test_chlorine_demand_uses_breakpoint_mass_ratio() -> None:
    """Match chlorine demand to the ammonia breakpoint ratio and other pool terms."""
    ammonia = jnp.array([0.0, 1.5, 3.0])
    organics = jnp.array([2.0, 1.0, 0.0])
    turbidity = jnp.array([10.0, 5.0, 0.0])

    expected = ammonia * 7.6 + organics * 0.5 + turbidity * 0.02

    assert BREAKPOINT_CL2_TO_NH3_N_MASS_RATIO == 7.6
    assert jnp.allclose(compute_demand(ammonia, organics, turbidity), expected)
