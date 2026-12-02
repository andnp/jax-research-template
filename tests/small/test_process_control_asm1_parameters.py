import jax.numpy as jnp
from process_control.units.asm1_parameters import ASM1Params, ThetaCoeffs, apply_theta_correction


def test_asm1_parameter_defaults_match_the_bsm1_calibration() -> None:
    """The parameter module keeps the calibrated BSM1 rates and stoichiometry."""
    params = ASM1Params()

    assert params.mu_h == 0.16667
    assert params.mu_a == 0.02083
    assert params.k_h == 0.125
    assert params.i_xb == 0.08
    assert params.i_xp == 0.06
    assert params.t_ref == 15.0


def test_theta_correction_uses_the_declared_temperature_coefficients() -> None:
    """A 10 C increase scales rates by the same coefficients used by ASM1 kinetics."""
    params = ASM1Params()
    coeffs = ThetaCoeffs()

    corrected = apply_theta_correction(params, jnp.array(25.0), coeffs)

    assert jnp.allclose(corrected.mu_h, params.mu_h * coeffs.theta_mu_h**10)
    assert jnp.allclose(corrected.mu_a, params.mu_a * coeffs.theta_mu_a**10)
    assert corrected.k_s == params.k_s
