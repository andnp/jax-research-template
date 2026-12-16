import dataclasses
from dataclasses import dataclass

import jax

from process_control._jax_dataclass import jax_dataclass
from process_control.citations import Citation
from process_control.temperature.theta_correction import theta_correction


@jax_dataclass
class ASM1Params:
    """Kinetic and stoichiometric parameters for the full ASM1 model.

    Default values follow BSM1 benchmark specification (Copp et al., 2002) at 15°C,
    converted from 1/day to 1/hour. References:
      Henze, M. et al. (1987). Activated Sludge Model No. 1. IAWPRC.
      Copp, J.B. (2002). The COST Simulation Benchmark. Office for Official
        Publications of the European Communities, Luxembourg.
    """

    # --- Heterotrophic kinetics ---
    mu_h: float | jax.Array = 0.16667  # max growth rate (h⁻¹; BSM1 at 15°C: 4.0 /day)
    k_s: float = 10.0  # half-saturation, biodegradable substrate (g COD/m³)
    k_o_h: float = 0.2  # half-saturation, O₂ for aerobic growth (g O₂/m³)
    k_no: float = 0.5  # half-saturation, NO₃ for anoxic growth (g N/m³)
    eta_g: float = 0.8  # anoxic growth correction factor
    b_h: float | jax.Array = 0.01250  # decay rate (h⁻¹; 0.3 /day)
    y_h: float = 0.67  # yield (g COD biomass / g COD substrate)
    f_p: float = 0.08  # fraction of decay producing inert particulate X_P

    # --- Autotrophic kinetics (nitrification) ---
    mu_a: float | jax.Array = 0.02083  # max nitrifier growth rate (h⁻¹; 0.5 /day)
    k_nh: float = 1.0  # half-saturation, NH₄ (g N/m³)
    k_o_a: float = 0.4  # half-saturation, O₂ for nitrification (g O₂/m³)
    b_a: float | jax.Array = 0.002083  # nitrifier decay rate (h⁻¹; 0.05 /day)
    y_a: float = 0.24  # yield (g COD / g N oxidised)

    # --- Hydrolysis ---
    k_h: float | jax.Array = 0.12500  # max hydrolysis rate (h⁻¹; 3.0 /day)
    k_x: float = 0.1  # half-saturation, X_S/X_BH ratio
    eta_h: float = 0.8  # anoxic correction factor for hydrolysis

    # --- Ammonification ---
    k_a: float | jax.Array = 0.002083  # rate constant (m³ gCOD⁻¹ h⁻¹; 0.05 /day)

    # --- Stoichiometric constants ---
    i_xb: float = 0.08  # N content of biomass (g N / g COD)
    i_xp: float = 0.06  # N content of X_P (g N / g COD)

    # --- Reference temperature for θ correction ---
    t_ref: float = 15.0  # °C (BSM1 default calibration temperature)


@dataclass(frozen=True)
class ThetaCoeffs:
    """Temperature coefficients for ASM1 rate constants.

    Each coefficient θ adjusts a rate via: rate(T) = rate(T_ref) × θ^(T − T_ref).
    θ = (rate_15°C / rate_10°C)^(1/5), from Henze et al. (1987) 10/20°C values as
    fit by Vanrolleghem, Batstone & Pons (2009), "Temperature effects in BSM1_LT
    and BSM2" (eqs. 1-6): https://wwtmodels.pubpub.org/pub/01quq2jb
    """

    theta_mu_h: float = (4.0 / 3.0) ** (1 / 5)  # Heterotrophic growth
    theta_mu_a: float = (0.5 / 0.3) ** (1 / 5)  # Autotrophic growth
    theta_b_h: float = (0.3 / 0.2) ** (1 / 5)  # Heterotrophic decay
    theta_b_a: float = (0.05 / 0.03) ** (1 / 5)  # Autotrophic decay
    theta_k_h: float = (3.0 / 2.5) ** (1 / 5)  # Hydrolysis
    theta_k_a: float = (0.05 / 0.04) ** (1 / 5)  # Ammonification


def apply_theta_correction(
    params: ASM1Params,
    temperature: jax.Array,
    coeffs: ThetaCoeffs | None = None,
):
    """Return ASM1Params with rate constants corrected to the given temperature."""
    if coeffs is None:
        coeffs = ThetaCoeffs()
    return dataclasses.replace(
        params,
        mu_h=theta_correction(params.mu_h, coeffs.theta_mu_h, temperature, params.t_ref),
        b_h=theta_correction(params.b_h, coeffs.theta_b_h, temperature, params.t_ref),
        mu_a=theta_correction(params.mu_a, coeffs.theta_mu_a, temperature, params.t_ref),
        b_a=theta_correction(params.b_a, coeffs.theta_b_a, temperature, params.t_ref),
        k_h=theta_correction(params.k_h, coeffs.theta_k_h, temperature, params.t_ref),
        k_a=theta_correction(params.k_a, coeffs.theta_k_a, temperature, params.t_ref),
    )

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('M. Henze', 'C. P. L. Grady Jr.', 'W. Gujer', 'G. V. R. Marais', 'T. Matsuo'),
        year=1987,
        title='A general model for single-sludge wastewater treatment systems',
        venue='Water Research 21(5), 505–515',
        doi='10.1016/0043-1354(87)90058-3',
    ),
)
