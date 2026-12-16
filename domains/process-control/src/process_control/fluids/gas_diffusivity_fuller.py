"""Binary gas diffusivity, Fuller, Schettler & Giddings (1966), Ind. Eng. Chem. 58(5):18.

The correlation (constant 1.00e-3, P in atm, D in cm²/s) as reproduced in Fogler, Elements of Chemical Reaction
Engineering, ch. 14 example, https://websites.umich.edu/~elements/7e/14chap/summary-example1.html; diffusion volumes
from Table 7.2-1, https://engineering.case.edu/sites/default/files/table_transport_and_reaction_properties.pdf.
"""

import jax
from process_control.citations import Citation

_Scalar = jax.Array | float

# Table 7.2-1 (the source cited above): atomic increments S 17.0 and H 1.98, so H2S = 17.0 + 2 × 1.98; CO2 26.9; air 20.1.
H2S_DIFFUSION_VOLUME = 17.0 + 2 * 1.98
CO2_DIFFUSION_VOLUME = 26.9
AIR_DIFFUSION_VOLUME = 20.1


def fuller_diffusivity_m2_per_s(
    temp_k: _Scalar,
    pressure_atm: _Scalar,
    molar_mass_a_g_per_mol: _Scalar,
    molar_mass_b_g_per_mol: _Scalar,
    diffusion_volume_a: _Scalar,
    diffusion_volume_b: _Scalar,
):
    """Binary gas diffusivity (m²/s) from temperature (K), pressure (atm), molar masses (g/mol) and diffusion volumes (10⁻³ m³/kmol)."""
    d_cm2_per_s = (
        1.00e-3
        * temp_k**1.75
        * (1.0 / molar_mass_a_g_per_mol + 1.0 / molar_mass_b_g_per_mol) ** 0.5
        / (pressure_atm * (diffusion_volume_a ** (1.0 / 3.0) + diffusion_volume_b ** (1.0 / 3.0)) ** 2)
    )
    return d_cm2_per_s * 1.0e-4
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('E. N. Fuller', 'P. D. Schettler', 'J. C. Giddings'),
        year=1966,
        title='A new method for prediction of binary gas-phase diffusion coefficients',
        venue='Industrial & Engineering Chemistry',
        doi='10.1021/ie50677a007',
        note='Correlation form. The module docstring identifies Fogler for reproduced equation and Case Western Table 7.2-1 for diffusion-volume increments.',
    ),
)
