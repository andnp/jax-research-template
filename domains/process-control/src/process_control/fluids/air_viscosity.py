"""Air dynamic viscosity from Sutherland's law with mu_ref = 1.716e-5 Pa·s at 273.15 K and S = 110.4 K.

Reference value per COMSOL CFD manual Table 5-2 (1.716e-5 Pa·s at 273 K, S = 111 K), https://doc.comsol.com/6.4/doc/com.comsol.help.cfd/cfd_ug_fluidflow_high_mach.08.46.html.
S = 110.4 K is 198.72 °R, per NASA Glenn, https://www.grc.nasa.gov/www/k-12/airplane/viscosity.html.
"""

import jax
from process_control.citations import Citation


def air_viscosity(temp_k: jax.Array | float):
    """Air dynamic viscosity (Pa·s) from temperature (K)."""
    return 1.716e-5 * (temp_k / 273.15) ** 1.5 * (273.15 + 110.4) / (temp_k + 110.4)
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('COMSOL',),
        year=2024,
        title='Sutherland’s Law',
        venue='COMSOL Documentation',
        url='https://doc.comsol.com/6.4/doc/com.comsol.help.cfd/cfd_ug_fluidflow_high_mach.08.46.html',
        note='Section “Sutherland’s Law,” Table 5-2: reference viscosity and Sutherland constant near 273 K.',
    ),
    Citation(
        authors=('NASA Glenn Research Center',),
        year=None,
        title='Viscosity',
        venue='NASA Glenn Research Center',
        url='https://www.grc.nasa.gov/www/k-12/airplane/viscosity.html',
        note='Sutherland formula and constant; the module converts the cited S value to 198.72 °R.',
    ),
)
