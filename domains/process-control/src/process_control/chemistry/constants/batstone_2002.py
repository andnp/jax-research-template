"""Batstone et al. (2002) ADM1 constants, cross-checked with Rosen & Jeppsson (2006) and jADM1."""

import math

from process_control.chemistry.thermo import van_t_hoff
from process_control.citations import Citation

REFERENCE_TEMPERATURE_K = 298.15
CARBONATE_KA1_LOG10 = van_t_hoff(-6.35, 7646.0, REFERENCE_TEMPERATURE_K)
METHANE_HENRY_LOG10_MOL_L_ATM = van_t_hoff(
    math.log10(0.0014), -14240.0, REFERENCE_TEMPERATURE_K
)
CARBON_DIOXIDE_HENRY_LOG10_MOL_L_ATM = van_t_hoff(
    math.log10(0.035), -19410.0, REFERENCE_TEMPERATURE_K
)
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Batstone et al.',),
        year=2002,
        title='The IWA Anaerobic Digestion Model No 1 (ADM1)',
        venue='Water Science and Technology',
        doi='10.2166/wst.2002.0292',
        note='ADM1 equilibrium constants and temperature dependencies.',
    ),
    Citation(
        authors=('Rosen', 'Jeppsson'),
        year=2006,
        title='Aspects on ADM1 implementation within the BSM2 framework',
        venue='Technical report',
        note='Cross-check of ADM1 implementation constants.',
    ),
)
