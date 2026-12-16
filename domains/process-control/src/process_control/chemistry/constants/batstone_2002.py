"""Batstone et al. (2002) ADM1 constants, cross-checked with Rosen & Jeppsson (2006) and jADM1."""

import math

from process_control.chemistry.thermo import van_t_hoff

REFERENCE_TEMPERATURE_K = 298.15
CARBONATE_KA1_LOG10 = van_t_hoff(-6.35, 7646.0, REFERENCE_TEMPERATURE_K)
METHANE_HENRY_LOG10_MOL_L_ATM = van_t_hoff(
    math.log10(0.0014), -14240.0, REFERENCE_TEMPERATURE_K
)
CARBON_DIOXIDE_HENRY_LOG10_MOL_L_ATM = van_t_hoff(
    math.log10(0.035), -19410.0, REFERENCE_TEMPERATURE_K
)

CITATION_EXCEPTION: str = "No verified published source covers every equation and parameter in this module."
