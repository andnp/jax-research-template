"""Hershey, Plese & Millero (1988), with Millero et al. (1988) Eq. 4 for H2S Ka1."""

import math

from process_control.chemistry.thermo import AnalyticLogK, EquilibriumConstant

SULFIDE_KA1 = EquilibriumConstant(
    AnalyticLogK(98.080, 0.0, -5765.4, -15.0455 * math.log(10.0)),
    "log10 Ka1, H2S <-> HS- + H+",
    (
        "Hershey, Plese & Millero 1988, https://doi.org/10.1016/0016-7037(88)90183-4",
        "Millero, Plese & Fernandez 1988 eq. 4, https://doi.org/10.4319/lo.1988.33.2.0269",
    ),
    273.15,
    318.15,
)
