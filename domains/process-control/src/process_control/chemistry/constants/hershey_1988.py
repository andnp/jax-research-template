"""Hershey, Plese & Millero (1988), with Millero et al. (1988) Eq. 4 for H2S Ka1."""

import math

from process_control.chemistry.thermo import AnalyticLogK, EquilibriumConstant
from process_control.citations import Citation

SULFIDE_KA1 = EquilibriumConstant(
    AnalyticLogK(98.080, 0.0, -5765.4, -15.0455 * math.log(10.0)),
    "log10 Ka1, H2S <-> HS- + H+",
    (
        Citation(
            authors=("J. P. Hershey", "T. Plese", "F. J. Millero"),
            year=1988,
            title="The pK1* for the dissociation of H2S in various ionic media",
            venue="Geochimica et Cosmochimica Acta 52, 2047–2051",
            doi="10.1016/0016-7037(88)90183-4",
        ),
        Citation(
            authors=("F. J. Millero", "T. Plese", "M. Fernandez"),
            year=1988,
            title="The dissociation of hydrogen sulfide in seawater",
            venue="Limnology and Oceanography 33(2), 269–274",
            doi="10.4319/lo.1988.33.2.0269",
            note="Eq. 4",
        ),
    ),
    273.15,
    318.15,
)

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=("J. P. Hershey", "T. Plese", "F. J. Millero"),
        year=1988,
        title="The pK1* for the dissociation of H2S in various ionic media",
        venue="Geochimica et Cosmochimica Acta 52, 2047–2051",
        doi="10.1016/0016-7037(88)90183-4",
    ),
    Citation(
        authors=("F. J. Millero", "T. Plese", "M. Fernandez"),
        year=1988,
        title="The dissociation of hydrogen sulfide in seawater",
        venue="Limnology and Oceanography 33(2), 269–274",
        doi="10.4319/lo.1988.33.2.0269",
        note="Eq. 4",
    ),
)
