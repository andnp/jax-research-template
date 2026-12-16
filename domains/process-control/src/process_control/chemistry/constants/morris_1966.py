"""Morris (1966), Eq. 13, J. Phys. Chem. 70, 3798, DOI 10.1021/j100884a007."""

from process_control.chemistry.thermo import AnalyticLogK, EquilibriumConstant
from process_control.citations import Citation

HYPOCHLOROUS_KA = EquilibriumConstant(
    AnalyticLogK(10.0686, -0.0253, -3000.0),
    "log10 Ka, HOCl <-> OCl- + H+",
    (
        Citation(
            authors=("J. Carrell Morris",),
            year=1966,
            title="The Acid Ionization Constant of HOCl from 5 to 35°",
            venue="The Journal of Physical Chemistry 70(12), 3798–3805",
            doi="10.1021/j100884a007",
            note="Eq. 13",
        ),
    ),
    273.15,
    308.15,
)

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=("J. Carrell Morris",),
        year=1966,
        title="The Acid Ionization Constant of HOCl from 5 to 35°",
        venue="The Journal of Physical Chemistry 70(12), 3798–3805",
        doi="10.1021/j100884a007",
        note="Eq. 13",
    ),
)
