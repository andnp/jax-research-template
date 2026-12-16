"""Plummer & Busenberg (1982), Geochim. Cosmochim. Acta 46:1011, DOI 10.1016/0016-7037(82)90056-4."""

from process_control.chemistry.species import AnalyticalPool
from process_control.chemistry.thermo import AnalyticLogK, EquilibriumConstant
from process_control.citations import Citation

_SOURCE = Citation(
    authors=("L. N. Plummer", "E. Busenberg"),
    year=1982,
    title="The solubilities of calcite, aragonite and vaterite in CO2-H2O solutions between 0 and 90°C",
    venue="Geochimica et Cosmochimica Acta 46, 1011–1040",
    doi="10.1016/0016-7037(82)90056-4",
)

CARBONATE_KA1 = EquilibriumConstant(
    AnalyticLogK(-356.3094, -0.06091964, 21834.37, 126.8339, -1684915.0),
    "log10 Ka1, CO2* <-> HCO3- + H+",
    (_SOURCE,),
    273.15,
    363.15,
)
CARBONATE_KA2 = EquilibriumConstant(
    AnalyticLogK(-107.8871, -0.03252849, 5151.79, 38.92561, -563713.9),
    "log10 Ka2, HCO3- <-> CO3-- + H+",
    (_SOURCE,),
    273.15,
    363.15,
)
CARBON_DIOXIDE_STAR = AnalyticalPool(
    "CO2_star",
    0,
    "C",
    sources=(_SOURCE,),
)

CITATIONS: tuple[Citation, ...] = (
    _SOURCE,
)
