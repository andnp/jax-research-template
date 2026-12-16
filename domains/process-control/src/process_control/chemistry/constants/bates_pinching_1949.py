"""Bates & Pinching (1949), NBS RP1982, Eqs. 20–21: https://nvlpubs.nist.gov/nistpubs/jres/42/jresv42n5p419_A1b.pdf."""

from process_control.chemistry.thermo import AnalyticLogK, EquilibriumConstant
from process_control.citations import Citation

_SOURCE = Citation(
    authors=("R. G. Bates", "G. D. Pinching"),
    year=1949,
    title="Acidic dissociation constant of ammonium ion at 0° to 50° C, and the base strength of ammonia",
    venue="Journal of Research of the National Bureau of Standards 42(5), 419–430",
    doi="10.6028/jres.042.037",
    note="Eqs. 20–21",
)

WATER_AUTOIONIZATION = EquilibriumConstant(
    AnalyticLogK(6.0875, -0.017060, -4470.99),
    "log10 Kw, H2O <-> H+ + OH-",
    (_SOURCE,),
    273.15,
    323.15,
)

AMMONIUM_KA = EquilibriumConstant(
    AnalyticLogK(0.6322, -0.001225, -2835.76),
    "log10 Ka, NH4+ <-> NH3 + H+",
    (_SOURCE,),
    273.15,
    323.15,
)

CITATIONS: tuple[Citation, ...] = (
    _SOURCE,
)
