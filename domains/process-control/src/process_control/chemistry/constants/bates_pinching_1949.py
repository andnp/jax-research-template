"""Bates & Pinching (1949), NBS RP1982, Eqs. 20–21: https://nvlpubs.nist.gov/nistpubs/jres/42/jresv42n5p419_A1b.pdf."""

from process_control.chemistry.thermo import AnalyticLogK, EquilibriumConstant

_SOURCE = "Bates & Pinching 1949, NBS RP1982, https://nvlpubs.nist.gov/nistpubs/jres/42/jresv42n5p419_A1b.pdf"

WATER_AUTOIONIZATION = EquilibriumConstant(
    AnalyticLogK(6.0875, -0.017060, -4470.99),
    "log10 Kw, H2O <-> H+ + OH-",
    (f"{_SOURCE} eq. 21",),
    273.15,
    323.15,
)

AMMONIUM_KA = EquilibriumConstant(
    AnalyticLogK(0.6322, -0.001225, -2835.76),
    "log10 Ka, NH4+ <-> NH3 + H+",
    (f"{_SOURCE} eq. 20",),
    273.15,
    323.15,
)
