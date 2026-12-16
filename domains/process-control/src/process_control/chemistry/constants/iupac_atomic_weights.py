"""Rounded aqueous molar masses derived from IUPAC standard atomic weights: https://iupac.qmul.ac.uk/AtWt/."""

from types import MappingProxyType

from process_control.citations import Citation

MOLAR_MASSES_G_PER_MOL = MappingProxyType(
    {
        "H+": 1.008,
        "OH-": 17.007,
        "Na+": 22.990,
        "Cl-": 35.45,
        "HCO3-": 61.017,
        "CO3--": 60.009,
        "H2S": 34.08,
        "HS-": 33.07,
        "HOCl": 52.46,
        "OCl-": 51.45,
        "NH4+": 18.039,
        "NH3": 17.031,
        "HSO4-": 97.07,
        "SO4--": 96.06,
        "CO2": 44.009,
        "O2": 31.998,
        "N2O": 44.013,
        "N2": 28.014,
        "NO": 30.006,
        "CH4": 16.043,
        "H2O": 18.015,
        "ClO3-": 83.45,
        "S2O3--": 112.13,
        "S8(s)": 256.48,
    }
)

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=("T. Prohaska", "J. Irrgeher", "J. Benefield", "et al."),
        year=2022,
        title="Standard atomic weights of the elements 2021 (IUPAC Technical Report)",
        venue="Pure and Applied Chemistry 94(5), 573–600",
        doi="10.1515/pac-2019-0603",
    ),
)
