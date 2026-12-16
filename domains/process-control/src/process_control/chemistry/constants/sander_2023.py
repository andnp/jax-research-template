"""Sander (2023), Henry's Law Constants v5.0.0, DOI 10.5194/acp-23-10901-2023."""

from process_control.chemistry.species import HenrySolubility
from process_control.citations import Citation

_SANDER = Citation(
    authors=("R. Sander",),
    year=2023,
    title="Compilation of Henry’s law constants (version 5.0.0) for water as solvent",
    venue="Atmospheric Chemistry and Physics 23, 10901–12440",
    doi="10.5194/acp-23-10901-2023",
)
_GUARD_K = (278.15, 308.15)


def _record(species: str, hcp_ref: float, b_kelvin: float, casrn: str):
    return HenrySolubility(
        species,
        hcp_ref,
        b_kelvin,
        *_GUARD_K,
        (_SANDER, Citation(
            authors=("R. Sander",),
            year=2023,
            title="Henry’s law constants database entry",
            venue="Henry’s Law Constants database",
            url=f"https://www.henrys-law.org/henry/casrn/{casrn}",
        )),
    )


HENRY_RECORDS = (
    _record("H2S", 1.0e-3, 2100.0, "7783-06-4"),
    _record("CO2", 3.4e-4, 2300.0, "124-38-9"),
    _record("O2", 1.3e-5, 1500.0, "7782-44-7"),
    _record("N2O", 2.4e-4, 2600.0, "10024-97-2"),
    _record("N2", 6.4e-6, 1300.0, "7727-37-9"),
    _record("NH3", 5.9e-1, 4200.0, "7664-41-7"),
    _record("CH4", 1.4e-5, 1600.0, "74-82-8"),
)

CITATIONS: tuple[Citation, ...] = (
    _SANDER,
)
