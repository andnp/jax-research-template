"""Sander et al. (2011), JPL Evaluation No. 17: https://science.jpl.nasa.gov/projects/data-evaluation/."""

from process_control.chemistry.species import HenrySolubility
from process_control.citations import Citation

NO_HENRY = HenrySolubility(
    "NO",
    1.9e-5,
    1600.0,
    278.15,
    308.15,
    (
        Citation(
            authors=("R. Sander",),
            year=2023,
            title="Compilation of Henry’s law constants (version 5.0.0) for water as solvent",
            venue="Atmospheric Chemistry and Physics 23, 10901–12440",
            doi="10.5194/acp-23-10901-2023",
        ),
        Citation(
            authors=("NASA Jet Propulsion Laboratory",),
            year=2011,
            title="Chemical Kinetics and Photochemical Data for Use in Atmospheric Studies",
            venue="JPL Publication 10-6, Evaluation No. 17",
            url="https://science.jpl.nasa.gov/projects/data-evaluation/",
        ),
    ),
)

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Sander',),
        year=2023,
        title='Compilation of Henry’s law constants (version 5.0.0) for water as solvent',
        venue='Atmospheric Chemistry and Physics 23, 10901–12440',
        doi='10.5194/acp-23-10901-2023',
    ),
)
