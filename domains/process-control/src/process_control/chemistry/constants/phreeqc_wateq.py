"""PHREEQC/WATEQ bisulfate association expression documented in USGS PP1728, Table 1-1."""

from process_control.chemistry.thermo import AnalyticLogK, EquilibriumConstant
from process_control.citations import Citation

BISULFATE_KA = EquilibriumConstant(
    AnalyticLogK(56.889, -0.006473, -2307.9, -19.8858),
    "log10 Ka, HSO4- <-> SO4-- + H+ (provisional range)",
    (
        Citation(
            authors=("D. L. Parkhurst", "C. A. J. Appelo"),
            year=2013,
            title="Description of input and examples for PHREEQC version 3",
            venue="U.S. Geological Survey Techniques and Methods 6-A43",
            url="https://pubs.usgs.gov/tm/06/a43/",
        ),
        Citation(
            authors=("U.S. Geological Survey",),
            year=2013,
            title="PHREEQC version 3 phreeqc.dat database",
            venue="PHREEQC source distribution",
            url="https://github.com/usgs-coupled/phreeqc3/blob/master/database/phreeqc.dat",
        ),
    ),
    273.15,
    323.15,
)

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Parkhurst', 'Appelo'),
        year=2013,
        title='Description of input and examples for PHREEQC version 3',
        venue='U.S. Geological Survey Techniques and Methods 6-A43',
        url='https://pubs.usgs.gov/tm/06/a43/',
    ),
)
