"""PHREEQC/WATEQ bisulfate association expression documented in USGS PP1728, Table 1-1."""

from process_control.chemistry.thermo import AnalyticLogK, EquilibriumConstant

BISULFATE_KA = EquilibriumConstant(
    AnalyticLogK(56.889, -0.006473, -2307.9, -19.8858),
    "log10 Ka, HSO4- <-> SO4-- + H+ (provisional range)",
    (
        "USGS PP1728 Table 1-1, https://pubs.usgs.gov/pp/1728/pdf/p1728_508.pdf",
        "phreeqc.dat, https://github.com/usgs-coupled/phreeqc3/blob/master/database/phreeqc.dat",
    ),
    273.15,
    323.15,
)
