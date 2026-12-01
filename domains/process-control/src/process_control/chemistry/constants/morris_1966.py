"""Morris (1966), Eq. 13, J. Phys. Chem. 70, 3798, DOI 10.1021/j100884a007."""

from process_control.chemistry.thermo import AnalyticLogK, EquilibriumConstant

HYPOCHLOROUS_KA = EquilibriumConstant(
    AnalyticLogK(10.0686, -0.0253, -3000.0),
    "log10 Ka, HOCl <-> OCl- + H+",
    ("Morris 1966 eq. 13, https://doi.org/10.1021/j100884a007",),
    273.15,
    308.15,
)
