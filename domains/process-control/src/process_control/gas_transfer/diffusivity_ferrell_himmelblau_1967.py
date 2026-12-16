"""Ferrell & Himmelblau (1967), J. Chem. Eng. Data 12(1):111, Table II, p. 112."""
from process_control.citations import Citation

N2_DIFFUSIVITY_M2_PER_S_AT_25_C = 2.01e-9
O2_DIFFUSIVITY_M2_PER_S_AT_25_C = 2.20e-9

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Ferrell', 'Himmelblau'),
        year=1967,
        title='Diffusion coefficients of nitrogen and oxygen in water',
        venue='Journal of Chemical and Engineering Data 12(1), 111–115',
        note='Table II, p. 112',
    ),
)
