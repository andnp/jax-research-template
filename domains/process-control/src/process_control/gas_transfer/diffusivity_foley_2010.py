"""Values from Foley et al. (2010) Eq. 10, citing Tamimi, Rinker & Sandall (1994), J. Chem. Eng. Data 39(2):330 for N2O and Ferrell & Himmelblau (1967) for O2."""

from process_control.citations import Citation

N2O_DIFFUSIVITY_M2_PER_S_AT_20_C = 1.84e-9
O2_DIFFUSIVITY_M2_PER_S_AT_20_C = 1.98e-9
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('J. Foley', 'A. de Haas', 'R. Yuan', 'P. Lant'),
        year=2010,
        title='Nitrous oxide generation in full-scale biological nutrient removal wastewater treatment plants',
        venue='Water Research',
        doi='10.1016/j.watres.2009.10.033',
        note='Eq. 10 and the gas-transfer values as used by this module.',
    ),
    Citation(
        authors=('M. Tamimi', 'E. B. Rinker', 'O. C. Sandall'),
        year=1994,
        title='Diffusion coefficients for hydrogen sulfide, carbon dioxide, and nitrous oxide in water over the temperature range 293–368 K',
        venue='Journal of Chemical & Engineering Data',
        doi='10.1021/je00014a031',
        note='Measured N2O diffusivity source cited by Foley.',
    ),
    Citation(
        authors=('Ferrell', 'Himmelblau'),
        year=1967,
        title='Diffusion coefficients of nitrogen and oxygen in water',
        venue='Journal of Chemical & Engineering Data',
        doi='10.1021/je60032a036',
        note='Measured oxygen diffusivity source cited by Foley.',
    ),
)
