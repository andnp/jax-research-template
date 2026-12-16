"""Zacharia & Deen (2005), Ann. Biomed. Eng. 33:214, measured at 25 °C in pure water."""

from process_control.citations import Citation

NO_DIFFUSIVITY_M2_PER_S_AT_25_C = 2.21e-9
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Zacharia', 'Deen'),
        year=2005,
        title='Diffusivity and solubility of nitric oxide in water and saline',
        venue='Annals of Biomedical Engineering',
        doi='10.1007/s10439-005-8980-9',
        note='Measured nitric oxide diffusivity at 25 °C in pure water.',
    ),
)
