from process_control.citations import Citation

BREAKPOINT_CL2_TO_NH3_N_MASS_RATIO = 7.6

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('White',),
        year=2010,
        title='White’s Handbook of Chlorination and Alternative Disinfectants',
        venue='John Wiley & Sons',
        note='Breakpoint chlorine-to-ammonia nitrogen mass ratio. Organics and turbidity coefficients are explicitly local placeholders.',
    ),
)
