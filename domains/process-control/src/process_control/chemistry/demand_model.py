import jax

from process_control.citations import Citation

BREAKPOINT_CL2_TO_NH3_N_MASS_RATIO = 7.6


def compute_demand(ammonia: jax.Array, organics: jax.Array, turbidity: jax.Array) -> jax.Array:
    """Chlorine (mg Cl2/L) demand pool from influent constituents (mg/L, mg/L, NTU).

    ammonia coefficient is the breakpoint stoichiometric Cl2:NH3-N mass
    ratio (White's Handbook of Chlorination & Alternative Disinfectants, ch.
    4; EPA/WHO breakpoint guidance). organics (0.5) and turbidity (0.02)
    coefficients are reduced-order placeholders, not calibrated to a
    specific source water or literature value.
    """
    return ammonia * BREAKPOINT_CL2_TO_NH3_N_MASS_RATIO + organics * 0.5 + turbidity * 0.02
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('White',),
        year=2010,
        title='White’s Handbook of Chlorination and Alternative Disinfectants',
        venue='John Wiley & Sons',
        note='Breakpoint chlorine-to-ammonia nitrogen mass ratio. Organics and turbidity coefficients are explicitly local placeholders.',
    ),
)
