"""Source-value checks for Ferrell and Himmelblau liquid diffusivities."""

from process_control.gas_transfer.diffusivity_ferrell_himmelblau_1967 import (
    N2_DIFFUSIVITY_M2_PER_S_AT_25_C,
    O2_DIFFUSIVITY_M2_PER_S_AT_25_C,
)


def test_ferrell_himmelblau_table_ii_values():
    """
    Ferrell & Himmelblau (1967), Table II, p. 112, reports values at 25 °C.
    """
    assert N2_DIFFUSIVITY_M2_PER_S_AT_25_C == 2.01e-9
    assert O2_DIFFUSIVITY_M2_PER_S_AT_25_C == 2.20e-9
