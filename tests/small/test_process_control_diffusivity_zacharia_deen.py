"""Source-value check for measured aqueous nitric oxide diffusivity."""

from process_control.gas_transfer.diffusivity_zacharia_deen_2005 import NO_DIFFUSIVITY_M2_PER_S_AT_25_C


def test_zacharia_deen_measured_no_diffusivity():
    """
    Zacharia & Deen (2005), p. 214, reports (2.21 ± 0.02)e-9 m²/s at 25 °C.
    """
    assert NO_DIFFUSIVITY_M2_PER_S_AT_25_C == 2.21e-9
