import numpy as np
from process_control.feeds.bsm1_influent import BSM1_INFLUENT


def test_bsm1_stabilization_influent_has_asm1_component_order() -> None:
    """The cited stabilization vector retains all 13 ASM1 component values and their order."""
    expected = np.array([30.0, 69.5, 51.2, 202.32, 28.17, 0.0, 0.0, 0.0, 0.0, 31.56, 6.95, 10.59, 7.0])

    assert BSM1_INFLUENT.shape == (13,)
    assert np.array_equal(BSM1_INFLUENT, expected)
