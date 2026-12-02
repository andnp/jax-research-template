from process_control.chemistry.buswell_stoichiometry import (
    CARBON_DIOXIDE_MOL_PER_MOL,
    CO2_CH4_MOLAR_RATIO,
    METHANE_MOL_PER_MOL,
    NITROGEN_RELEASE_MG_PER_MG_COD,
    THEORETICAL_OXYGEN_DEMAND_G_PER_MOL,
)


def test_sludge_composite_yields_match_the_buswell_element_balance() -> None:
    """The C10H19O3N composite yields 6.25 methane and 3.75 carbon dioxide."""
    assert METHANE_MOL_PER_MOL == 6.25
    assert CARBON_DIOXIDE_MOL_PER_MOL == 3.75
    assert CO2_CH4_MOLAR_RATIO == 0.6


def test_nitrogen_release_uses_the_same_theoretical_oxygen_demand() -> None:
    """The modeled nitrogen yield is derived from the same substrate ThOD."""
    assert THEORETICAL_OXYGEN_DEMAND_G_PER_MOL == 400.0
    assert NITROGEN_RELEASE_MG_PER_MG_COD == 14.0 / 400.0
