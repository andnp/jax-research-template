from process_control.economics.gwp_ipcc_ar6 import N2O_GWP_100


def test_nitrous_oxide_global_warming_potential_is_273() -> None:
    """
    IPCC AR6 WG1 Chapter 7, Table 7.15 gives N₂O GWP-100 as 273.
    """
    assert N2O_GWP_100 == 273.0
