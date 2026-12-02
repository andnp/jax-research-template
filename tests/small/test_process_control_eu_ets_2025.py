from process_control.economics.eu_ets_2025 import ALLOWANCE_EUR_PER_KG_CO2E, ALLOWANCE_EUR_PER_TONNE_CO2E


def test_2025_allowance_price_matches_esma_annual_average() -> None:
    """
    ESMA Carbon Markets Report 2026 reports the 2025 annual EUA average as 74 EUR/tCO₂e.
    """
    assert ALLOWANCE_EUR_PER_TONNE_CO2E == 74.0
    assert ALLOWANCE_EUR_PER_KG_CO2E == 0.074
