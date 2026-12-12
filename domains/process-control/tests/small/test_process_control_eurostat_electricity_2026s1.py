from process_control.economics.eurostat_electricity_2026s1 import ELECTRICITY_EUR_PER_KWH


def test_electricity_price_matches_eurostat_band_id_2026s1() -> None:
    """
    Eurostat dataset nrg_pc_205 reports 0.1559 EUR/kWh for EU27 band ID in 2026-S1, excluding recoverable taxes.
    """
    assert ELECTRICITY_EUR_PER_KWH == 0.1559
