import pytest
from process_control.economics.methanex_methanol_2026q4 import (
    COD_KG_O2_PER_KG_METHANOL,
    METHANOL_EUR_PER_KG,
    METHANOL_EUR_PER_KG_COD,
)


def test_methanol_cod_price_uses_posted_price_and_oxidation_balance() -> None:
    """
    Methanex Europe posted 875 EUR/tonne for Q4 2026; CH₃OH + 1.5 O₂ gives the COD cost proxy.
    """
    assert METHANOL_EUR_PER_KG == 0.875
    assert COD_KG_O2_PER_KG_METHANOL == 1.5
    assert METHANOL_EUR_PER_KG_COD == pytest.approx(0.875 / 1.5)
