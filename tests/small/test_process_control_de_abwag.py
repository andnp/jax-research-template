import pytest
from process_control.economics.de_abwag import assessed_annual_levy_eur


def test_compliant_levy_is_halved() -> None:
    """
    AbwAG § 9(5) halves the § 9(4) levy when permit conditions are met.
    """
    assert assessed_annual_levy_eur(18.0, 1000.0, 0.0, 0) == pytest.approx(12.8844)


def test_abwag_applies_half_or_full_exceedance_percent() -> None:
    """
    AbwAG § 4(4) applies half the excess after one violation and the full excess after repeated violations.
    """
    assert assessed_annual_levy_eur(18.0, 1000.0, 10.0, 1) == pytest.approx(27.05724)
    assert assessed_annual_levy_eur(18.0, 1000.0, 10.0, 2) == pytest.approx(28.34568)


def test_levy_rejects_negative_assessment_inputs() -> None:
    """
    An annual levy cannot be assessed from negative flow, limits, exceedance or violation counts.
    """
    with pytest.raises(ValueError, match="nonnegative"):
        assessed_annual_levy_eur(18.0, -1.0, 0.0, 0)
