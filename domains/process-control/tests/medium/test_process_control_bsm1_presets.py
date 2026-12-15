import pytest
from process_control.benchmarks.bsm1 import bsm1_reference_closed_loop


def test_rejects_unknown_weather() -> None:
    """Only the BSM1 weather profiles can drive the reference."""
    with pytest.raises(ValueError, match="weather"):
        bsm1_reference_closed_loop("drought")


