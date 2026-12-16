"""Printed BSM1 targets inherited by the AvN extension."""

from process_control_benchmarks.bsm1_avn.model import _nitrate_params


def test_bsm1_avn_nitrate_loop_uses_published_bsm1_setpoint() -> None:
    """The BSM1 nitrate controller's printed 1 g N/m3 target is retained."""
    assert float(_nitrate_params().local_setpoint) == 1.0
