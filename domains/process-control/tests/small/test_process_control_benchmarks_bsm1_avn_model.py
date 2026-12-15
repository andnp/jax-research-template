from collections.abc import Iterator

import jax
import pytest
from process_control.units.asmg1.schema import ASMG1_SCHEMA
from process_control.units.reactive_cstr import ReactiveCSTR
from process_control_benchmarks.bsm1_avn.config import BSM1AvNConfig
from process_control_benchmarks.bsm1_avn.model import build_bsm1_avn_model


@pytest.fixture
def float64() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


def test_bound_avn_reactors_use_the_asmg1_schema(float64: None) -> None:
    """Bound AvN uses ASMG1 species, including nitrite and dissolved gases."""
    del float64
    model = build_bsm1_avn_model(BSM1AvNConfig(sensor_noise=False))
    unit = model.flowsheet.nodes["reactor_1"].unit
    assert isinstance(unit, ReactiveCSTR)
    schema = unit.schema

    assert schema == ASMG1_SCHEMA
    assert schema.index("s_no") >= 0
    assert schema.index("s_n2o") >= 0
