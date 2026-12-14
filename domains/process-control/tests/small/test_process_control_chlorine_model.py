import pytest

from process_control_benchmarks.chlorine.config import ChlorineBenchmarkConfig
from process_control.disturbances.types import DISTURBANCE_DEMAND_SLUG, DISTURBANCE_RAIN_STORM
from process_control_benchmarks.chlorine.model import build_chlorine_model, flow_ceiling
from process_control.units.reactive_cstr import ReactiveCSTR


def test_direct_mode_binds_one_stream_dose_and_instrument_params() -> None:
    """
    Bind direct dose actions to the pump and one canonical influent stream.
    Node and instrument parameters remain explicit in the model pytree.
    """
    model = build_chlorine_model(ChlorineBenchmarkConfig())

    assert tuple(spec.name for spec in model.specs.actions) == ("dose",)
    assert tuple(spec.name for spec in model.specs.exogenous) == ("influent",)
    assert isinstance(model.flowsheet.nodes["segment_0"].unit, ReactiveCSTR)
    assert set(model.default_params().nodes) == {f"segment_{index}" for index in range(10)}
    assert {"dose_pump", "residual_sensor", "flow_sensor"} <= set(model.default_params().instruments)


def test_supervisory_mode_routes_setpoint_through_a_controller() -> None:
    """
    Expose the remote residual setpoint only when supervisory control is selected.
    The loop binding owns dose generation and stores its gains in instrument params.
    """
    model = build_chlorine_model(ChlorineBenchmarkConfig(controller_mode="supervisory"))

    assert tuple(spec.name for spec in model.specs.actions) == ("residual_setpoint",)
    assert tuple(model.instrumentation.loops) == ("chlorine_dose",)
    assert "chlorine_loop" in model.default_params().instruments


def test_contact_topology_requires_a_static_positive_segment_count() -> None:
    """
    Reject an invalid segment count before it can size the node graph.
    Traced parameters do not determine Flowsheet topology.
    """
    with pytest.raises(ValueError, match="segment count"):
        ChlorineBenchmarkConfig(basin_segments=0)


def test_inlet_bounds_cover_configured_disturbances() -> None:
    """Size exogenous bounds in the disturbance units before JAX execution."""
    config = ChlorineBenchmarkConfig(disturbance_events=((0, 2, 1.0, DISTURBANCE_RAIN_STORM), (2, 3, 2.0, DISTURBANCE_DEMAND_SLUG)))
    model = build_chlorine_model(config)
    fields = model.specs.exogenous[0].fields
    assert fields is not None
    component_high = fields["components"].high

    assert flow_ceiling(config) == 110.0
    assert fields["flow"].high == 110.0
    assert isinstance(component_high, tuple)
    assert component_high[2] == pytest.approx(0.825)
    assert component_high[3] == pytest.approx(24.56)


def test_disturbance_magnitudes_are_nonnegative_for_the_bound_scenario() -> None:
    """Reject reversed disturbance magnitudes that violate the configured envelope semantics."""
    with pytest.raises(ValueError, match="magnitudes must be non-negative"):
        ChlorineBenchmarkConfig(disturbance_events=((0, 2, -1.0, DISTURBANCE_RAIN_STORM),))
