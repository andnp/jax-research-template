import pytest
from process_control.disturbances.generator import DisturbanceSpec
from process_control.disturbances.types import DISTURBANCE_DEMAND_SLUG, DISTURBANCE_RAIN_STORM
from process_control.units.reactive_cstr import ReactiveCSTR
from process_control_benchmarks.chlorine.config import ChlorineBenchmarkConfig
from process_control_benchmarks.chlorine.model import build_chlorine_model, flow_ceiling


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


def test_inlet_bounds_cover_the_practical_exponential_tail() -> None:
    """Finite model bounds cover forty mean marks for configured recurring disturbances."""
    config = ChlorineBenchmarkConfig(
        disturbance_specs=(
            DisturbanceSpec(DISTURBANCE_RAIN_STORM, 1 / 5_000, 2.0, 500.0),
            DisturbanceSpec(DISTURBANCE_DEMAND_SLUG, 1 / 5_000, 1.5, 500.0, time_weighted=True),
        )
    )
    model = build_chlorine_model(config)
    fields = model.specs.exogenous[0].fields
    assert fields is not None
    component_high = fields["components"].high

    assert flow_ceiling(config) == 900.0
    assert fields["flow"].high == 900.0
    assert isinstance(component_high, tuple)
    assert component_high[2] == pytest.approx(22.425)
    assert component_high[3] == pytest.approx(1_325.56)


def test_chlorine_default_disturbance_specs_match_validation_scenarios() -> None:
    """The default rates and marks preserve the old validation schedule's mean load."""
    config = ChlorineBenchmarkConfig()
    specs = {spec.type_id: spec for spec in config.disturbance_specs}

    demand_slug = specs[DISTURBANCE_DEMAND_SLUG]
    rain_storm = specs[DISTURBANCE_RAIN_STORM]

    assert demand_slug.rate_per_step == 1 / 5_000
    assert demand_slug.mean_magnitude == 1.5
    assert demand_slug.mean_duration_steps == 500.0
    assert demand_slug.time_weighted
    assert rain_storm.rate_per_step == 1 / 5_000
    assert rain_storm.mean_magnitude == 2.0
    assert rain_storm.mean_duration_steps == 500.0
    assert not rain_storm.time_weighted
    assert config.disturbance_slot_count == 7


def test_disturbance_magnitudes_are_nonnegative_for_the_bound_scenario() -> None:
    """Reject negative mark means before they can become generator configuration."""
    with pytest.raises(ValueError, match="pulse means must be positive"):
        DisturbanceSpec(DISTURBANCE_RAIN_STORM, 1 / 5_000, -1.0, 500.0)
