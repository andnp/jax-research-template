import jax.numpy as jnp
import pytest
from process_control.actuators.calibrated_flow import CalibratedFlowActuator
from process_control.units.anaerobic_digester import digester_feed_schema
from process_control.units.feed_source import CalibratedPumpSource, FeedSource


def test_feed_source_emits_the_flow_and_component_signals_at_its_fixed_context() -> None:
    """The feed carries its flow and components unchanged and reports the configured temperature and pressure."""
    source = FeedSource(digester_feed_schema(), temperature_k=308.15, pressure_pa=101_325.0)
    inputs = {"flow": jnp.asarray(0.5), "components": jnp.asarray(12.0)}

    flow = source.evaluate_group("flow", None, {}, inputs, None).values[0]
    components = source.evaluate_group("components", None, {}, inputs, None).values[0]
    temperature, pressure = source.evaluate_group("context", None, {}, inputs, None).values

    assert flow == 0.5
    assert components.tolist() == [12.0]
    assert temperature == pytest.approx(308.15)
    assert pressure == pytest.approx(101_325.0)


def test_feed_source_rejects_an_unknown_evaluation_group() -> None:
    """An unknown group name fails loudly rather than returning an empty feed."""
    source = FeedSource(digester_feed_schema(), temperature_k=308.15, pressure_pa=101_325.0)

    with pytest.raises(ValueError, match="feed source has no group 'mixing'"):
        source.evaluate_group("mixing", None, {}, {}, None)


def test_calibrated_pump_source_emits_curve_flow_from_command() -> None:
    """A voltage command selects pump flow from its calibration curve in kernel flow units."""
    schema = digester_feed_schema()
    curve = CalibratedFlowActuator(
        names=("P101",),
        command_knots=jnp.asarray(((0.0, 7.0),)),
        flow_knots=jnp.asarray(((0.0, 0.08316),)),
        min_command=jnp.asarray((0.0,)),
        max_command=jnp.asarray((7.0,)),
        command_unit="V",
        flow_unit="m3/h",
    )
    source = CalibratedPumpSource(
        schema,
        curve,
        "P101",
        tuple(0.0 for _ in schema.names),
        temperature_k=293.15,
        pressure_pa=101_325.0,
    )

    flow = jnp.asarray(4.0)
    realized = jnp.asarray(
        source.evaluate_group("flow", None, {}, {"command": flow}, None).values[0]
    )

    assert realized == pytest.approx(0.04752)
