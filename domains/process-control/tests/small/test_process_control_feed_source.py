import jax.numpy as jnp
import pytest
from process_control.units.anaerobic_digester import digester_feed_schema
from process_control.units.feed_source import FeedSource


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
