import jax
import jax.numpy as jnp
import pytest
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.disturbances.types import (
    AMMONIA_N,
    DEMAND,
    DISTURBANCE_COMPONENTS,
    DISTURBANCE_DEMAND_SLUG,
    DISTURBANCE_NONE,
    DISTURBANCE_RAIN_STORM,
    FREE_CHLORINE,
    ORGANICS,
    TURBIDITY,
    apply_disturbance_type,
    demand_slug,
    rain_storm,
)
from process_control.fields import Phase
from process_control.streams import Stream

SCHEMA = ComponentSchema(
    names=DISTURBANCE_COMPONENTS,
    particulate=(False,) * len(DISTURBANCE_COMPONENTS),
    tss_factor=(0.0,) * len(DISTURBANCE_COMPONENTS),
    bases=tuple(ComponentBasis("mg/L", Quantity.PROXY, name) for name in DISTURBANCE_COMPONENTS),
)


def _stream(
    flow: float,
    free_chlorine: float,
    demand: float = 0.0,
    ammonia: float = 0.0,
    turbidity: float = 0.0,
    organics: float = 0.0,
) -> Stream:
    values = {
        FREE_CHLORINE: free_chlorine,
        DEMAND: demand,
        AMMONIA_N: ammonia,
        TURBIDITY: turbidity,
        ORGANICS: organics,
    }
    return Stream(
        flow=jnp.asarray(flow),
        components=jnp.stack([jnp.asarray(values[name]) for name in SCHEMA.names]),
        temperature_k=jnp.asarray(293.15),
        pressure_pa=jnp.asarray(101_325.0),
        schema=SCHEMA,
        phase=Phase.LIQUID,
    )


def _value(stream: Stream, name: str) -> jax.Array:
    return stream.components[stream.schema.index(name)]


class TestDisturbanceTypes:
    def test_demand_slug_adds_to_demand(self) -> None:
        stream = _stream(flow=50.0, free_chlorine=1.0, demand=0.5)
        result = demand_slug(stream, jnp.array(2.0))

        assert jnp.allclose(_value(result, AMMONIA_N), jnp.array(0.2))
        assert jnp.allclose(_value(result, TURBIDITY), jnp.array(4.0))
        assert jnp.allclose(_value(result, ORGANICS), jnp.array(1.0))
        assert float(_value(result, DEMAND)) > float(_value(stream, DEMAND))
        assert jnp.allclose(result.flow, stream.flow)
        assert jnp.allclose(_value(result, FREE_CHLORINE), _value(stream, FREE_CHLORINE))

    def test_rain_storm_increases_flow_and_demand(self) -> None:
        stream = _stream(flow=50.0, free_chlorine=1.0, demand=0.5)
        result = rain_storm(stream, jnp.array(3.0))

        assert jnp.allclose(result.flow, jnp.array(80.0))
        assert jnp.allclose(_value(result, TURBIDITY), jnp.array(45.0))

    def test_rain_storm_dilutes_residual(self) -> None:
        stream = _stream(flow=50.0, free_chlorine=2.0, demand=0.5)
        result = rain_storm(stream, jnp.array(5.0))

        expected_residual = 2.0 * (50.0 / (50.0 + 50.0))
        assert jnp.allclose(_value(result, FREE_CHLORINE), jnp.array(expected_residual))
        assert float(_value(result, FREE_CHLORINE)) < float(_value(stream, FREE_CHLORINE))

    def test_zero_magnitude_at_zero_flow_is_finite_no_op(self) -> None:
        stream = _stream(flow=0.0, free_chlorine=2.0, demand=0.5, ammonia=0.4, turbidity=1.0, organics=0.8)

        result = rain_storm(stream, jnp.array(0.0))

        assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(result))
        assert jnp.allclose(result.flow, stream.flow)
        for name in (FREE_CHLORINE, AMMONIA_N, TURBIDITY, ORGANICS):
            assert jnp.allclose(_value(result, name), _value(stream, name))

    def test_storm_at_zero_and_near_zero_flow_is_finite_under_jit(self) -> None:
        jit_rain_storm = jax.jit(rain_storm)

        for flow, magnitude in ((0.0, 1.0), (1e-12, 0.0), (1e-12, 1e-12)):
            result = jit_rain_storm(_stream(flow=flow, free_chlorine=2.0, demand=0.5), jnp.array(magnitude))

            assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(result))

    def test_apply_disturbance_type_dispatches_correctly(self) -> None:
        stream = _stream(flow=60.0, free_chlorine=1.5, demand=0.3)
        mag = jnp.array(1.0)

        none_result = apply_disturbance_type(stream, jnp.array(DISTURBANCE_NONE), mag)
        assert jnp.allclose(_value(none_result, DEMAND), _value(stream, DEMAND))
        assert jnp.allclose(none_result.flow, stream.flow)

        slug_result = apply_disturbance_type(stream, jnp.array(DISTURBANCE_DEMAND_SLUG), mag)
        expected_slug = demand_slug(stream, mag)
        assert jnp.allclose(_value(slug_result, AMMONIA_N), _value(expected_slug, AMMONIA_N))

        storm_result = apply_disturbance_type(stream, jnp.array(DISTURBANCE_RAIN_STORM), mag)
        expected_storm = rain_storm(stream, mag)
        assert jnp.allclose(storm_result.flow, expected_storm.flow)
        assert jnp.allclose(_value(storm_result, TURBIDITY), _value(expected_storm, TURBIDITY))

    def test_schema_without_a_disturbed_component_is_rejected(self) -> None:
        names = (FREE_CHLORINE, DEMAND, AMMONIA_N, TURBIDITY)
        schema = ComponentSchema(
            names=names,
            particulate=(False,) * 4,
            tss_factor=(0.0,) * 4,
            bases=tuple(ComponentBasis("mg/L", Quantity.PROXY, name) for name in names),
        )
        stream = Stream(
            flow=jnp.asarray(50.0),
            components=jnp.zeros((4,)),
            temperature_k=jnp.asarray(293.15),
            pressure_pa=jnp.asarray(101_325.0),
            schema=schema,
            phase=Phase.LIQUID,
        )

        with pytest.raises(ValueError, match=ORGANICS):
            demand_slug(stream, jnp.array(1.0))
