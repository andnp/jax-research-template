from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from process_control.disturbances.generator import DisturbanceState, apply_disturbances
from process_control.fields import Phase
from process_control.streams import Stream
from process_control_benchmarks.chlorine.composition import (
    CHLORINE_DISTURBANCE_EFFECTS,
    compute_demand,
    demand_slug,
    rain_storm,
)
from process_control_benchmarks.chlorine.schema import chlorine_schema


def _stream(
    flow: float,
    free_chlorine: float,
    demand: float | jax.Array = 0.0,
    ammonia: float = 0.0,
    turbidity: float = 0.0,
    organics: float = 0.0,
) -> Stream:
    schema = chlorine_schema()
    values = {
        "free_chlorine": free_chlorine,
        "demand": demand,
        "ammonia_n": ammonia,
        "turbidity": turbidity,
        "organics": organics,
    }
    return Stream(
        flow=jnp.asarray(flow),
        components=jnp.stack([jnp.asarray(values[name]) for name in schema.names]),
        temperature_k=jnp.asarray(293.15),
        pressure_pa=jnp.asarray(101_325.0),
        schema=schema,
        phase=Phase.LIQUID,
    )


def _value(stream: Stream, name: str) -> jax.Array:
    return stream.components[stream.schema.index(name)]


def test_demand_slug_adds_to_demand() -> None:
    stream = _stream(flow=50.0, free_chlorine=1.0, demand=0.5)
    result = demand_slug(stream, jnp.array(2.0))

    assert jnp.allclose(_value(result, "ammonia_n"), jnp.array(0.2))
    assert jnp.allclose(_value(result, "turbidity"), jnp.array(4.0))
    assert jnp.allclose(_value(result, "organics"), jnp.array(1.0))
    assert float(_value(result, "demand")) > float(_value(stream, "demand"))
    assert jnp.allclose(result.flow, stream.flow)
    assert jnp.allclose(_value(result, "free_chlorine"), _value(stream, "free_chlorine"))


def test_rain_storm_increases_flow_and_turbidity() -> None:
    stream = _stream(flow=50.0, free_chlorine=1.0, demand=0.5)
    result = rain_storm(stream, jnp.array(3.0))

    assert jnp.allclose(result.flow, jnp.array(80.0))
    assert jnp.allclose(_value(result, "turbidity"), jnp.array(45.0))


def test_rain_storm_dilutes_residual() -> None:
    stream = _stream(flow=50.0, free_chlorine=2.0, demand=0.5)
    result = rain_storm(stream, jnp.array(5.0))

    expected_residual = 2.0 * (50.0 / (50.0 + 50.0))
    assert jnp.allclose(_value(result, "free_chlorine"), jnp.array(expected_residual))
    assert float(_value(result, "free_chlorine")) < float(_value(stream, "free_chlorine"))


def test_zero_magnitude_at_zero_flow_is_finite_no_op() -> None:
    stream = _stream(flow=0.0, free_chlorine=2.0, demand=0.5, ammonia=0.4, turbidity=1.0, organics=0.8)

    result = rain_storm(stream, jnp.array(0.0))

    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(result))
    assert jnp.allclose(result.flow, stream.flow)
    for name in ("free_chlorine", "ammonia_n", "turbidity", "organics"):
        assert jnp.allclose(_value(result, name), _value(stream, name))


@pytest.mark.parametrize(("flow", "magnitude"), [(0.0, 1.0), (1e-12, 0.0), (1e-12, 1e-12)])
def test_storm_at_zero_and_near_zero_flow_is_finite_under_jit(flow: float, magnitude: float) -> None:
    result = jax.jit(rain_storm)(_stream(flow=flow, free_chlorine=2.0, demand=0.5), jnp.array(magnitude))

    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(result))


def test_carried_totals_apply_each_chlorine_effect_once() -> None:
    """Overlapping pulses enter as one carried total per disturbance type."""
    state = replace(DisturbanceState.create((), jax.random.key(0), 2), active_magnitudes=jnp.asarray((2.0, 3.0)))

    result = jax.jit(apply_disturbances, static_argnums=2)(state, _stream(100.0, 1.0), CHLORINE_DISTURBANCE_EFFECTS)

    assert result.flow == pytest.approx(130.0)
    assert _value(result, "ammonia_n") == pytest.approx(0.2 * (100.0 / 130.0) + 0.6)
    assert _value(result, "turbidity") == pytest.approx(49.0)
    assert _value(result, "organics") == pytest.approx(1.0 * (100.0 / 130.0) + 0.9)


def test_zero_carried_totals_preserve_chlorine_stream_exactly() -> None:
    """Unconditional zero-magnitude application is an exact identity."""
    stream = _stream(
        0.0,
        1.0,
        demand=compute_demand(jnp.asarray(3.0), jnp.asarray(5.0), jnp.asarray(4.0)),
        ammonia=3.0,
        turbidity=4.0,
        organics=5.0,
    )

    result = jax.jit(apply_disturbances, static_argnums=2)(
        DisturbanceState.create((), jax.random.key(0), 2), stream, CHLORINE_DISTURBANCE_EFFECTS
    )

    for actual, expected in zip(jax.tree.leaves(result), jax.tree.leaves(stream), strict=True):
        assert jnp.array_equal(actual, expected)
