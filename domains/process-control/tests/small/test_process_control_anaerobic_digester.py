from collections.abc import Callable
from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from process_control.components import ComponentSchema
from process_control.fields import Phase
from process_control.streams import Stream
from process_control.units.anaerobic_digester import (
    AnaerobicDigesterUnit,
    DigesterParams,
    DigesterState,
    digester_feed_schema,
    digester_gas_schema,
    digester_liquid_schema,
    digester_rates,
    inorganic_carbon_state,
)
from process_control.units.contract import unit_outlets

type CompiledAdvance = Callable[[DigesterState, jax.Array], tuple[DigesterState, jax.Array, jax.Array]]


def _euler_step(state: DigesterState, derivative: DigesterState, dt: jax.Array):
    def advance_value(value: jax.Array, rate: jax.Array):
        return value + dt * rate

    return jax.tree.map(advance_value, state, derivative)


@pytest.fixture(scope="module")
def compiled_advance() -> CompiledAdvance:
    """Share one compiled continuous-unit step across digester contract tests."""
    feed_schema = digester_feed_schema()
    unit = AnaerobicDigesterUnit(feed_schema, digester_liquid_schema(), digester_gas_schema())
    params = DigesterParams()
    feed_temperature_k = jnp.asarray(288.15)

    def advance(state: DigesterState, flow: jax.Array) -> tuple[DigesterState, jax.Array, jax.Array]:
        feed = Stream(
            flow=flow,
            components=jnp.asarray([30_000.0]),
            temperature_k=feed_temperature_k,
            pressure_pa=jnp.asarray(101_325.0),
            schema=feed_schema,
            phase=Phase.LIQUID,
        )
        inputs = {"temperature": jnp.asarray(35.0)}
        derivative = unit.derivatives(state, {"feed": feed}, inputs, params)
        next_state = unit.project(_euler_step(state, derivative, jnp.asarray(0.001)), params)
        gas = unit_outlets(unit, state, {"feed": feed}, inputs, params)["biogas"]
        return next_state, gas.flow, gas.components[0]

    return jax.jit(advance)


def _unit() -> tuple[AnaerobicDigesterUnit, DigesterParams, ComponentSchema]:
    feed_schema = digester_feed_schema()
    return AnaerobicDigesterUnit(feed_schema, digester_liquid_schema(), digester_gas_schema()), DigesterParams(), feed_schema


def _feed(schema: ComponentSchema, flow: jax.Array, cod: float = 30_000.0) -> Stream:
    return Stream(
        flow=flow,
        components=jnp.asarray([cod]),
        temperature_k=jnp.asarray(288.15),
        pressure_pa=jnp.asarray(101_325.0),
        schema=schema,
        phase=Phase.LIQUID,
    )


def test_digester_unit_exposes_liquid_and_biogas_streams(compiled_advance: CompiledAdvance) -> None:
    """Route liquid flow and expose finite biogas production.

    The methane fraction and declared gas composition stay in physical bounds.
    """
    unit, params, feed_schema = _unit()
    state = unit.initial_state(30_000.0, params)
    next_state, gas_flow, methane_fraction = compiled_advance(state, jnp.asarray(150.0))
    outlets = unit_outlets(
        unit,
        state,
        {"feed": _feed(feed_schema, jnp.asarray(150.0))},
        {"temperature": jnp.asarray(35.0)},
        params,
    )

    assert outlets["effluent"].flow == 150.0
    assert jnp.all(jnp.isfinite(jnp.stack(jax.tree.leaves(next_state))))
    assert jnp.isfinite(gas_flow) and gas_flow > 0.0
    assert 0.0 <= methane_fraction <= 1.0
    assert jnp.allclose(outlets["biogas"].components.sum(), 1.0)


def test_dissolved_gas_below_equilibrium_has_no_transfer_outflow() -> None:
    """Dissolved methane and carbon below equilibrium do not transfer into unmodeled gas."""
    unit, params, feed_schema = _unit()
    state = replace(
        unit.initial_state(30_000.0, params),
        s_ch4=jnp.asarray(0.0),
        s_ic=jnp.asarray(0.0),
        s_vfa=jnp.asarray(0.0),
    )
    feed = _feed(feed_schema, jnp.asarray(0.0), cod=0.0)
    inputs = {"temperature": jnp.asarray(35.0)}

    rates = digester_rates(state, feed.components[0], feed.flow, inputs["temperature"], params)
    derivative = unit.derivatives(state, {"feed": feed}, inputs, params)
    gas = unit_outlets(unit, state, {"feed": feed}, inputs, params)["biogas"]

    assert rates.methane_transfer == 0.0
    assert rates.carbon_transfer == 0.0
    assert derivative.s_ch4 == 0.0
    assert derivative.s_ic == 0.0
    assert gas.flow == 0.0


def test_digester_unit_closes_short_cod_balance_with_gas_outflow() -> None:
    """Check COD input against storage change and methane export.

    Eight compiled steps keep the conservation contract fast and deterministic.
    """
    unit, params, feed_schema = _unit()
    initial = unit.initial_state(30_000.0, params)
    flow = jnp.asarray(125.0)
    cod = jnp.asarray(30_000.0)
    dt = jnp.asarray(1e-4)

    def advance(state: DigesterState, _index: jax.Array) -> tuple[DigesterState, jax.Array]:
        feed = _feed(feed_schema, flow)
        inputs = {"temperature": jnp.asarray(35.0)}
        derivative = unit.derivatives(state, {"feed": feed}, inputs, params)
        gas = unit_outlets(unit, state, {"feed": feed}, inputs, params)["biogas"]
        next_state = unit.project(_euler_step(state, derivative, dt), params)
        pool = state.x_substrate + state.x_biomass + state.x_inert + state.s_vfa + state.s_ch4
        net_feed = flow / params.volume * (cod - pool) * dt
        methane_cod = gas.flow * gas.components[0] * 1e3 / 22.4 * 64.0 / params.volume * dt
        return next_state, net_feed - methane_cod

    def scan(initial_state: DigesterState):
        return jax.lax.scan(advance, initial_state, jnp.arange(8))

    final, residuals = jax.jit(scan)(initial)
    initial_pool = initial.x_substrate + initial.x_biomass + initial.x_inert + initial.s_vfa + initial.s_ch4
    final_pool = final.x_substrate + final.x_biomass + final.x_inert + final.s_vfa + final.s_ch4
    net_input = jnp.sum(residuals)
    residual = net_input - (final_pool - initial_pool)

    assert jnp.abs(residual) < 0.01 * jnp.abs(net_input)


def test_digester_unit_overload_lowers_ph_on_short_scan() -> None:
    """Check that a high dilution load raises VFA and lowers pH.

    The compiled rollout lasts 48 hourly steps, shorter than the legacy sweep.
    """
    unit, params, feed_schema = _unit()
    state = unit.initial_state(30_000.0, params)
    dt = jnp.asarray(0.04167)
    feed = _feed(feed_schema, jnp.asarray(1_500.0))

    def advance(current: DigesterState, _index: jax.Array) -> tuple[DigesterState, jax.Array]:
        derivative = unit.derivatives(current, {"feed": feed}, {"temperature": jnp.asarray(35.0)}, params)
        next_state = unit.project(_euler_step(current, derivative, dt), params)
        _, ph = inorganic_carbon_state(next_state.s_ic, next_state.alkalinity, jnp.asarray(35.0))
        return next_state, ph

    def scan(initial_state: DigesterState):
        return jax.lax.scan(advance, initial_state, jnp.arange(48))

    final, ph = jax.jit(scan)(state)
    _, initial_ph = inorganic_carbon_state(state.s_ic, state.alkalinity, jnp.asarray(35.0))

    assert final.s_vfa > state.s_vfa
    assert ph[-1] < initial_ph - 0.1
