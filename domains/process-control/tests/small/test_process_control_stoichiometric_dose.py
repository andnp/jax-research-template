from collections.abc import Mapping

import jax
import jax.numpy as jnp
import pytest
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import InputFieldSpec, Phase, PrescribedContext
from process_control.inventory import HoldupState
from process_control.streams import Stream
from process_control.units.contract import unit_outlets
from process_control.units.holdup import DRAW_INTERLOCK, HoldupParams, VariableHoldup
from process_control.units.reactive_cstr import ReactiveCSTR, ReactiveCSTRParams
from process_control.units.stoichiometric_dose import StoichiometricDoseParams, StoichiometricDoseSource


def _schema(basis: ComponentBasis | None = None) -> ComponentSchema:
    return ComponentSchema(
        names=("strong_charge", "carbonate"),
        particulate=(False, False),
        tss_factor=(0.0, 0.0),
        bases=(basis or ComponentBasis("eq/m3", Quantity.EQUIVALENT, "charge"), ComponentBasis("mol/m3", Quantity.SPECIES, "C")),
    )


def test_molar_dose_adds_stoichiometric_equivalents_per_reactor_volume() -> None:
    """Add the configured stoichiometric equivalent rate to the selected channel.

    The mapping is shared physics and remains valid under JIT compilation.
    """
    source = StoichiometricDoseSource.bind(
        _schema(),
        "strong_charge",
        "naoh_mol_per_h",
        StoichiometricDoseParams(equivalents_per_mole=jnp.float32(1.0)),
    )
    total = jnp.zeros((2,), dtype=jnp.float32)
    state = jnp.array([0.5, 3.0], dtype=jnp.float32)
    signals = {"naoh_mol_per_h": jnp.float32(2.0)}

    eager = source.add_to(total, state, signals, jnp.float32(298.15), jnp.float32(3.0), jnp.float32(2.0))
    compiled = jax.jit(source.add_to)(total, state, signals, jnp.float32(298.15), jnp.float32(3.0), jnp.float32(2.0))

    assert source.signals == ("naoh_mol_per_h",)
    assert jnp.allclose(eager, jnp.array([1.0, 0.0]))
    assert jnp.allclose(compiled, eager)


def test_dose_source_rejects_a_non_equivalent_target_channel() -> None:
    """Reject target channels whose basis cannot represent charge equivalents.

    A species concentration must not be reinterpreted as an equivalent balance.
    """
    schema = _schema(ComponentBasis("mol/m3", Quantity.SPECIES, "Na"))
    params = StoichiometricDoseParams(equivalents_per_mole=jnp.float32(1.0))

    with pytest.raises(ValueError, match="equivalent concentration"):
        StoichiometricDoseSource.bind(schema, "strong_charge", "dose", params)


def test_reactive_cstr_dose_uses_the_overridden_node_volume() -> None:
    """
    Changing the reactor volume changes dilution of the same extensive dose signal.
    """
    schema = _schema()
    source = StoichiometricDoseSource.bind(
        schema,
        "strong_charge",
        "dose",
        StoichiometricDoseParams(equivalents_per_mole=jnp.float32(1.0)),
    )
    reactor = ReactiveCSTR(schema, (source,), context=PrescribedContext(pressure_pa=101_325.0))
    state = jnp.array((0.5, 3.0), dtype=jnp.float32)
    feed = Stream(
        flow=jnp.float32(1.0),
        components=state,
        temperature_k=jnp.float32(298.15),
        pressure_pa=jnp.float32(101_325.0),
        schema=schema,
        phase=Phase.LIQUID,
    )
    inlets = {"in": feed}
    inputs = {"dose": jnp.float32(2.0), "temperature": jnp.float32(25.0)}

    half_volume = reactor.derivatives(state, inlets, inputs, ReactiveCSTRParams(volume=2.0), {})
    double_volume = reactor.derivatives(state, inlets, inputs, ReactiveCSTRParams(volume=4.0), {})

    assert jnp.allclose(half_volume, jnp.array((1.0, 0.0)))
    assert jnp.allclose(double_volume, jnp.array((0.5, 0.0)))


def test_reactive_cstr_source_receives_the_inlet_flow() -> None:
    """
    A flow-dependent source reads the same hydraulic flow as its CSTR feed.
    This keeps dose scaling tied to the stream instead of a second signal.
    """
    class FlowSource:
        schema = _schema()
        signals: tuple[str, ...] = ()

        @property
        def signal_fields(self) -> Mapping[str, InputFieldSpec]:
            return {}

        def add_to(
            self,
            total: jax.Array,
            state: jax.Array,
            signals: Mapping[str, jax.Array],
            temperature_k: jax.Array,
            flow_m3_per_h: jax.Array,
            volume_m3: jax.Array,
        ) -> jax.Array:
            del state, signals, temperature_k, volume_m3
            return total.at[0].add(flow_m3_per_h)

    schema = _schema()
    reactor = ReactiveCSTR(schema, (FlowSource(),), context=PrescribedContext(pressure_pa=101_325.0))
    zero = jnp.zeros((2,), dtype=jnp.float32)
    feed = Stream(
        flow=jnp.float32(2.5),
        components=zero,
        temperature_k=jnp.float32(298.15),
        pressure_pa=jnp.float32(101_325.0),
        schema=schema,
        phase=Phase.LIQUID,
    )

    rates = reactor.derivatives(
        zero,
        {"in": feed},
        {"temperature": jnp.float32(25.0)},
        ReactiveCSTRParams(volume=3.0), {}
    )

    assert jnp.allclose(rates, jnp.asarray((2.5, 0.0)))


def test_reactive_cstr_converts_temperature_for_bound_sources() -> None:
    """
    A source receives Kelvin when the CSTR context port is supplied in Celsius.
    """
    class TemperatureSource:
        schema = _schema()
        signals: tuple[str, ...] = ()

        @property
        def signal_fields(self) -> Mapping[str, InputFieldSpec]:
            return {}

        def add_to(
            self,
            total: jax.Array,
            state: jax.Array,
            signals: Mapping[str, jax.Array],
            temperature_k: jax.Array,
            flow_m3_per_h: jax.Array,
            volume_m3: jax.Array,
        ) -> jax.Array:
            del state, signals, flow_m3_per_h, volume_m3
            return total.at[0].add(temperature_k)

    schema = _schema()
    source = TemperatureSource()
    reactor = ReactiveCSTR(schema, (source,), context=PrescribedContext(pressure_pa=101_325.0))
    state = jnp.array((0.0, 0.0), dtype=jnp.float32)
    feed = Stream(
        flow=jnp.float32(0.0),
        components=state,
        temperature_k=jnp.float32(298.15),
        pressure_pa=jnp.float32(101_325.0),
        schema=schema,
        phase=Phase.LIQUID,
    )

    derivative = reactor.derivatives(
        state,
        {"in": feed},
        {"temperature": jnp.float32(25.0)},
        ReactiveCSTRParams(volume=1.0), {}
    )

    assert jnp.allclose(derivative[0], 298.15)


def test_variable_holdup_dose_uses_current_inventory_volume() -> None:
    """
    Extensive dose input remains constant as concentration rate tracks current holdup volume.
    """
    schema = _schema()
    source = StoichiometricDoseSource.bind(
        schema,
        "strong_charge",
        "dose",
        StoichiometricDoseParams(equivalents_per_mole=jnp.asarray(1.0)),
    )
    holdup = VariableHoldup(
        schema,
        inlets=("in",),
        draws=("out",),
        sources=(source,),
        context=PrescribedContext(pressure_pa=101_325.0),
    )
    feed = Stream(
        flow=jnp.asarray(0.0),
        components=jnp.zeros((2,)),
        temperature_k=jnp.asarray(298.15),
        pressure_pa=jnp.asarray(101_325.0),
        schema=schema,
        phase=Phase.LIQUID,
    )
    inputs = {
        "q_out": jnp.asarray(0.0),
        "dose": jnp.asarray(2.0),
        "temperature_k": jnp.asarray(298.15),
        DRAW_INTERLOCK: jnp.asarray(0),
    }
    params = HoldupParams(v_min_m3=jnp.asarray(1e-3))

    derivatives = []
    for volume in (2.0, 4.0):
        state = HoldupState(jnp.asarray(volume), jnp.zeros((2,)))
        inlets = {"in": feed}
        outlets = unit_outlets(holdup, state, inlets, inputs, params)
        derivatives.append(holdup.derivatives(state, inlets, inputs, params, outlets))

    assert jnp.allclose(derivatives[0].amount_coordinates, derivatives[1].amount_coordinates)
    assert jnp.allclose(derivatives[0].amount_coordinates, jnp.asarray((2.0, 0.0)))
