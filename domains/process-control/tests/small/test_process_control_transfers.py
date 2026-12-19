from dataclasses import replace

import jax.numpy as jnp
import pytest
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.conservation.transfers import gas_transfer_ledger, liquid_inlet_transfer_ledger, liquid_transfer_ledger
from process_control.fields import Phase
from process_control.flowsheet import Port, RhsEvaluation
from process_control.integration_records import IntegrationContext
from process_control.streams import Stream
from process_control.unit_registry import integrated_unit
from process_control.units.asm1 import ASM1_SCHEMA

SCHEMA = ComponentSchema(
    ("salt", "tracer"),
    (False, False),
    (0.0, 0.0),
    (ComponentBasis("kg/m3", Quantity.SPECIES, "salt"), ComponentBasis("kg/m3", Quantity.SPECIES, "tracer")),
)
OUTLET = Port("tank", "out")
GAS_SCHEMA = ComponentSchema(
    ("methane", "carbon_dioxide"),
    (False, False),
    (0.0, 0.0),
    (ComponentBasis("mol/mol", Quantity.SPECIES, "gas"),) * 2,
)


def _evaluation(phase: Phase = Phase.LIQUID, schema: ComponentSchema = SCHEMA) -> RhsEvaluation:
    return RhsEvaluation(
        derivative={},
        streams={
            OUTLET: Stream(
                jnp.asarray(2.0),
                jnp.asarray([3.0, 0.5]),
                jnp.asarray(293.15),
                jnp.asarray(101325.0),
                schema,
                phase,
            )
        },
        diagnostics={},
        inlets={},
    )


def test_liquid_transfer_ledger_reports_volume_and_component_mass_rates() -> None:
    """A liquid outlet yields one volume rate and one mass rate per component."""
    ledger = liquid_transfer_ledger("outlet", OUTLET, SCHEMA)

    rates = ledger.evaluate({}, _evaluation(), {}, IntegrationContext({}))

    assert ledger.units == {"volume": "m3/h", "salt": "kg/h", "tracer": "kg/h"}
    assert jnp.allclose(jnp.asarray([rates["volume"], rates["salt"], rates["tracer"]]), jnp.asarray([2.0, 6.0, 1.0]))


def test_liquid_inlet_transfer_ledger_reports_external_stream_rates() -> None:
    """A named external inlet uses the same volume and component rates as an outlet ledger."""
    inlet = Port("tank", "inlet")
    stream = Stream(jnp.asarray(2.0), jnp.asarray([3.0, 0.5]), jnp.asarray(293.15), jnp.asarray(101325.0), SCHEMA, Phase.LIQUID)
    evaluation = RhsEvaluation(derivative={}, streams={}, diagnostics={}, inlets={"feed": stream})
    ledger = liquid_inlet_transfer_ledger("tank.inlet@in", "feed", inlet, SCHEMA)

    rates = ledger.evaluate({}, evaluation, {}, IntegrationContext({}))

    assert ledger.units == {"volume": "m3/h", "salt": "kg/h", "tracer": "kg/h"}
    assert jnp.allclose(jnp.asarray([rates["volume"], rates["salt"], rates["tracer"]]), jnp.asarray([2.0, 6.0, 1.0]))


def test_gas_transfer_ledger_reports_total_and_component_molar_rates() -> None:
    """A gas outlet integrates total molar flow and each mole-fraction-weighted species rate."""
    outlet = Port("digester", "biogas")
    evaluation = RhsEvaluation(
        derivative={},
        streams={outlet: Stream(jnp.asarray(12.0), jnp.asarray([0.7, 0.3]), jnp.asarray(293.15), jnp.asarray(101325.0), GAS_SCHEMA, Phase.GAS)},
        diagnostics={},
        inlets={},
    )
    ledger = gas_transfer_ledger("digester.biogas", outlet, GAS_SCHEMA)

    rates = ledger.evaluate({}, evaluation, {}, IntegrationContext({}))

    assert ledger.units == {"moles": "mol/h", "methane": "mol/h", "carbon_dioxide": "mol/h"}
    assert all(integrated_unit(unit) == "mol" for unit in ledger.units.values())
    assert jnp.allclose(
        jnp.asarray([rates["moles"], rates["methane"], rates["carbon_dioxide"]]),
        jnp.asarray([12.0, 8.4, 3.6]),
    )


def test_liquid_inlet_transfer_ledger_rejects_missing_external_stream() -> None:
    """An inlet ledger names the missing external stream and its destination port."""
    inlet = Port("tank", "inlet")
    ledger = liquid_inlet_transfer_ledger("tank.inlet@in", "feed", inlet, SCHEMA)

    with pytest.raises(ValueError, match="external liquid inlet 'feed'.*tank.inlet"):
        ledger.evaluate(
            {}, RhsEvaluation(derivative={}, streams={}, diagnostics={}, inlets={}), {}, IntegrationContext({})
        )


def test_liquid_transfer_ledger_rejects_wrong_phase_schema_and_port() -> None:
    """A declaration fails when its stream is not the declared liquid schema and port."""
    ledger = liquid_transfer_ledger("outlet", OUTLET, SCHEMA)
    with pytest.raises(ValueError, match="does not match"):
        ledger.evaluate({}, _evaluation(Phase.GAS), {}, IntegrationContext({}))
    with pytest.raises(ValueError, match="does not match"):
        other = replace(SCHEMA, names=("other", "tracer"))
        ledger.evaluate({}, _evaluation(schema=other), {}, IntegrationContext({}))
    with pytest.raises(ValueError, match="cannot find"):
        ledger.evaluate(
            {}, RhsEvaluation(derivative={}, streams={}, diagnostics={}, inlets={}), {}, IntegrationContext({})
        )


def test_liquid_transfer_ledger_rejects_ambiguous_declarations() -> None:
    """A reserved volume component cannot silently produce ambiguous rates."""
    with pytest.raises(ValueError, match="reserved"):
        liquid_transfer_ledger("outlet", OUTLET, replace(SCHEMA, names=("volume", "tracer")))


def test_liquid_transfer_ledger_integrates_asm_style_g_per_m3_bases() -> None:
    """A g/m3 COD, N and O2 outlet yields g COD/h, g N/h and g/h rates that integrate to their gram amounts."""
    schema = ComponentSchema(
        ("s_s", "s_no", "s_o"),
        (False, False, False),
        (0.0, 0.0, 0.0),
        (
            ComponentBasis("g/m3", Quantity.COD, "COD"),
            ComponentBasis("g/m3", Quantity.ELEMENT, "N"),
            ComponentBasis("g/m3", Quantity.SPECIES, "O2"),
        ),
    )
    ledger = liquid_transfer_ledger("outlet", OUTLET, schema)
    evaluation = RhsEvaluation(
        derivative={},
        streams={OUTLET: Stream(jnp.asarray(2.0), jnp.asarray([3.0, 0.5, 1.5]), jnp.asarray(293.15), jnp.asarray(101325.0), schema, Phase.LIQUID)},
        diagnostics={},
        inlets={},
    )

    rates = ledger.evaluate({}, evaluation, {}, IntegrationContext({}))

    assert ledger.units == {"volume": "m3/h", "s_s": "g COD/h", "s_no": "g N/h", "s_o": "g/h"}
    amounts = {name: integrated_unit(unit) for name, unit in ledger.units.items()}
    assert amounts == {"volume": "m3", "s_s": "g COD", "s_no": "g N", "s_o": "g"}
    half_hour = jnp.asarray(0.5)
    integrated = jnp.stack([rates[name] * half_hour for name in ledger.units])
    assert jnp.allclose(integrated, jnp.asarray([1.0, 3.0, 0.5, 1.5]))


@pytest.mark.parametrize(
    ("basis", "rate"),
    [
        (ComponentBasis("kg/m3", Quantity.SPECIES, "salt"), "kg/h"),
        (ComponentBasis("g/m3", Quantity.SPECIES, "O2"), "g/h"),
        (ComponentBasis("g/m3", Quantity.PROXY, "TSS"), "g/h"),
        (ComponentBasis("g/m3", Quantity.COD, "COD"), "g COD/h"),
        (ComponentBasis("g/m3", Quantity.ELEMENT, "P"), "g P/h"),
        (ComponentBasis("kg/m3", Quantity.ELEMENT, "N"), "kg N/h"),
        (ComponentBasis("mol/m3", Quantity.SPECIES, "salt"), "mol/h"),
        (ComponentBasis("mol/m3", Quantity.EQUIVALENT, "HCO3-"), "mol HCO3-/h"),
        (ComponentBasis("mg/L", Quantity.SPECIES, "salt"), "g/h"),
        (ComponentBasis("mg N/L", Quantity.ELEMENT, "N"), "g N/h"),
        (ComponentBasis("mg/L as Cl2", Quantity.PROXY, "Cl2"), "g Cl2/h"),
        (ComponentBasis("eq/m3", Quantity.EQUIVALENT, "charge"), "eq charge/h"),
        (ComponentBasis("mol/m3", Quantity.ELEMENT, "C"), "mol C/h"),
    ],
)
def test_liquid_transfer_ledger_labels_amount_by_basis(basis: ComponentBasis, rate: str) -> None:
    """Plain mass and molar keep their units, while element, COD and equivalent amounts carry their reference."""
    ledger = liquid_transfer_ledger("outlet", OUTLET, ComponentSchema(("c",), (False,), (0.0,), (basis,)))

    assert ledger.units["c"] == rate


def test_liquid_transfer_ledger_labels_every_asm1_channel() -> None:
    """ASM1 outlets integrate every channel, with alkalinity as mol HCO3- rather than mass."""
    ledger = liquid_transfer_ledger("outlet", OUTLET, ASM1_SCHEMA)

    assert ledger.units["s_alk"] == "mol HCO3-/h"
    assert integrated_unit(ledger.units["s_alk"]) == "mol HCO3-"
    assert ledger.units["s_s"] == "g COD/h"
    assert ledger.units["s_nh"] == "g N/h"
    assert ledger.units["s_o"] == "g/h"


@pytest.mark.parametrize(
    ("basis", "message"),
    [
        (ComponentBasis("mol/m3", Quantity.ELEMENT, "N"), "no registered label matches"),
    ],
)
def test_liquid_transfer_ledger_rejects_bases_it_cannot_integrate(basis: ComponentBasis, message: str) -> None:
    """Volume-free or unregistered concentrations fail naming the component and its basis, never as mass."""
    schema = ComponentSchema(("alk",), (False,), (0.0,), (basis,))

    with pytest.raises(ValueError, match=message):
        liquid_transfer_ledger("outlet", OUTLET, schema)


def test_liquid_transfer_ledger_omits_intensive_components_and_keeps_the_amounts() -> None:
    """Turbidity has no amount, so the ledger integrates the concentrations and no key exists for turbidity."""
    schema = ComponentSchema(
        ("salt", "turbidity"),
        (False, False),
        (0.0, 0.0),
        (ComponentBasis("kg/m3", Quantity.SPECIES, "salt"), ComponentBasis("NTU", Quantity.PROXY, "turbidity")),
    )
    evaluation = _evaluation(schema=schema)
    evaluation = replace(evaluation, streams={OUTLET: replace(evaluation.streams[OUTLET], components=jnp.asarray([3.0, 0.5]))})

    ledger = liquid_transfer_ledger("outlet", OUTLET, schema)
    rates = ledger.evaluate({}, evaluation, {}, IntegrationContext({}))

    assert ledger.units == {"volume": "m3/h", "salt": "kg/h"}
    assert set(rates) == {"volume", "salt"}
    assert float(rates["salt"]) == pytest.approx(6.0)


def test_liquid_transfer_ledger_with_only_intensive_components_integrates_volume() -> None:
    """An outlet whose components are all intensive still reports its volume."""
    schema = ComponentSchema(("ph",), (False,), (0.0,), (ComponentBasis("pH", Quantity.PROXY, "ph"),))

    ledger = liquid_transfer_ledger("outlet", OUTLET, schema)

    assert ledger.units == {"volume": "m3/h"}
