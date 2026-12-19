from dataclasses import replace

import jax.numpy as jnp
import pytest
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.conservation.transfers import liquid_transfer_ledger
from process_control.fields import Phase
from process_control.flowsheet import Port, RhsEvaluation
from process_control.integration_records import IntegrationContext
from process_control.streams import Stream
from process_control.unit_registry import integrated_unit

SCHEMA = ComponentSchema(
    ("salt", "tracer"),
    (False, False),
    (0.0, 0.0),
    (ComponentBasis("kg/m3", Quantity.SPECIES, "salt"), ComponentBasis("kg/m3", Quantity.SPECIES, "tracer")),
)
OUTLET = Port("tank", "out")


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
    )


def test_liquid_transfer_ledger_reports_volume_and_component_mass_rates() -> None:
    """A liquid outlet yields one volume rate and one mass rate per component."""
    ledger = liquid_transfer_ledger("outlet", OUTLET, SCHEMA)

    rates = ledger.evaluate({}, _evaluation(), {}, IntegrationContext({}))

    assert ledger.units == {"volume": "m3/h", "salt": "kg/h", "tracer": "kg/h"}
    assert jnp.allclose(jnp.asarray([rates["volume"], rates["salt"], rates["tracer"]]), jnp.asarray([2.0, 6.0, 1.0]))


def test_liquid_transfer_ledger_rejects_wrong_phase_schema_and_port() -> None:
    """A declaration fails when its stream is not the declared liquid schema and port."""
    ledger = liquid_transfer_ledger("outlet", OUTLET, SCHEMA)
    with pytest.raises(ValueError, match="does not match"):
        ledger.evaluate({}, _evaluation(Phase.GAS), {}, IntegrationContext({}))
    with pytest.raises(ValueError, match="does not match"):
        other = replace(SCHEMA, names=("other", "tracer"))
        ledger.evaluate({}, _evaluation(schema=other), {}, IntegrationContext({}))
    with pytest.raises(ValueError, match="cannot find"):
        ledger.evaluate({}, RhsEvaluation(derivative={}, streams={}, diagnostics={}), {}, IntegrationContext({}))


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
    ],
)
def test_liquid_transfer_ledger_labels_mass_by_basis(basis: ComponentBasis, rate: str) -> None:
    """Plain mass keeps its unit, while element and COD masses carry their reference in the label."""
    ledger = liquid_transfer_ledger("outlet", OUTLET, ComponentSchema(("c",), (False,), (0.0,), (basis,)))

    assert ledger.units["c"] == rate


@pytest.mark.parametrize(
    ("basis", "message"),
    [
        (ComponentBasis("mol/m3", Quantity.EQUIVALENT, "HCO3-"), "'alk' with equivalent basis 'HCO3-' in 'mol/m3'"),
        (ComponentBasis("mol/m3", Quantity.SPECIES, "salt"), "'alk' with species basis 'salt' in 'mol/m3'"),
        (ComponentBasis("mg/L", Quantity.SPECIES, "salt"), "'alk' with species basis 'salt' in 'mg/L'"),
    ],
)
def test_liquid_transfer_ledger_rejects_bases_it_cannot_integrate(basis: ComponentBasis, message: str) -> None:
    """Equivalent, molar and volume-free concentrations fail naming the component and its basis, never as mass."""
    schema = ComponentSchema(("alk",), (False,), (0.0,), (basis,))

    with pytest.raises(ValueError, match=message):
        liquid_transfer_ledger("outlet", OUTLET, schema)
