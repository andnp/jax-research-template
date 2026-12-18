from dataclasses import replace

import jax.numpy as jnp
import pytest
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.conservation.transfers import liquid_transfer_ledger
from process_control.fields import Phase
from process_control.flowsheet import Port, RhsEvaluation
from process_control.integration_records import IntegrationContext
from process_control.streams import Stream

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
    """A reserved volume component and non-mass basis cannot silently produce ambiguous rates."""
    with pytest.raises(ValueError, match="reserved"):
        liquid_transfer_ledger("outlet", OUTLET, replace(SCHEMA, names=("volume", "tracer")))
    molar = replace(SCHEMA.bases[0], unit="mol/m3")
    with pytest.raises(ValueError, match="kg/m3"):
        liquid_transfer_ledger("outlet", OUTLET, replace(SCHEMA, bases=(molar, SCHEMA.bases[1])))
