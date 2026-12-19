"""Ledger declarations for conserved liquid transfers."""

from __future__ import annotations

from collections.abc import Mapping

import jax
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import Phase
from process_control.flowsheet import Port, RhsEvaluation
from process_control.integration_records import IntegrationContext
from process_control.ledger import LedgerSpec
from process_control.unit_registry import unit_definition

_PLAIN = (Quantity.SPECIES, Quantity.PROXY)
_BASIS_QUALIFIED = (Quantity.ELEMENT, Quantity.COD, Quantity.EQUIVALENT)


def _component_rate_unit(name: str, basis: ComponentBasis) -> str:
    """Return the hourly rate label of a component's amount, qualified by its reference unless it is plain mass or molar."""
    if basis.quantity not in _PLAIN + _BASIS_QUALIFIED:
        raise ValueError(
            f"liquid transfer ledger cannot integrate component {name!r} with {basis.quantity.value} basis "
            f"{basis.reference!r} in {basis.unit!r}"
        )
    if not basis.unit.endswith("/m3") or unit_definition(basis.unit).dimension not in ("mass_concentration", "molar_concentration"):
        raise ValueError(
            f"liquid transfer ledger cannot integrate component {name!r} with {basis.quantity.value} basis "
            f"{basis.reference!r} in {basis.unit!r}; declare a mass or molar concentration per m3, "
            "such as g/m3 for mg/L"
        )
    qualifier = f" {basis.reference}" if basis.quantity in _BASIS_QUALIFIED else ""
    rate = f"{basis.unit.removesuffix('/m3')}{qualifier}/h"
    try:
        unit_definition(rate)
    except ValueError as error:
        raise ValueError(f"liquid transfer ledger cannot integrate component {name!r}: {error}") from error
    return rate


def liquid_transfer_ledger(
    name: str, outlet: Port, schema: ComponentSchema
) -> LedgerSpec[Mapping[str, object], RhsEvaluation]:
    """Declare volume and component mass rates for one liquid outlet stream."""
    if not name:
        raise ValueError("ledger name must be nonempty")
    if "volume" in schema.names:
        raise ValueError("component name 'volume' is reserved by the transfer ledger")

    units = {
        "volume": "m3/h",
        **{component: _component_rate_unit(component, basis) for component, basis in zip(schema.names, schema.bases, strict=True)},
    }

    def rates(
        state: Mapping[str, object],
        evaluation: RhsEvaluation,
        inputs: Mapping[str, jax.Array],
        context: IntegrationContext,
    ) -> Mapping[str, jax.Array]:
        del state, inputs, context
        try:
            stream = evaluation.streams[outlet]
        except KeyError as error:
            raise ValueError(f"ledger {name!r} cannot find liquid outlet {outlet}") from error
        if stream.phase is not Phase.LIQUID or stream.schema != schema:
            raise ValueError(f"ledger {name!r} outlet {outlet} does not match its liquid component schema")
        return {"volume": stream.flow, **dict(zip(schema.names, stream.flow * stream.components, strict=True))}

    return LedgerSpec(name, units, rates)
