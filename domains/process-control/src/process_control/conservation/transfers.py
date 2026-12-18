"""Ledger declarations for conserved liquid transfers."""

from __future__ import annotations

from collections.abc import Mapping

import jax
from process_control.components import ComponentSchema
from process_control.fields import Phase
from process_control.flowsheet import Port, RhsEvaluation
from process_control.integration_records import IntegrationContext
from process_control.ledger import LedgerSpec


def liquid_transfer_ledger(
    name: str, outlet: Port, schema: ComponentSchema
) -> LedgerSpec[Mapping[str, object], RhsEvaluation]:
    """Declare volume and component mass rates for one liquid outlet stream."""
    if not name:
        raise ValueError("ledger name must be nonempty")
    if "volume" in schema.names:
        raise ValueError("component name 'volume' is reserved by the transfer ledger")
    if any(basis.unit != "kg/m3" for basis in schema.bases):
        raise ValueError("liquid transfer ledgers require kg/m3 component bases")

    units = {"volume": "m3/h", **{component: "kg/h" for component in schema.names}}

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
