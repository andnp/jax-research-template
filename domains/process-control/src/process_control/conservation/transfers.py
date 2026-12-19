"""Ledger declarations for conserved stream transfers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import jax
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import Phase
from process_control.integration_records import IntegrationContext
from process_control.ledger import LedgerSpec
from process_control.unit_registry import label_for, unit_definition

if TYPE_CHECKING:
    from process_control.flowsheet import Port, RhsEvaluation
    from process_control.streams import Stream

_PLAIN = (Quantity.SPECIES, Quantity.PROXY)
_BASIS_QUALIFIED = (Quantity.ELEMENT, Quantity.COD, Quantity.EQUIVALENT)


def _carries_amount(basis: ComponentBasis) -> bool:
    """Whether a component's basis is a concentration, so that flow times it is an amount per hour."""
    return unit_definition(basis.unit).dimension.partition("[")[0].endswith("_concentration")


def _component_rate_unit(name: str, basis: ComponentBasis) -> str:
    """Return the hourly rate label of a component's amount: its concentration's dimension times flow, at scale per hour."""
    if basis.quantity not in _PLAIN + _BASIS_QUALIFIED:
        raise ValueError(
            f"liquid transfer ledger cannot integrate component {name!r} with {basis.quantity.value} basis "
            f"{basis.reference!r} in {basis.unit!r}"
        )
    definition = unit_definition(basis.unit)
    concentration, bracket, qualifier = definition.dimension.partition("[")
    flow = f"{concentration.removesuffix('_concentration')}_flow"
    if bracket:
        flow += f"[{qualifier}"
    elif basis.quantity in _BASIS_QUALIFIED:
        flow += f"[{basis.reference}]"
    try:
        return label_for(flow, definition.scale / 3600.0)
    except ValueError as error:
        raise ValueError(f"liquid transfer ledger cannot integrate component {name!r}: {error}") from error


def liquid_transfer_ledger(
    name: str, outlet: Port, schema: ComponentSchema
) -> LedgerSpec[Mapping[str, object], RhsEvaluation]:
    """Declare volume and component amount rates for one liquid outlet stream.

    Only components whose basis is a concentration are integrated. Intensive properties such as turbidity, pH or
    temperature carry no amount, so they get no key.
    """
    def stream(evaluation: RhsEvaluation) -> Stream:
        try:
            return evaluation.streams[outlet]
        except KeyError as error:
            raise ValueError(f"ledger {name!r} cannot find liquid outlet {outlet}") from error

    return _liquid_transfer_ledger(name, schema, stream)


def gas_transfer_ledger(name: str, outlet: Port, schema: ComponentSchema) -> LedgerSpec[Mapping[str, object], RhsEvaluation]:
    """Declare total and component molar rates for one gas outlet stream."""
    if not name:
        raise ValueError("ledger name must be nonempty")
    for component, basis in zip(schema.names, schema.bases, strict=True):
        if basis.quantity is not Quantity.SPECIES or basis.unit != "mol/mol":
            raise ValueError(f"gas transfer ledger requires {component!r} to be a mol/mol species")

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
            raise ValueError(f"ledger {name!r} cannot find gas outlet {outlet}") from error
        if stream.phase is not Phase.GAS or stream.schema != schema:
            raise ValueError(f"ledger {name!r} stream does not match its gas component schema")
        return {"moles": stream.flow, **{component: stream.flow * stream.components[index] for index, component in enumerate(schema.names)}}

    component_rate_units = {
        component: label_for("molar_flow", unit_definition("mol/h").scale * unit_definition(basis.unit).scale)
        for component, basis in zip(schema.names, schema.bases, strict=True)
    }
    return LedgerSpec(name, {"moles": "mol/h", **component_rate_units}, rates)


def liquid_inlet_transfer_ledger(
    name: str, inlet_name: str, inlet: Port, schema: ComponentSchema
) -> LedgerSpec[Mapping[str, object], RhsEvaluation]:
    """Declare accepted quadratures for one named external liquid inlet stream."""

    def stream(evaluation: RhsEvaluation) -> Stream:
        try:
            return evaluation.inlets[inlet_name]
        except KeyError as error:
            raise ValueError(f"ledger {name!r} cannot find external liquid inlet {inlet_name!r} at {inlet}") from error

    return _liquid_transfer_ledger(name, schema, stream)


def _liquid_transfer_ledger(
    name: str,
    schema: ComponentSchema,
    resolve_stream: Callable[[RhsEvaluation], Stream],
) -> LedgerSpec[Mapping[str, object], RhsEvaluation]:
    if not name:
        raise ValueError("ledger name must be nonempty")
    if "volume" in schema.names:
        raise ValueError("component name 'volume' is reserved by the transfer ledger")

    amounts = [
        (index, component, basis)
        for index, (component, basis) in enumerate(zip(schema.names, schema.bases, strict=True))
        if _carries_amount(basis)
    ]
    units = {"volume": "m3/h", **{component: _component_rate_unit(component, basis) for _, component, basis in amounts}}

    def rates(
        state: Mapping[str, object],
        evaluation: RhsEvaluation,
        inputs: Mapping[str, jax.Array],
        context: IntegrationContext,
    ) -> Mapping[str, jax.Array]:
        del state, inputs, context
        stream = resolve_stream(evaluation)
        if stream.phase is not Phase.LIQUID or stream.schema != schema:
            raise ValueError(f"ledger {name!r} stream does not match its liquid component schema")
        component_rates = stream.flow * stream.components
        return {"volume": stream.flow, **{component: component_rates[index] for index, component, _ in amounts}}

    return LedgerSpec(name, units, rates)
