"""Declarations that compile an equipment graph into the process-control kernel."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum

import jax
import jax.numpy as jnp

from process_control.flowsheet import Flowsheet, Node, Port, RhsEvaluation, build_flowsheet
from process_control.integration_policy import IntegrationPolicy
from process_control.ledger import LedgerSpec
from process_control.unit_registry import unit_definition
from process_control.units.contract import ContinuousUnit


@dataclass(frozen=True)
class EquipmentPort:
    equipment: str
    port: str

    def __post_init__(self) -> None:
        if not self.equipment or not self.port:
            raise ValueError("equipment and port names must not be empty")


@dataclass(frozen=True)
class Action:
    name: str
    unit: str

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("action name must not be empty")
        unit_definition(self.unit)


@dataclass(frozen=True)
class EquipmentField:
    equipment: str
    field: str

    def __post_init__(self) -> None:
        if not self.equipment or not self.field:
            raise ValueError("equipment and field names must not be empty")


class TransferTiming(Enum):
    INTEGRATION_STAGE = "integration_stage"
    INTERVAL_START = "interval_start"


@dataclass(frozen=True)
class Transfer:
    source: EquipmentPort
    target: EquipmentPort
    timing: TransferTiming = TransferTiming.INTEGRATION_STAGE


@dataclass(frozen=True)
class Measurement:
    name: str
    source: EquipmentField
    unit: str
    lag_s: float = 0.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("measurement name and source must not be empty")
        unit_definition(self.unit)
        if self.lag_s < 0.0:
            raise ValueError("measurement lag must be non-negative")


@dataclass(frozen=True)
class Equipment:
    name: str
    unit: ContinuousUnit
    params: object
    policy: IntegrationPolicy
    actions: Mapping[str, Action] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("equipment name must not be empty")
        for port, action in self.actions.items():
            if not port or not isinstance(action, Action):
                raise ValueError("equipment actions must map non-empty ports to Action declarations")


@dataclass(frozen=True)
class Plant:
    equipment: tuple[Equipment, ...]
    transfers: tuple[Transfer, ...]
    inlets: Mapping[str, EquipmentPort]
    outlets: Mapping[str, EquipmentPort]
    measurements: tuple[Measurement, ...] = ()
    ledgers: tuple[LedgerSpec[Mapping[str, object], RhsEvaluation], ...] = ()

    def __post_init__(self) -> None:
        names = tuple(item.name for item in self.equipment)
        if not names or len(set(names)) != len(names):
            raise ValueError("plant equipment names must be non-empty and unique")
        measurement_names = tuple(item.name for item in self.measurements)
        if len(measurement_names) != len(set(measurement_names)):
            raise ValueError("measurement names must be unique")
        known = set(names)
        for measurement in self.measurements:
            if measurement.source.equipment not in known:
                raise ValueError(
                    f"measurement {measurement.name!r} refers to unknown equipment {measurement.source.equipment!r}"
                )

    def compile(self) -> Flowsheet:
        if any(transfer.timing is not TransferTiming.INTEGRATION_STAGE for transfer in self.transfers):
            raise NotImplementedError("interval-start transfers are declared but not compiled yet")
        nodes = {
            item.name: Node(
                item.unit,
                item.params,
                inputs={port: action.name for port, action in item.actions.items()},
                policy=item.policy,
            )
            for item in self.equipment
        }
        connections = tuple(
            (Port(transfer.source.equipment, transfer.source.port), Port(transfer.target.equipment, transfer.target.port))
            for transfer in self.transfers
        )
        return build_flowsheet(
            nodes,
            connections,
            {name: Port(target.equipment, target.port) for name, target in self.inlets.items()},
            {name: Port(source.equipment, source.port) for name, source in self.outlets.items()},
            self.ledgers,
        )


def convert_unit(value: float | jax.Array, source: str, target: str) -> jax.Array:
    source_definition = unit_definition(source)
    target_definition = unit_definition(target)
    if source_definition.dimension != target_definition.dimension:
        raise ValueError(f"cannot convert {source!r} ({source_definition.dimension}) to {target!r} ({target_definition.dimension})")
    si_value = jnp.asarray(value) * source_definition.scale + source_definition.offset
    return (si_value - target_definition.offset) / target_definition.scale
