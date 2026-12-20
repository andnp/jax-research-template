"""Generic adapter from a BoundModel to the acceptance Build protocol."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from process_control.acceptance.adapter import Coordinate, Exogenous, ParameterVector, Step
from process_control.flowsheet import Port
from process_control.integration_records import AdvanceStatus
from process_control.model import BoundModel, Handle, Params, StepStatus
from process_control.streams import Stream
from process_control.sysid.frozen_fit import FrozenFit
from process_control.sysid.parameter_space import ParameterCoordinate, ParameterSpace
from process_control.unit_registry import integrated_unit, unit_definition, validate_unit
from process_control.units.holdup import VariableHoldup


@dataclass(frozen=True, slots=True)
class InventoryTerm:
    path: str
    factor: float = 1.0
    index: int | None = None
    transform: Callable[[jax.Array], jax.Array] | None = None


@dataclass(frozen=True, slots=True)
class InventorySpec:
    unit: str
    terms: tuple[InventoryTerm, ...]


@dataclass(frozen=True, slots=True)
class TransferRoute:
    scope: str
    ledger: str
    rate: str
    key: str
    sign: float
    unit: str


class BoundModelState(NamedTuple):
    handle: Handle
    sensors: Mapping[str, jax.Array]


@dataclass(frozen=True, slots=True)
class BoundModelBuild:
    model: BoundModel
    parameter_space: ParameterSpace
    initial_exogenous: Exogenous
    additional_inventory_specs: Mapping[str, InventorySpec] = field(default_factory=dict)
    additional_transfer_routes: tuple[TransferRoute, ...] = ()
    frozen_fit: FrozenFit | None = None
    inventory_specs: Mapping[str, InventorySpec] = field(init=False)
    transfer_routes: tuple[TransferRoute, ...] = field(init=False)

    def __post_init__(self) -> None:
        inventory_specs = dict(_holdup_inventory_specs(self.model))
        duplicate_specs = sorted(set(inventory_specs) & set(self.additional_inventory_specs))
        if duplicate_specs:
            raise ValueError(f"inventory specs are derived for holdup scopes {duplicate_specs}")
        inventory_specs.update(self.additional_inventory_specs)
        transfer_routes = (*_holdup_transfer_routes(self.model), *self.additional_transfer_routes)
        object.__setattr__(self, "inventory_specs", inventory_specs)
        object.__setattr__(self, "transfer_routes", tuple(transfer_routes))
        if self.frozen_fit is not None:
            self.frozen_fit.values_for(self.parameter_space)
        for coordinate in self.parameter_space.coordinates:
            _acceptance_metadata(coordinate)
        for spec in self.inventory_specs.values():
            validate_unit(spec.unit)
        ledger_units = {ledger.name: ledger.units for ledger in self.model.flowsheet.ledgers}
        transfer_keys = [route.key for route in self.transfer_routes]
        if len(set(transfer_keys)) != len(transfer_keys):
            raise ValueError("transfer route keys must be unique")
        for route in self.transfer_routes:
            if route.sign not in (-1.0, 1.0):
                raise ValueError(f"transfer route {route.key!r} sign must be -1 or 1")
            try:
                rate_unit = ledger_units[route.ledger][route.rate]
            except KeyError as error:
                raise ValueError(f"transfer route {route.key!r} names an unknown ledger rate") from error
            validate_unit(rate_unit)
            validate_unit(route.unit)

    @property
    def sensor_units(self) -> Mapping[str, str]:
        return {spec.name: spec.unit for spec in self.model.specs.sensors}

    @property
    def transfer_units(self) -> Mapping[str, str]:
        return {route.key: route.unit for route in self.transfer_routes}

    @property
    def closure_scopes(self) -> Mapping[str, tuple[str, ...]]:
        return {
            scope: tuple(route.key for route in self.transfer_routes if route.scope == scope)
            for scope in self.inventory_specs
        }

    def parameter_vector(self) -> ParameterVector:
        space = self.parameter_space
        values = space.encode(space.template) if self.frozen_fit is None else self.frozen_fit.values_for(space)
        metadata = [_acceptance_metadata(coordinate) for coordinate in space.coordinates]
        coordinates = tuple(
            Coordinate(
                path=coordinate.path,
                value=float(value),
                unit=unit,
                low=coordinate.lower,
                high=coordinate.upper,
                source=source,
            )
            for coordinate, value, (unit, source) in zip(
                space.coordinates, np.asarray(values), metadata, strict=True
            )
        )
        return ParameterVector(values, coordinates)

    def fitted_params(self) -> Params:
        if self.frozen_fit is None:
            raise ValueError("bound model build has no frozen fit")
        return self.frozen_fit.apply(self.parameter_space, self.model.default_params(allow_unfitted=True))

    def initial_state(self, params: jax.Array | ParameterVector, initial: Mapping[str, jax.Array]) -> BoundModelState:
        sdk_params = self._decode(_parameter_values(params))

        def explicit_initial_state(
            current_params: Params, inlets: Mapping[str, Stream]
        ) -> Mapping[str, object]:
            template = self.model.initial_state(current_params, inlets)
            return _replace_initial_values(template, initial)

        initialized_model = replace(self.model, initial_state=explicit_initial_state)
        handle, sensors, status = initialized_model.init(
            jax.random.key(0), sdk_params, self.initial_exogenous
        )
        initialized = (
            (status.integration_status == AdvanceStatus.SUCCESS)
            & status.plant_valid
            & status.sensors_valid
            & status.exogenous_valid
        )
        if not bool(initialized):
            raise ValueError("explicit initial state or configured initial exogenous values are invalid")
        return BoundModelState(handle, sensors)

    def compile(
        self, params: jax.Array | ParameterVector
    ) -> Callable[
        [BoundModelState, Mapping[str, jax.Array], Exogenous, jax.Array], Step
    ]:
        sdk_params = self._decode(_parameter_values(params))

        def transition(
            state: BoundModelState,
            action: Mapping[str, jax.Array],
            exogenous: Exogenous,
            key: jax.Array,
        ) -> Step:
            handle, sensors, status = self.model.step(state.handle, action, exogenous, key, sdk_params)
            transfers = {
                route.key: route.sign * status.ledger_quadratures[route.ledger][route.rate]
                for route in self.transfer_routes
            }
            return Step(
                state=BoundModelState(handle, sensors),
                sensors=sensors,
                transfers=transfers,
                status=_status_flags(status),
            )

        return transition

    def inventories(self, state: BoundModelState) -> Mapping[str, jax.Array]:
        plant = {
            name.removeprefix("plant."): item.value
            for name, item in self.model.inspect(state.handle).items()
            if name.startswith("plant.")
        }
        values = _plant_values(plant)
        result = {}
        for name, spec in self.inventory_specs.items():
            if not spec.terms:
                raise ValueError(f"inventory {name!r} must have at least one state term")
            missing = sorted(term.path for term in spec.terms if term.path not in values)
            if missing:
                raise ValueError(f"inventory {name!r} names missing state paths {missing}")
            first = values[spec.terms[0].path]
            first = first if spec.terms[0].index is None else first[spec.terms[0].index]
            total = jnp.zeros_like(first)
            for term in spec.terms:
                value = values[term.path]
                if term.transform is not None:
                    value = term.transform(value)
                if term.index is not None:
                    value = value[term.index]
                total = total + term.factor * value
            result[name] = total
        return result

    def sensors(self, state: BoundModelState) -> Mapping[str, jax.Array]:
        return state.sensors

    def _decode(self, values: jax.Array) -> Params:
        return self.parameter_space.decode(self.model.default_params(allow_unfitted=True), values)


def _acceptance_metadata(coordinate: ParameterCoordinate) -> tuple[str, str]:
    if coordinate.unit is None or coordinate.source is None:
        raise ValueError(f"parameter {coordinate.path!r} needs a unit and source for acceptance")
    validate_unit(coordinate.unit)
    if not coordinate.source.strip():
        raise ValueError(f"parameter {coordinate.path!r} needs a nonempty source")
    return coordinate.unit, coordinate.source


def _parameter_values(params: jax.Array | ParameterVector) -> jax.Array:
    return params.values if isinstance(params, ParameterVector) else params


def _plant_values(plant: Mapping[str, object]) -> dict[str, jax.Array]:
    path_leaves, _ = jax.tree_util.tree_flatten_with_path(plant)
    return {_plant_path(path): jnp.asarray(value) for path, value in path_leaves}


def _replace_initial_values(
    template: Mapping[str, object], initial: Mapping[str, jax.Array]
) -> Mapping[str, object]:
    supplied = dict(initial)
    seen: set[str] = set()

    def replace_leaf(path: tuple[object, ...], original: object) -> jax.Array:
        name = _plant_path(path)
        if name not in supplied:
            raise ValueError(f"initial state is missing {name!r}")
        seen.add(name)
        original_value = jnp.asarray(original)
        value = jnp.asarray(supplied[name])
        if value.shape != original_value.shape:
            raise ValueError(f"initial state {name!r} must have shape {original_value.shape}, got {value.shape}")
        return value.astype(original_value.dtype)

    result = jax.tree_util.tree_map_with_path(replace_leaf, template)
    extra = sorted(set(supplied) - seen)
    if extra:
        raise ValueError(f"initial state has unknown paths {extra}")
    return result


def _plant_path(path: tuple[object, ...]) -> str:
    parts = []
    for key in path:
        if isinstance(key, jax.tree_util.DictKey):
            parts.append(str(key.key))
        elif isinstance(key, jax.tree_util.GetAttrKey):
            parts.append(key.name)
        elif isinstance(key, jax.tree_util.SequenceKey):
            parts.append(str(key.idx))
        else:
            raise ValueError(f"unsupported state path component {key!r}")
    return ".".join(parts)


def _status_flags(status: StepStatus) -> Mapping[str, jax.Array]:
    return {
        "held": status.held_last_good,
        "sensors_valid": status.sensors_valid,
        "exogenous_valid": status.exogenous_valid,
        "exogenous_in_range": status.exogenous_in_range,
        "plant_valid": status.plant_valid,
    }


def _holdup_inventory_specs(model: BoundModel) -> Mapping[str, InventorySpec]:
    specs: dict[str, InventorySpec] = {}
    ledger_units = {ledger.name: ledger.units for ledger in model.flowsheet.ledgers}
    for name, node in model.flowsheet.nodes.items():
        if not isinstance(node.unit, VariableHoldup):
            continue
        unit = node.unit
        specs[f"{name}.water"] = InventorySpec("m3", (InventoryTerm(f"{name}.volume_m3"),))
        outlet = next(iter(unit.outlet_ports))
        ledger = ledger_units[f"{name}.{outlet}"]
        for index, (component, basis) in enumerate(zip(unit.schema.names, unit.schema.bases, strict=True)):
            dimension = unit_definition(basis.unit).dimension.partition("[")[0]
            if not dimension.endswith("_concentration"):
                continue
            amount_unit = integrated_unit(ledger[component])
            specs[f"{name}.{component}"] = InventorySpec(
                amount_unit,
                (InventoryTerm(f"{name}.amount_coordinates", index=index, transform=unit.chart.amounts),),
            )
    return specs


def _holdup_transfer_routes(model: BoundModel) -> tuple[TransferRoute, ...]:
    ledger_units = {ledger.name: ledger.units for ledger in model.flowsheet.ledgers}
    routes: list[TransferRoute] = []
    for name, node in model.flowsheet.nodes.items():
        if not isinstance(node.unit, VariableHoldup):
            continue
        unit = node.unit
        scopes = [f"{name}.water"]
        scopes.extend(
            f"{name}.{component}"
            for component, basis in zip(unit.schema.names, unit.schema.bases, strict=True)
            if unit_definition(basis.unit).dimension.partition("[")[0].endswith("_concentration")
        )
        for port in unit.inlet_ports:
            source = model.flowsheet.sources[Port(name, port)]
            ledger = f"{name}.{port}@in" if isinstance(source, str) else f"{source.node}.{source.port}"
            for scope in scopes:
                rate = "volume" if scope.endswith(".water") else scope.removeprefix(f"{name}.")
                if rate not in ledger_units[ledger]:
                    raise ValueError(
                        f"holdup {name!r} inlet port {port!r} ledger is missing rate {rate!r}"
                    )
                routes.append(
                    TransferRoute(
                        scope, ledger, rate, f"{scope}.in.{port}", 1.0, integrated_unit(ledger_units[ledger][rate])
                    )
                )
        for port in unit.outlet_ports:
            ledger = f"{name}.{port}"
            for scope in scopes:
                rate = "volume" if scope.endswith(".water") else scope.removeprefix(f"{name}.")
                if rate in ledger_units[ledger]:
                    routes.append(
                        TransferRoute(
                            scope, ledger, rate, f"{scope}.out.{port}", -1.0, integrated_unit(ledger_units[ledger][rate])
                        )
                    )
    return tuple(routes)
