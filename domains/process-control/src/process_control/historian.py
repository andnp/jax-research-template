"""Declarations for mapping historian columns onto process-control specs."""

from dataclasses import dataclass
from math import isfinite
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from process_control.model import ActionSpec, ExogenousSpec, FieldSpec, Interface, SensorSpec
from process_control.sysid.resampling import ResamplingMethod


@dataclass(frozen=True, slots=True)
class TagBinding:
    """Map one historian column to one optional interface target."""

    column: str
    source_unit: str
    target: str | None = None
    target_unit: str | None = None
    scale: float = 1.0
    offset: float = 0.0
    aggregation: ResamplingMethod = ResamplingMethod.MEAN
    element_index: tuple[int, ...] | None = None
    mode: bool = False

    def __post_init__(self) -> None:
        if not self.column:
            raise ValueError("historian column must not be empty")
        if not self.source_unit:
            raise ValueError("historian source_unit must not be empty")
        if self.target is None:
            if self.element_index is not None or self.target_unit is not None:
                raise ValueError("channel-only historian bindings cannot set target_unit or element_index")
        elif not self.target_unit:
            raise ValueError("targeted historian bindings require target_unit")
        if not isfinite(self.scale) or not isfinite(self.offset):
            raise ValueError("historian scale and offset must be finite")
        if self.aggregation not in (
            ResamplingMethod.MEAN,
            ResamplingMethod.LAST,
            ResamplingMethod.BUCKET_LAST,
        ):
            raise ValueError("historian aggregation must be mean or last")
        if self.element_index is not None and any(index < 0 for index in self.element_index):
            raise ValueError("historian element_index must be non-negative")


@dataclass(frozen=True, slots=True)
class HistorianMap:
    """Validated time and tag mapping for one historian frame."""

    time_column: str
    sample_period: float
    bindings: tuple[TagBinding, ...]
    source_timezone: str | None = None

    def __post_init__(self) -> None:
        if not self.time_column:
            raise ValueError("historian time_column must not be empty")
        if not isfinite(self.sample_period) or self.sample_period <= 0.0:
            raise ValueError("historian sample_period must be finite and positive")
        period_ns = self.sample_period * 1_000_000_000
        if period_ns != round(period_ns):
            raise ValueError("historian sample_period must be an integer number of nanoseconds")
        if self.source_timezone == "":
            raise ValueError("historian source_timezone must not be empty")
        if self.source_timezone is not None:
            try:
                ZoneInfo(self.source_timezone)
            except ZoneInfoNotFoundError as error:
                raise ValueError(f"unknown historian source_timezone {self.source_timezone!r}") from error
        columns = tuple(binding.column for binding in self.bindings)
        if len(set(columns)) != len(columns):
            raise ValueError(f"historian columns must be unique, got {columns}")

    def validate(self, interface: Interface | None = None) -> None:
        """Validate mapped targets against an optional bound-model interface."""
        self._resolve_bindings(interface)

    def _resolve_bindings(self, interface: Interface | None) -> tuple[_ResolvedBinding, ...]:
        if interface is None:
            if any(binding.target is not None for binding in self.bindings):
                raise ValueError("historian target validation requires an Interface")
            return tuple(_ResolvedBinding(binding) for binding in self.bindings)
        spec_groups: dict[str, dict[str, ActionSpec | ExogenousSpec | SensorSpec]] = {
            "action": {spec.name: spec for spec in interface.actions},
            "exogenous": {spec.name: spec for spec in interface.exogenous},
            "sensor": {spec.name: spec for spec in interface.sensors},
        }
        writers: set[str] = set()
        expected_targets: dict[str, set[str]] = {}
        resolved: list[_ResolvedBinding] = []
        for binding in self.bindings:
            if binding.target is None:
                resolved.append(_ResolvedBinding(binding))
                continue
            category, separator, remainder = binding.target.partition(".")
            if not separator or category not in spec_groups:
                raise ValueError(f"historian target {binding.target!r} has an invalid category")
            spec, spec_name, field_name = _resolve_target(category, remainder, spec_groups[category])
            if spec is None:
                raise ValueError(f"historian target {binding.target!r} does not resolve; declare {spec_name!r}")
            field = _field_spec(spec, field_name, binding.target)
            resolved.append(
                _ResolvedBinding(binding, category, spec, spec_name, field_name, field)
            )
            keys = _target_keys(binding, field)
            expected_targets.setdefault(binding.target, set()).update(
                _target_component_keys(binding.target, field)
            )
            for key in keys:
                if key in writers:
                    raise ValueError(f"historian target {binding.target!r} has more than one writer")
                writers.add(key)
            _validate_field(binding, field, binding.target)

        required = {
            f"exogenous.{spec.name}{field_suffix}{index_suffix}"
            for spec in interface.exogenous
            for field_name, field in _exogenous_fields(spec)
            for field_suffix in (f".{field_name}" if field_name else "",)
            for index_suffix in _index_suffixes(field.shape)
        }
        missing = sorted(required - writers)
        if missing:
            raise ValueError(f"historian mapping is missing required exogenous targets: {missing}")


def _resolve_target(
    category: str,
    remainder: str,
    specs: dict[str, ActionSpec | ExogenousSpec | SensorSpec],
) -> tuple[ActionSpec | ExogenousSpec | SensorSpec | None, str, str | None]:
    for name in sorted(specs, key=len, reverse=True):
        if remainder == name:
            return specs[name], name, None
        prefix = f"{name}."
        if remainder.startswith(prefix) and remainder[len(prefix) :]:
            return specs[name], name, remainder[len(prefix) :]
    return None, remainder, None


def _field_spec(spec: ActionSpec | ExogenousSpec | SensorSpec, field_name: str | None, target: str) -> FieldSpec:
    if isinstance(spec, ActionSpec | SensorSpec):
        if field_name is not None:
            raise ValueError(f"target {target!r} cannot name a field")
        return FieldSpec(spec.shape, spec.unit, spec.low, spec.high)
    if spec.shape is not None:
        if field_name is not None:
            raise ValueError(f"signal exogenous target {target!r} cannot name a field")
        return _signal_field(spec)
    if field_name is None or spec.fields is None or field_name not in spec.fields:
        raise ValueError(f"stream exogenous target {target!r} must name a declared field")
    return spec.fields[field_name]


def _index_suffixes(shape: tuple[int, ...]) -> tuple[str, ...]:
    return tuple(_format_index("", index) for index in _index_tuples(shape))


def _format_index(target: str, index: tuple[int, ...]) -> str:
    if not index:
        return target
    return f"{target}[{','.join(str(value) for value in index)}]"


def _target_keys(binding: TagBinding, field: FieldSpec) -> tuple[str, ...]:
    assert binding.target is not None
    suffixes = _index_suffixes(field.shape)
    if binding.element_index is None:
        if field.shape != ():
            raise ValueError(f"historian target {binding.target!r} needs element_index for shape {field.shape}")
        return (binding.target,)
    expected = tuple(int(index) for index in binding.element_index)
    if _format_index("", expected) not in suffixes:
        raise ValueError(f"historian target {binding.target!r} has an invalid element_index")
    return (_format_index(binding.target, expected),)


def _target_component_keys(target: str, field: FieldSpec) -> tuple[str, ...]:
    return tuple(_format_index(target, index) for index in _index_tuples(field.shape))


def _validate_field(binding: TagBinding, field: FieldSpec, target: str) -> None:
    units = field.unit if isinstance(field.unit, tuple) else (field.unit,)
    if binding.element_index is None:
        expected_unit = units[0]
    else:
        expected_unit = units[binding.element_index[0] if len(units) > 1 else 0]
    if binding.target_unit != expected_unit:
        raise ValueError(f"historian target {target!r} expects target_unit {expected_unit!r}; fix target_unit")


def _exogenous_fields(spec: ExogenousSpec) -> tuple[tuple[str | None, FieldSpec], ...]:
    if spec.shape is not None:
        return ((None, _signal_field(spec)),)
    return tuple((name, field) for name, field in (spec.fields or {}).items())
