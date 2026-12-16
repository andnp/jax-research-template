"""Declarations for mapping historian columns onto process-control specs."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import isfinite
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import jax.numpy as jnp
import numpy as np

from process_control.model import ActionSpec, ExogenousSpec, FieldSpec, Interface, SensorSpec
from process_control.sysid.resampling import (
    ResamplingMethod,
    ResamplingPolicy,
    canonicalize,
    fill_gaps,
)
from process_control.sysid.trace import SamplingKind, SignalRole, SignalSeries, SignalSpec, UniformTrace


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
    sampling_kind: SamplingKind = SamplingKind.POINT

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
            ResamplingMethod.BUCKET_LAST,
        ):
            raise ValueError("historian aggregation must be MEAN or BUCKET_LAST")
        if self.element_index is not None and any(index < 0 for index in self.element_index):
            raise ValueError("historian element_index must be non-negative")


@dataclass(frozen=True, slots=True)
class _ResolvedBinding:
    binding: TagBinding
    category: str | None = None
    spec: ActionSpec | ExogenousSpec | SensorSpec | None = None
    spec_name: str | None = None
    field_name: str | None = None
    field: FieldSpec | None = None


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
        incomplete = {
            target: sorted(keys - writers)
            for target, keys in expected_targets.items()
            if keys - writers
        }
        if incomplete:
            raise ValueError(f"historian mappings are missing target components: {incomplete}")
        return tuple(resolved)


@dataclass(frozen=True, slots=True)
class MaskPredicate:
    """One threshold, membership, or boolean operation over named channels."""

    name: str
    operation: str
    channel: str | None = None
    threshold: float | None = None
    values: tuple[float, ...] = ()
    operands: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("predicate name must not be empty")
        if self.operation in {"gt", "ge", "lt", "le"} and (
            self.channel is None or self.threshold is None or not isfinite(self.threshold)
        ):
            raise ValueError("threshold predicates need a channel and finite threshold")
        if self.operation in {"in", "not_in"} and self.channel is None:
            raise ValueError("membership predicates need a channel")
        if self.operation in {"and", "or"} and not self.operands:
            raise ValueError("boolean predicates need at least one operand")
        if self.operation == "not" and len(self.operands) != 1:
            raise ValueError("not predicates need exactly one operand")
        if self.operation not in {"gt", "ge", "lt", "le", "in", "not_in", "and", "or", "not"}:
            raise ValueError(f"predicate operation {self.operation!r} is unsupported")


def load_historian(
    frame: object,
    mapping: HistorianMap,
    interface: Interface,
    predicates: tuple[MaskPredicate, ...] = (),
) -> UniformTrace:
    """Resample a Polars frame onto the map's UTC grid and retain its masks.

    Each trace row is timestamped at a grid boundary. Sensor samples remain at their recorded
    boundary; a mapped exogenous row supplies the input for the interval starting at that boundary.
    For point-sampled sensors, a replay prediction after interval ``i`` aligns with sensor row
    ``i + 1``.
    """
    try:
        import polars as pl
    except ImportError as error:
        raise ImportError(
            "historian loading requires the optional process-control historian extra"
        ) from error

    if not isinstance(frame, pl.DataFrame):
        raise TypeError("frame must be a Polars DataFrame")
    resolved_bindings = mapping._resolve_bindings(interface)
    required_columns = {
        mapping.time_column,
        *(resolved.binding.column for resolved in resolved_bindings),
    }
    missing = sorted(required_columns - set(frame.columns))
    if missing:
        raise ValueError(f"historian columns are missing; add {missing}")
    if frame.height == 0:
        raise ValueError("historian frame must contain at least one row")
    time_series = frame.get_column(mapping.time_column)
    if time_series.null_count():
        raise ValueError("historian timestamps must not be null")
    time_dtype = time_series.dtype
    if not isinstance(time_dtype, pl.Datetime):
        raise ValueError("historian time column must contain datetimes")
    time_expression = pl.col(mapping.time_column).dt
    if time_dtype.time_zone is None:
        if mapping.source_timezone is None:
            raise ValueError("naive historian timestamps require an explicit source_timezone")
        time_expression = time_expression.replace_time_zone(
            mapping.source_timezone,
            ambiguous="raise",
            non_existent="raise",
        ).dt
    time_expression = time_expression.convert_time_zone("UTC").cast(pl.Datetime("ns")).cast(pl.Int64)
    try:
        times_ns = frame.select(time_expression.alias("time_ns")).to_series().to_numpy()
    except pl.exceptions.PolarsError as error:
        raise ValueError("historian timestamps are ambiguous or nonexistent in source_timezone") from error
    times_ns = np.asarray(times_ns, dtype=np.int64)
    period_ns = round(mapping.sample_period * 1_000_000_000)
    grid_start = int(times_ns.min()) // period_ns * period_ns
    grid_end = int(times_ns.max()) // period_ns * period_ns
    grid_ns = np.arange(grid_start, grid_end + period_ns, period_ns, dtype=np.int64)
    origin_ns = grid_ns[0]
    grid = jnp.asarray((grid_ns - origin_ns).astype(np.float64) / 1_000_000_000)
    ordered_rows = np.argsort(times_ns, kind="stable")
    bin_indices = ((times_ns[ordered_rows] - grid_start) // period_ns).astype(np.int32)
    relative_times = jnp.asarray(
        (times_ns[ordered_rows] - origin_ns).astype(np.float64) / 1_000_000_000
    )

    ordered_bindings = tuple(resolved_bindings)
    source_values = frame.select(
        [
            pl.col(resolved.binding.column).cast(pl.Float64).fill_null(float("nan"))
            for resolved in ordered_bindings
        ]
    ).to_numpy()[ordered_rows]
    source_valid = np.isfinite(source_values)
    empty_columns = np.flatnonzero(~source_valid.any(axis=0))
    if empty_columns.size:
        raise ValueError(
            f"historian column {ordered_bindings[int(empty_columns[0])].binding.column!r} has no observation"
        )
    values_matrix = jnp.asarray(source_values)
    valid_matrix = jnp.asarray(source_valid)
    signals: list[SignalSeries] = []
    policies: dict[str, ResamplingPolicy] = {}
    for index, resolved in enumerate(ordered_bindings):
        binding = resolved.binding
        role = _binding_role(resolved)
        signal = SignalSeries(
            relative_times,
            values_matrix[:, index],
            SignalSpec(
                binding.column,
                role,
                binding.source_unit,
                binding.target,
                binding.mode,
                binding.sampling_kind,
            ),
            valid_matrix[:, index],
            allow_duplicate_times=True,
        )
        signals.append(signal)
        policies[binding.column] = ResamplingPolicy(binding.aggregation)

    trace = canonicalize(
        tuple(signals),
        grid,
        mapping.sample_period,
        policies,
        bin_indices=jnp.asarray(bin_indices),
        time_ns=grid_ns,
    )
    channels = trace.channels
    observed_by_name = _observed_channels(trace)
    masks: dict[str, jnp.ndarray] = {}
    bounds_by_name: dict[str, jnp.ndarray] = {}
    for resolved in resolved_bindings:
        binding = resolved.binding
        values = channels[binding.column] * binding.scale + binding.offset
        channels[binding.column] = values
        observed = observed_by_name[binding.column]
        masks[f"observed:{binding.column}"] = observed
        if resolved.field is None:
            low, high = -jnp.inf, jnp.inf
        else:
            low, high = _field_bounds(resolved.field, binding.element_index)
        bounds_by_name[binding.column] = (~observed) | ((values >= low) & (values <= high))
    converted_arrays = replace(
        trace.arrays,
        controls=_replace_channel_values(trace, channels, SignalRole.CONTROL),
        disturbances=_replace_channel_values(trace, channels, SignalRole.DISTURBANCE),
        measurements=_replace_channel_values(trace, channels, SignalRole.MEASUREMENT),
        actuators=_replace_channel_values(trace, channels, SignalRole.ACTUATOR),
    )
    filled = fill_gaps(replace(trace, arrays=converted_arrays)).channels
    exogenous, sensors, actions = _target_values(resolved_bindings, filled)
    scaled_trace = replace(trace, arrays=converted_arrays)
    masks.update(evaluate_masks(predicates, channels, scaled_trace.modes, masks))
    arrays = replace(
        trace.arrays,
        controls=_replace_channel_values(trace, filled, SignalRole.CONTROL),
        disturbances=_replace_channel_values(trace, filled, SignalRole.DISTURBANCE),
        measurements=_replace_channel_values(trace, filled, SignalRole.MEASUREMENT),
        actuators=_replace_channel_values(trace, filled, SignalRole.ACTUATOR),
        in_bounds=_replace_bounds(trace, bounds_by_name),
        masks=masks,
        exogenous=dict(exogenous),
        sensors=sensors,
        actions=actions,
    )
    return replace(trace, arrays=arrays, time_ns=grid_ns)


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
    expected = tuple(binding.element_index)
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


def _signal_field(spec: ExogenousSpec) -> FieldSpec:
    if spec.shape is None:
        raise ValueError("stream exogenous specs do not have a signal field")
    if spec.low is None or spec.high is None:
        raise ValueError("signal exogenous specs need low and high bounds")
    return FieldSpec(spec.shape, spec.unit or "", spec.low, spec.high)


def _binding_role(binding: _ResolvedBinding) -> SignalRole:
    if binding.category is None:
        return SignalRole.MEASUREMENT
    return {
        "action": SignalRole.ACTUATOR,
        "exogenous": SignalRole.DISTURBANCE,
        "sensor": SignalRole.MEASUREMENT,
    }[binding.category]


def _field_bounds(field: FieldSpec, element_index: tuple[int, ...] | None) -> tuple[float, float]:
    low = jnp.broadcast_to(jnp.asarray(field.low), field.shape).reshape(-1)
    high = jnp.broadcast_to(jnp.asarray(field.high), field.shape).reshape(-1)
    index = 0 if element_index is None else _flat_index(field.shape, element_index)
    return float(low[index]), float(high[index])


def _flat_index(shape: tuple[int, ...], index: tuple[int, ...]) -> int:
    flat = 0
    for size, component in zip(shape, index, strict=True):
        flat = flat * size + component
    return flat


def _observed_channels(trace: UniformTrace) -> dict[str, jnp.ndarray]:
    return {
        column.spec.name: trace.arrays.valid[:, column.offset]
        for column in trace.schema.signals
    }


def _replace_channel_values(
    trace: UniformTrace,
    channels: dict[str, jnp.ndarray],
    role: SignalRole,
) -> jnp.ndarray:
    values = {
        SignalRole.CONTROL: trace.arrays.controls,
        SignalRole.DISTURBANCE: trace.arrays.disturbances,
        SignalRole.MEASUREMENT: trace.arrays.measurements,
        SignalRole.ACTUATOR: trace.arrays.actuators,
    }[role]
    columns = tuple(column for column in trace.schema.signals if column.spec.role is role)
    if not columns:
        return values
    return jnp.stack([channels[column.spec.name] for column in columns], axis=1)


def _replace_bounds(trace: UniformTrace, bounds: dict[str, jnp.ndarray]) -> jnp.ndarray:
    return jnp.stack([bounds[column.spec.name] for column in trace.schema.signals], axis=1)


def _target_values(
    bindings: tuple[_ResolvedBinding, ...],
    channels: dict[str, jnp.ndarray],
) -> tuple[Mapping[str, object], dict[str, jnp.ndarray], dict[str, jnp.ndarray]]:
    collected: dict[str, dict[tuple[int, ...] | None, jnp.ndarray]] = {}
    categories: dict[str, tuple[str, str, str | None, tuple[int, ...]]] = {}
    for resolved in bindings:
        binding = resolved.binding
        if resolved.category is None or resolved.spec_name is None or binding.target is None:
            continue
        field = resolved.field
        if field is None:
            continue
        category = resolved.category
        spec_name = resolved.spec_name
        field_name = resolved.field_name
        key = f"{category}.{spec_name}" + (f".{field_name}" if field_name else "")
        collected.setdefault(key, {})[binding.element_index] = channels[binding.column]
        categories[key] = (category, spec_name, field_name, field.shape)

    def assembled(key: str, shape: tuple[int, ...]) -> jnp.ndarray:
        parts = collected[key]
        if not shape:
            return next(iter(parts.values()))
        flat = [parts[index] for index in _index_tuples(shape)]
        return jnp.stack(flat, axis=1).reshape((flat[0].shape[0], *shape))

    exogenous_signals: dict[str, jnp.ndarray] = {}
    exogenous_streams: dict[str, dict[str, jnp.ndarray]] = {}
    sensors: dict[str, jnp.ndarray] = {}
    actions: dict[str, jnp.ndarray] = {}
    for key, (category, spec_name, field_name, shape) in categories.items():
        value = assembled(key, shape)
        if category == "exogenous":
            if field_name is not None:
                exogenous_streams.setdefault(spec_name, {})[field_name] = value
            else:
                exogenous_signals[spec_name] = value
        elif category == "sensor":
            sensors[spec_name] = value
        else:
            actions[spec_name] = value
    return {**exogenous_signals, **exogenous_streams}, sensors, actions


def _index_tuples(shape: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    if len(shape) == 1:
        return tuple((index,) for index in range(shape[0]))
    indices: list[tuple[int, ...]] = [()]
    for size in shape:
        indices = [prefix + (index,) for prefix in indices for index in range(size)]
    return tuple(indices)


def evaluate_masks(
    predicates: tuple[MaskPredicate, ...],
    channels: Mapping[str, jnp.ndarray],
    modes: Mapping[str, jnp.ndarray],
    source_masks: Mapping[str, jnp.ndarray],
) -> dict[str, jnp.ndarray]:
    """Evaluate named masks from channels, integer modes, and existing masks."""
    masks: dict[str, jnp.ndarray] = {}
    for predicate in predicates:
        if predicate.operation in {"gt", "ge", "lt", "le", "in", "not_in"}:
            if predicate.channel not in channels:
                raise ValueError(f"predicate {predicate.name!r} refers to an unknown channel")
            raw_values = channels[predicate.channel]
            values = raw_values
            if predicate.operation in {"gt", "ge", "lt", "le"}:
                threshold = predicate.threshold
                if threshold is None:
                    raise ValueError(f"mask operation {predicate.operation!r} requires a threshold")
                if predicate.operation == "gt":
                    result = values > threshold
                elif predicate.operation == "ge":
                    result = values >= threshold
                elif predicate.operation == "lt":
                    result = values < threshold
                else:
                    result = values <= threshold
            else:
                values = modes.get(predicate.channel, values)
                result = jnp.isin(values, jnp.asarray(predicate.values))
                if predicate.operation == "not_in":
                    result = ~result
            result = result & jnp.isfinite(raw_values)
            observed = source_masks.get(f"observed:{predicate.channel}")
            if observed is not None:
                result = result & observed
        else:
            operands = [masks.get(name, source_masks.get(name)) for name in predicate.operands]
            if any(operand is None for operand in operands):
                raise ValueError(f"predicate {predicate.name!r} refers to an unknown mask")
            resolved = [operand for operand in operands if operand is not None]
            if predicate.operation == "not":
                result = ~resolved[0]
            elif predicate.operation == "and":
                result = jnp.all(jnp.stack(resolved), axis=0)
            else:
                result = jnp.any(jnp.stack(resolved), axis=0)
        if predicate.name in source_masks or predicate.name in masks:
            raise ValueError(f"predicate name {predicate.name!r} is already in use")
        masks[predicate.name] = jnp.asarray(result, dtype=jnp.bool_)
    return masks
