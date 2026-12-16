"""Typed, array-oriented traces for process-control system identification."""

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from process_control._jax_dataclass import jax_dataclass


class SignalRole(StrEnum):
    """Semantic role of a signal in a closed-loop process."""

    CONTROL = "control"
    DISTURBANCE = "disturbance"
    MEASUREMENT = "measurement"
    ACTUATOR = "actuator"


class SamplingKind(StrEnum):
    """Meaning of a historian measurement row relative to its timestamp."""

    POINT = "point"
    BUCKET = "bucket"


@dataclass(frozen=True, slots=True)
class SignalSpec:
    """Immutable metadata describing one signal."""

    name: str
    role: SignalRole
    unit: str
    target: str | None = None
    mode: bool = False
    sampling_kind: SamplingKind = SamplingKind.POINT

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("signal name must not be empty")
        if not self.unit:
            raise ValueError("signal unit must not be empty")
        if self.target == "":
            raise ValueError("signal target must not be empty")


class TraceSignal(NamedTuple):
    spec: SignalSpec
    offset: int
    role_offset: int


@dataclass(frozen=True, slots=True)
class TraceSchema:
    """Signal metadata grouped by closed-loop process role."""

    controls: tuple[SignalSpec, ...] = ()
    disturbances: tuple[SignalSpec, ...] = ()
    measurements: tuple[SignalSpec, ...] = ()
    actuators: tuple[SignalSpec, ...] = ()

    def __post_init__(self) -> None:
        specs = tuple(column.spec for column in self.signals)
        names = tuple(spec.name for spec in specs)
        if len(set(names)) != len(names):
            raise ValueError("signal names must be unique")
        groups = (
            (self.controls, SignalRole.CONTROL),
            (self.disturbances, SignalRole.DISTURBANCE),
            (self.measurements, SignalRole.MEASUREMENT),
            (self.actuators, SignalRole.ACTUATOR),
        )
        for group, role in groups:
            if any(spec.role is not role for spec in group):
                raise ValueError(f"signal metadata role must be {role.value!r}")

    @property
    def signals(self) -> tuple[TraceSignal, ...]:
        """Return signals in matrix order with global and role-local offsets."""
        groups = (self.controls, self.disturbances, self.measurements, self.actuators)
        columns: list[TraceSignal] = []
        offset = 0
        for group in groups:
            columns.extend(
                TraceSignal(spec, offset + role_offset, role_offset)
                for role_offset, spec in enumerate(group)
            )
            offset += len(group)
        return tuple(columns)

    @property
    def width(self) -> int:
        """Return the total number of signals in the schema."""
        return len(self.signals)


@dataclass(frozen=True, slots=True)
class SignalSeries:
    """One signal sampled at its native, potentially irregular timestamps."""

    time: jax.Array
    values: jax.Array
    spec: SignalSpec
    valid: jax.Array | None = None
    allow_duplicate_times: bool = False

    def __post_init__(self) -> None:
        time = jnp.asarray(self.time)
        values = jnp.asarray(self.values)
        if time.ndim != 1 or values.ndim != 1:
            raise ValueError("signal time and values must be one-dimensional")
        if time.shape != values.shape:
            raise ValueError("signal time and values must have equal lengths")
        if time.shape[0] == 0:
            raise ValueError("signal series must not be empty")
        if not bool(jnp.all(jnp.isfinite(time))):
            raise ValueError("signal timestamps must be finite")
        ordered = jnp.diff(time) >= 0.0 if self.allow_duplicate_times else jnp.diff(time) > 0.0
        if not bool(jnp.all(ordered)):
            qualifier = "nondecreasing" if self.allow_duplicate_times else "strictly increasing"
            raise ValueError(f"signal timestamps must be {qualifier}")
        valid = jnp.isfinite(values) if self.valid is None else jnp.asarray(self.valid)
        if valid.shape != values.shape or valid.dtype != jnp.bool_:
            raise ValueError("signal validity must be a boolean vector matching values")
        object.__setattr__(self, "time", time)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "valid", valid)

    @property
    def validity(self) -> jax.Array:
        """Return the validated boolean mask for this signal."""
        if self.valid is None:
            raise RuntimeError("signal validity was not initialized")
        return self.valid


@jax_dataclass
class UniformTraceArrays:
    """JAX pytree containing only the numeric payload of a uniform trace."""

    time: jax.Array
    controls: jax.Array
    disturbances: jax.Array
    measurements: jax.Array
    actuators: jax.Array
    valid: jax.Array
    source_count: jax.Array
    segment_id: jax.Array
    in_bounds: jax.Array
    masks: dict[str, jax.Array]
    exogenous: dict[str, object]
    sensors: dict[str, jax.Array]
    actions: dict[str, jax.Array]


@dataclass(frozen=True, slots=True)
class UniformTrace:
    """Validated SoA trace on one regular, fixed-step time grid."""

    arrays: UniformTraceArrays
    schema: TraceSchema
    sample_period: float
    time_ns: np.ndarray | None = None

    def __post_init__(self) -> None:
        arrays = self.arrays
        if not math.isfinite(self.sample_period) or self.sample_period <= 0.0:
            raise ValueError("sample_period must be finite and positive")
        if arrays.time.ndim != 1 or arrays.time.shape[0] == 0:
            raise ValueError("uniform trace time must be a non-empty vector")
        if self.time_ns is not None:
            period_ns = round(self.sample_period * 1_000_000_000)
            if (
                len(self.time_ns) != arrays.time.shape[0]
                or self.time_ns.dtype.kind not in "iu"
                or self.sample_period * 1_000_000_000 != period_ns
                or not np.all(np.diff(self.time_ns) == period_ns)
            ):
                raise ValueError("UTC timestamp metadata must match the fixed-step trace")
        if not bool(jnp.all(jnp.isfinite(arrays.time))):
            raise ValueError("uniform trace timestamps must be finite")
        if self.time_ns is None and not bool(
            jnp.all(
                jnp.isclose(
                    jnp.diff(arrays.time),
                    self.sample_period,
                    rtol=0.0,
                    atol=self.sample_period * 1e-9,
                )
            )
        ):
            raise ValueError("uniform trace timestamps must use sample_period spacing")
        steps = arrays.time.shape[0]
        widths = {role: 0 for role in SignalRole}
        for column in self.schema.signals:
            widths[column.spec.role] += 1
        groups = (
            (arrays.controls, widths[SignalRole.CONTROL], "controls"),
            (arrays.disturbances, widths[SignalRole.DISTURBANCE], "disturbances"),
            (arrays.measurements, widths[SignalRole.MEASUREMENT], "measurements"),
            (arrays.actuators, widths[SignalRole.ACTUATOR], "actuators"),
        )
        for values, width, name in groups:
            if values.shape != (steps, width):
                raise ValueError(f"{name} must have shape ({steps}, {width})")
        if arrays.valid.shape != (steps, self.schema.width):
            raise ValueError("valid must have one column per schema signal")
        if arrays.valid.dtype != jnp.bool_:
            raise ValueError("valid must be a boolean matrix")
        if arrays.in_bounds.shape != (steps, self.schema.width):
            raise ValueError("in_bounds must have one column per schema signal")
        if arrays.in_bounds.dtype != jnp.bool_:
            raise ValueError("in_bounds must be a boolean matrix")
        if arrays.source_count.shape != (steps, self.schema.width):
            raise ValueError("source_count must have one column per schema signal")
        if arrays.source_count.dtype.kind not in "iu" or bool(jnp.any(arrays.source_count < 0)):
            raise ValueError("source_count must be a non-negative integer matrix")
        if arrays.segment_id.shape != (steps,) or arrays.segment_id.dtype.kind not in "iu":
            raise ValueError("segment_id must be an integer vector matching time")
        for name, mask in arrays.masks.items():
            if not name or mask.shape != (steps,) or mask.dtype != jnp.bool_:
                raise ValueError("named masks must be non-empty names and boolean row vectors")

    @property
    def time(self) -> jax.Array:
        """Return the uniform time grid."""
        return self.arrays.time

    @property
    def n_steps(self) -> int:
        """Return the number of rows in the trace."""
        return self.arrays.time.shape[0]

    @property
    def jax_payload(self) -> UniformTraceArrays:
        """Return the metadata-free pytree for JAX functions."""
        return self.arrays

    @property
    def channels(self) -> dict[str, jax.Array]:
        """Return time-major signal columns keyed by their declared names."""
        values = jnp.concatenate(
            (
                self.arrays.controls,
                self.arrays.disturbances,
                self.arrays.measurements,
                self.arrays.actuators,
            ),
            axis=1,
        )
        return {
            column.spec.name: values[:, column.offset]
            for column in self.schema.signals
        }

    @property
    def modes(self) -> dict[str, jax.Array]:
        """Return declared mode channels as integer arrays, using zero for gaps."""
        channels = self.channels
        return {
            column.spec.name: jnp.where(
                jnp.isfinite(channels[column.spec.name]), jnp.rint(channels[column.spec.name]), 0
            ).astype(jnp.int32)
            for column in self.schema.signals
            if column.spec.mode
        }
