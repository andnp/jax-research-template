"""Selection and validation policy for trace-driven replay."""

from dataclasses import dataclass

import jax.numpy as jnp

from process_control.sysid.trace import SignalSpec, UniformTrace


def _names(specs: tuple[SignalSpec, ...]) -> tuple[str, ...]:
    return tuple(spec.name for spec in specs)


def column_indices(specs: tuple[SignalSpec, ...], names: tuple[str, ...]) -> tuple[int, ...]:
    indices = {spec.name: index for index, spec in enumerate(specs)}
    return tuple(indices[name] for name in names)


@dataclass(frozen=True, slots=True)
class ReplayCase:
    """Immutable selection and validation policy for one trace replay."""

    trace: UniformTrace
    start: int = 0
    stop: int | None = None
    warmup_steps: int = 0
    seed: int = 0
    required_controls: tuple[str, ...] | None = None
    required_disturbances: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        stop = self.trace.n_steps if self.stop is None else self.stop
        if self.start < 0 or stop > self.trace.n_steps or self.start >= stop:
            raise ValueError("replay row range must be non-empty and within the trace")
        horizon = stop - self.start
        if self.warmup_steps < 0 or self.warmup_steps >= horizon:
            raise ValueError("warmup_steps must be smaller than the replay horizon")

        control_names = _names(self.trace.schema.controls)
        disturbance_names = _names(self.trace.schema.disturbances)
        required_controls = (
            control_names if self.required_controls is None else self.required_controls
        )
        required_disturbances = (
            disturbance_names
            if self.required_disturbances is None
            else self.required_disturbances
        )
        if not set(required_controls).issubset(control_names):
            raise ValueError("required controls must be declared trace controls")
        if not set(required_disturbances).issubset(disturbance_names):
            raise ValueError("required disturbances must be declared trace disturbances")
        if len(set(required_controls)) != len(required_controls):
            raise ValueError("required controls must be unique")
        if len(set(required_disturbances)) != len(required_disturbances):
            raise ValueError("required disturbances must be unique")
        segment_ids = self.trace.arrays.segment_id[self.start:stop]
        if not bool(jnp.all(segment_ids == segment_ids[0])):
            raise ValueError("replay range must not cross a trace segment boundary")

        rows = slice(self.start, stop)
        control_indices = column_indices(self.trace.schema.controls, tuple(required_controls))
        if control_indices:
            control_valid = self.trace.arrays.valid[rows, jnp.asarray(control_indices)]
            if not bool(jnp.all(control_valid)):
                raise ValueError("replay inputs contain invalid required samples")
        disturbance_indices = column_indices(
            self.trace.schema.disturbances, tuple(required_disturbances)
        )
        if disturbance_indices:
            offset = len(self.trace.schema.controls)
            disturbance_valid = self.trace.arrays.valid[
                rows, jnp.asarray(disturbance_indices) + offset
            ]
            if not bool(jnp.all(disturbance_valid)):
                raise ValueError("replay inputs contain invalid required samples")

        object.__setattr__(self, "stop", stop)
        object.__setattr__(self, "required_controls", tuple(required_controls))
        object.__setattr__(self, "required_disturbances", tuple(required_disturbances))
