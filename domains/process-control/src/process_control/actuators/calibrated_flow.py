from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike


class FlowActuatorDelivery(NamedTuple):
    command: jax.Array
    realized_command: jax.Array
    flow: jax.Array


@dataclass(frozen=True)
class CalibratedFlowActuator:
    """Map named actuator commands through per-device flow calibration curves."""

    names: tuple[str, ...]
    command_knots: jax.Array
    flow_knots: jax.Array
    min_command: jax.Array
    max_command: jax.Array
    command_unit: str
    flow_unit: str

    def __post_init__(self):
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"device names must be unique: {self.names}")
        if self.command_knots.ndim != 2 or self.command_knots.shape[0] != len(self.names):
            raise ValueError("command knots must have one row per device")
        if self.flow_knots.shape != self.command_knots.shape or self.command_knots.shape[1] < 2:
            raise ValueError("flow knots must match command knots with at least two points")
        if self.min_command.shape != (len(self.names),) or self.max_command.shape != (len(self.names),):
            raise ValueError("command limits must have one value per device")

    def device_index(self, name: str):
        return self.names.index(name)

    def deliver(self, command: ArrayLike, device: ArrayLike, permitted: ArrayLike = True):
        """Limit and gate a command, then interpolate its calibrated flow."""
        requested = jnp.asarray(command)
        index = jnp.asarray(device, dtype=int)
        bounded = jnp.clip(requested, self.min_command[index], self.max_command[index])
        running = jnp.asarray(permitted) & (requested > 0.0)
        realized = jnp.where(running, bounded, 0.0)
        interpolated = jnp.interp(realized, self.command_knots[index], self.flow_knots[index])
        flow = jnp.where(running, interpolated, 0.0)
        return FlowActuatorDelivery(requested, realized, flow)


jax.tree_util.register_dataclass(
    CalibratedFlowActuator,
    data_fields=["command_knots", "flow_knots", "min_command", "max_command"],
    meta_fields=["names", "command_unit", "flow_unit"],
)
