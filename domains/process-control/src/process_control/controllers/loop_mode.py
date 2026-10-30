"""A control loop's logged mode: which setpoint it follows, or whether its output is held by hand."""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike


@dataclass(frozen=True)
class LoopModeCodes:
    """Mode codes for a loop following a remote setpoint, its local setpoint, or a manual output."""

    remote: int
    local: int
    manual: tuple[int, ...] = ()

    def __post_init__(self):
        codes = (self.remote, self.local, *self.manual)
        if len(set(codes)) != len(codes):
            raise ValueError(f"loop mode codes must be distinct, got {codes}")

    def check(self, modes: ArrayLike):
        known = np.array((self.remote, self.local, *self.manual))
        unknown = np.setdiff1d(np.asarray(modes), known)
        if unknown.size:
            raise ValueError(f"unknown loop mode codes {unknown.tolist()}")

    def setpoint(self, mode: ArrayLike, remote_setpoint: ArrayLike, local_setpoint: ArrayLike):
        """The setpoint in force; a manual loop keeps its local setpoint for the bumpless return."""
        return jnp.where(jnp.asarray(mode) == self.remote, remote_setpoint, local_setpoint)

    def is_manual(self, mode: ArrayLike):
        return jnp.isin(jnp.asarray(mode), jnp.array(self.manual, dtype=jnp.int32))
