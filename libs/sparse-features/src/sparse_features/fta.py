"""Fuzzy tiling activation (Pan, Banman & White, 2021) with offset tilings, as active bins.

Each entry of z in [-1, 1] is binned by `tilings` tilings of `bins` bins of width delta = 2 / bins,
tiling t shifted left by t * delta / tilings. Bin j of tiling t covers [c, c + delta) with
c = -1 - t * delta / tilings + j * delta, for j in 0..bins, so every tiling covers [-1, 1].

A bin's value is 1 - d when z is a distance d < eta from it, and 0 otherwise, with
eta = fuzziness * delta (the cliff). The ramp shape is 1 - d / eta over the same support, continuous at eta.
The hat shape is the ramp measured from the bin's centre, so it peaks mid-bin.
With fuzziness 0 the tiling is crisp: 1 for z's own bin and 0 for the rest, whatever the shape.
The test is strict, so z excites exactly the 2r + 1 bins around its own,
r = ceil(fuzziness), or ceil(fuzziness - 0.5) for a hat, whose distances are measured from bin centres.
The layer can be read by gathering those bins instead of all of them.
"""

import math
from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp

Membership = Literal['cliff', 'ramp', 'hat']


@dataclass(frozen=True)
class FuzzyTiling:
    bins: int
    tilings: int = 1
    fuzziness: float = 1.0
    membership: Membership = 'cliff'

    @property
    def delta(self):
        return 2.0 / self.bins

    @property
    def centred(self):
        return self.membership == 'hat' and self.fuzziness > 0

    @property
    def reach(self):
        return math.ceil(self.fuzziness - 0.5) if self.centred else math.ceil(self.fuzziness)

    @property
    def window(self):
        return 2 * self.reach + 1

    def _offsets(self, shift: jax.Array | None):
        if shift is None:
            return jnp.arange(self.tilings) * self.delta / self.tilings
        return shift * self.delta

    def lowers(self, shift: jax.Array | None = None):
        offsets = self._offsets(shift)[:, None]
        return -1.0 - offsets + jnp.arange(self.bins + 1) * self.delta

    def value(self, distance: jax.Array):
        if self.fuzziness == 0:
            return jnp.where(distance == 0.0, 1.0, 0.0)
        eta = self.fuzziness * self.delta
        if self.membership in ('ramp', 'hat'):
            return jnp.where(distance < eta, 1.0 - distance / eta, 0.0)
        return jnp.where(distance < eta, 1.0 - distance, 0.0)

    def active(self, z: jax.Array, shift: jax.Array | None = None):
        """Bin indices and values of the bins z excites: each of shape z.shape + (tilings, window)."""
        offsets = self._offsets(shift)[:, None]
        position = (z[..., None, None] + 1.0 + offsets) / self.delta
        own = jnp.floor(jax.lax.stop_gradient(position)).astype(jnp.int32)
        step = jnp.arange(self.window) - self.reach
        index = own + step

        # Distances from the same fractional position that chose the window, so the two always agree.
        within = position - own
        if self.centred:
            distance = self.delta * jnp.abs(within - step - 0.5)
        else:
            distance = self.delta * (jax.nn.relu(step - within) + jax.nn.relu(within - step - 1))
        inside = (index >= 0) & (index <= self.bins)
        return jnp.clip(index, 0, self.bins), jnp.where(inside, self.value(distance), 0.0)

    def rows(self, z: jax.Array):
        """Active bins as rows of one table, every unit's tilings stacked, flattened per point.

        z has shape (..., units); the table has units · tilings · (bins + 1) rows.
        """
        index, values = self.active(z)
        first = (jnp.arange(z.shape[-1])[:, None] * self.tilings + jnp.arange(self.tilings)) * (self.bins + 1)
        return (index + first[..., None]).reshape(*z.shape[:-1], -1), values.reshape(*z.shape[:-1], -1)

    def windows(self, z: jax.Array):
        offsets = jnp.arange(self.tilings) * self.delta / self.tilings
        position = (z[..., None] + 1.0 + offsets) / self.delta
        own = jnp.floor(jax.lax.stop_gradient(position)).astype(jnp.int32)
        # Clipping a window into its tiling drops only unexcited bins.
        first = jnp.clip(own - self.reach, 0, self.bins + 1 - self.window)

        index = first[..., None] + jnp.arange(self.window)
        lower = -1.0 - offsets[:, None] + index * self.delta
        point = z[..., None, None]
        if self.centred:
            distance = jnp.abs(point - lower - self.delta / 2)
        else:
            distance = jax.nn.relu(lower - point) + jax.nn.relu(point - self.delta - lower)
        values = self.value(distance)
        flat = first.shape[:-2] + (-1,)
        return first.reshape(flat), values.reshape(flat + (self.window,))

    def dense(self, z: jax.Array, shift: jax.Array | None = None):
        """Every bin's value, from the definition: shape z.shape + (tilings, bins + 1)."""
        lowers = self.lowers(shift)
        z = z[..., None, None]
        if self.centred:
            return self.value(jnp.abs(z - lowers - self.delta / 2))
        return self.value(jax.nn.relu(lowers - z) + jax.nn.relu(z - self.delta - lowers))


@dataclass(frozen=True)
class FuzzyBoxes:
    """Units grouped into tuples of `members`; each tuple's feature is the product of its members' fuzzy bins."""

    tiling: FuzzyTiling
    members: int = 1

    @property
    def cells(self):
        return (self.tiling.bins + 1) ** self.members

    def shifts(self):
        """Row j is member j's fractional tiling shifts, asymmetric as in the tile coder."""
        member = jnp.arange(self.members)[:, None]
        tiling = jnp.arange(self.tiling.tilings)[None, :]
        return ((tiling * (2 * member + 1)) % self.tiling.tilings) / self.tiling.tilings

    def _grouped(self, z: jax.Array):
        if z.shape[-1] % self.members:
            raise ValueError(f'{z.shape[-1]} units do not split into tuples of {self.members}')
        return z.reshape(*z.shape[:-1], z.shape[-1] // self.members, self.members)

    def rows(self, z: jax.Array):
        """Active cells as rows of one table: shape (..., groups · tilings · cells) for both rows and values."""
        grouped = self._grouped(z)
        shifts = self.shifts()
        # Member 0's asymmetric shift is the default one, taken by the same arithmetic as the slabs.
        index, values = self.tiling.active(grouped[..., 0])
        for j in range(1, self.members):
            member_index, member_values = self.tiling.active(grouped[..., j], shift=shifts[j])
            index = (member_index[..., :, None] * (self.tiling.bins + 1) ** j + index[..., None, :]).reshape(
                *member_index.shape[:-1], -1
            )
            values = (member_values[..., :, None] * values[..., None, :]).reshape(*member_values.shape[:-1], -1)

        groups, tilings = grouped.shape[-2], self.tiling.tilings
        first = (jnp.arange(groups)[:, None] * tilings + jnp.arange(tilings)) * self.cells
        return (index + first[..., None]).reshape(*z.shape[:-1], -1), values.reshape(*z.shape[:-1], -1)

    def dense(self, z: jax.Array):
        """Every cell's value, the product of the members' dense bins: shape (..., groups · tilings · cells)."""
        grouped = self._grouped(z)
        shifts = self.shifts()
        out = self.tiling.dense(grouped[..., 0])
        for j in range(1, self.members):
            member = self.tiling.dense(grouped[..., j], shift=shifts[j])
            out = (member[..., :, None] * out[..., None, :]).reshape(*member.shape[:-1], -1)
        return out.reshape(*z.shape[:-1], -1)
