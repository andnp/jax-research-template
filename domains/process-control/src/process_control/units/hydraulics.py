"""Level geometry and a finite sharp-crested rectangular weir.

A positive head stores liquid above the crest; the crest is not a maximum volume. Geometry and
discharge calibration are installation specific and have no defaults here. The simplified law omits
the head and approach corrections of standard practice; see the USBR Water Measurement Manual,
rectangular weirs: https://www.usbr.gov/tsc/techreferences/mands/wmm/chap07_06.html
"""

import math
from typing import Protocol

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.citations import Citation

GRAVITY_M_PER_S2 = 9.80665
SECONDS_PER_HOUR = 3600.0


class LevelGeometry(Protocol):
    """Liquid level above the datum (m) as a function of stored volume (m³), and its inverse."""

    def level_m(self, volume_m3: jax.Array) -> jax.Array: ...

    def volume_m3(self, level_m: jax.Array | float) -> jax.Array: ...


@jax_dataclass
class PrismaticGeometry:
    """Constant plan area (m²), so level is volume over area."""

    area_m2: jax.Array | float

    def level_m(self, volume_m3: jax.Array) -> jax.Array:
        return volume_m3 / self.area_m2

    def volume_m3(self, level_m: jax.Array | float) -> jax.Array:
        return jnp.asarray(level_m) * self.area_m2


@jax_dataclass
class RectangularWeir:
    """Crest height above the level datum (m), crest width (m) and discharge coefficient."""

    crest_m: jax.Array | float
    width_m: jax.Array | float
    discharge_coefficient: jax.Array | float

    def flow_m3_per_h(self, level_m: jax.Array) -> jax.Array:
        """Q = 3600 (2/3) C_d b_w sqrt(2 g) max(h - h_c, 0)^(3/2), with metres and seconds inside the law."""
        head = jnp.maximum(level_m - self.crest_m, 0.0)
        per_second = (2.0 / 3.0) * self.discharge_coefficient * self.width_m * math.sqrt(2.0 * GRAVITY_M_PER_S2) * head**1.5
        return SECONDS_PER_HOUR * per_second


def weir_overflow_m3_per_h(volume_m3: jax.Array, geometry: LevelGeometry, weir: RectangularWeir) -> jax.Array:
    """Overflow of a stored volume over a weir, in m³/h."""
    return weir.flow_m3_per_h(geometry.level_m(volume_m3))


def orifice_flow(cd: jax.Array | float, diameter_m: jax.Array | float, head_m: jax.Array) -> jax.Array:
    """Discharge (m³/s) of a sharp-edged circular orifice under head h (m) above it, zero without head.

    Q = C_d (π d²/4) sqrt(2 g h) for h > 0 (Torricelli efflux), with C_d dimensionless and d (m) the orifice
    diameter. The exact law has dQ/dh diverging as h → 0+; at h <= 0 the square root is taken at a safe head,
    so the value and its gradients are exactly zero there rather than NaN.
    """
    head = jnp.maximum(head_m, 0.0)
    wet = head > 0.0
    safe_head = jnp.where(wet, head, 1.0)
    area_m2 = math.pi * diameter_m**2 / 4.0
    per_second = cd * area_m2 * jnp.sqrt(2.0 * GRAVITY_M_PER_S2 * safe_head)
    return jnp.where(wet, per_second, 0.0)

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('U.S. Bureau of Reclamation',),
        year=2001,
        title='Water Measurement Manual: Rectangular weirs',
        venue='Water Measurement Manual, Chapter 7, Section 6',
        url='https://www.usbr.gov/tsc/techreferences/mands/wmm/chap07_06.html',
    ),
    Citation(
        authors=('Munson, B. R.', 'Young, D. F.', 'Okiishi, T. H.'),
        year=None,
        title='Fundamentals of Fluid Mechanics',
        venue='Wiley; Torricelli efflux from a sharp-edged orifice',
        note='Edition and section not verified; confirm before release.',
    ),
)
