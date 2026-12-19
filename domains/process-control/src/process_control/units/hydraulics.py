"""Level geometry and a finite sharp-crested rectangular weir.

A positive head stores liquid above the crest; the crest is not a maximum volume. Geometry and
discharge calibration are installation specific and have no defaults here. The simplified law omits
the head and approach corrections of standard practice; see the USBR Water Measurement Manual,
rectangular weirs: https://www.usbr.gov/tsc/techreferences/mands/wmm/chap07_06.html

Every quantity here is SI: metres, cubic metres and cubic metres per second. Callers convert to the
kernel's rate convention where the flow enters the model.
"""

import math
from typing import Protocol

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.citations import Citation

GRAVITY_M_PER_S2 = 9.80665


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

    def flow_m3_per_s(self, level_m: jax.Array) -> jax.Array:
        """Discharge (m³/s) at liquid level (m) above the datum: Q = (2/3) C_d b_w sqrt(2 g) max(h - h_c, 0)^(3/2)."""
        head = jnp.maximum(level_m - self.crest_m, 0.0)
        return (2.0 / 3.0) * self.discharge_coefficient * self.width_m * math.sqrt(2.0 * GRAVITY_M_PER_S2) * head**1.5


def weir_overflow_m3_per_s(volume_m3: jax.Array, geometry: LevelGeometry, weir: RectangularWeir) -> jax.Array:
    """Overflow (m³/s) of a stored volume (m³) over a weir."""
    return weir.flow_m3_per_s(geometry.level_m(volume_m3))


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


def throttled_flow(
    coefficient: jax.Array | float,
    opening: jax.Array | float,
    rated_flow_m3_per_s: jax.Array | float,
    head_m: jax.Array,
    reference_head_m: jax.Array | float,
) -> jax.Array:
    """Discharge (m³/s) through a linear-characteristic throttle under head h (m), limited to the rated flow.

    Q = Q_r min(k x sqrt(h / h_r), 1), zero for a non-positive opening x or head: the incompressible
    liquid sizing equation Q ∝ C sqrt(Δp) with Δp = ρ g h and a linear inherent characteristic C ∝ x.
    The dimensionless k is the fraction of the rated flow Q_r passed at unit opening and reference head h_r.
    The square root is taken at a safe head without head, so value and gradients stay finite.
    """
    head = jnp.maximum(head_m, 0.0)
    wet = head > 0.0
    root = jnp.where(wet, jnp.sqrt(jnp.where(wet, head, 1.0) / reference_head_m), 0.0)
    return rated_flow_m3_per_s * jnp.clip(coefficient * opening * root, 0.0, 1.0)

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
    Citation(
        authors=('International Electrotechnical Commission',),
        year=2011,
        title='Industrial-process control valves - Part 2-1: Flow capacity - Sizing equations for fluid flow under installed conditions',
        venue='IEC 60534-2-1:2011; incompressible turbulent flow, Q = N1 C sqrt(dp / (rho / rho0))',
        note='Linear inherent characteristic per IEC 60534-2-4; the rated-flow limit is a modelling rule, not from the standard.',
    ),
)
