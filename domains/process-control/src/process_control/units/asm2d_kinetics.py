"""ASM2d reaction kinetics as a shared reactive-CSTR source."""

from __future__ import annotations

from typing import override

import jax

from process_control.binding import NamedAccess, Requirement
from process_control.citations import Citation
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.kinetics import KineticsModel
from process_control.units.asm1 import ASM1_SCHEMA
from process_control.units.asm2d import ASM2dParams

ASM2D_SCHEMA = ComponentSchema(
    names=(*ASM1_SCHEMA.names, "s_po4", "x_pao", "x_pha", "x_pp"),
    particulate=(*ASM1_SCHEMA.particulate, False, True, True, True),
    tss_factor=(*ASM1_SCHEMA.tss_factor, 0.0, 0.75, 0.75, 0.75),
    bases=(
        *ASM1_SCHEMA.bases,
        ComponentBasis("g/m3", Quantity.ELEMENT, "P"),
        ComponentBasis("g/m3", Quantity.COD, "COD"),
        ComponentBasis("g/m3", Quantity.COD, "COD"),
        ComponentBasis("g/m3", Quantity.ELEMENT, "P"),
    ),
)
_ALL_CHANNELS = tuple(Requirement(name, basis) for name, basis in zip(ASM2D_SCHEMA.names, ASM2D_SCHEMA.bases, strict=True))
ASM2D_ACCESS = NamedAccess(reads=_ALL_CHANNELS, writes=_ALL_CHANNELS)


class ASM2dKinetics(KineticsModel[ASM2dParams]):
    @property
    @override
    def access(self) -> NamedAccess:
        return ASM2D_ACCESS

    @override
    def rates(self, reads: jax.Array, temperature_k: jax.Array, params: ASM2dParams) -> jax.Array:
        from process_control.units.asm2d import reactions_asm2d

        del temperature_k
        return reactions_asm2d(reads, params)

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('M. Henze', 'W. Gujer', 'T. Mino', 'T. Matsuo', 'M. C. Wentzel', 'G. R. Marais', 'M. C. M. van Loosdrecht'),
        year=1999,
        title='Activated sludge model No.2D, ASM2D',
        venue='Water Science and Technology 39(1), 165–182',
        doi='10.2166/wst.1999.0036',
    ),
)
