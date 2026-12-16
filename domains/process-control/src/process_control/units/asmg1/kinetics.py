"""ASMG1 kinetics combines Guo (2014), Appendix E rates and Appendix D stoichiometry."""

import jax
import jax.numpy as jnp
from process_control.binding import NamedAccess, Requirement
from process_control.citations import Citation
from process_control.kinetics import ZERO_CELSIUS
from process_control.units.asmg1.aob_denitrification import aob_denitrification_rates
from process_control.units.asmg1.heterotrophs import heterotroph_rates
from process_control.units.asmg1.nitrifiers import nitrifier_rates
from process_control.units.asmg1.parameters import ASMG1Params
from process_control.units.asmg1.schema import ASMG1_SCHEMA
from process_control.units.asmg1.stoichiometry import asmg1_stoichiometry

ASMG1_ACCESS = NamedAccess(
    reads=tuple(Requirement(name, basis) for name, basis in zip(ASMG1_SCHEMA.names, ASMG1_SCHEMA.bases, strict=True)),
    writes=tuple(Requirement(name, basis) for name, basis in zip(ASMG1_SCHEMA.names, ASMG1_SCHEMA.bases, strict=True)),
)


class ASMG1Kinetics:
    """The 15 ASMG1 process rates projected through the Appendix D matrix."""

    @property
    def access(self) -> NamedAccess:
        return ASMG1_ACCESS

    def rates(self, reads: jax.Array, temperature_k: jax.Array, params: ASMG1Params):
        temperature_c = temperature_k - ZERO_CELSIUS
        heterotrophs = heterotroph_rates(reads, temperature_c, params)
        nitrifiers = nitrifier_rates(reads, temperature_c, params)
        denitrification = aob_denitrification_rates(reads, temperature_c, params)
        process_rates_per_day = jnp.concatenate(
            (heterotrophs, nitrifiers[..., :2], denitrification, nitrifiers[..., 2:]), axis=-1
        )
        return (process_rates_per_day / 24.0) @ asmg1_stoichiometry(params)

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Guo', 'Vanrolleghem'),
        year=2014,
        title='Calibration and validation of an activated sludge model for greenhouse gases no. 1 (ASMG1): prediction of temperature-dependent N2O emission dynamics',
        venue='Bioprocess and Biosystems Engineering 37(2), 151–163',
        doi='10.1007/s00449-013-0978-3',
        note='Model kinetics, Appendices D–F',
    ),
)
