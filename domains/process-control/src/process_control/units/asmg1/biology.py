"""ASMG1 biology bundle follows Guo (2014), Appendices D–F, and the Phase F plant seam."""

from process_control.citations import Citation
from process_control.interfaces.asm1_to_asmg1 import asm1_to_asmg1
from process_control.plants.biology import ActivatedSludgeBiology
from process_control.units.asmg1.composition import asmg1_composition
from process_control.units.asmg1.kinetics import ASMG1Kinetics
from process_control.units.asmg1.parameters import ASMG1Params
from process_control.units.asmg1.schema import ASMG1_SCHEMA


def asmg1_biology(params: ASMG1Params | None = None) -> ActivatedSludgeBiology[ASMG1Params]:
    """Build the model-specific kinetics, quality matrix and BSM1 feed mapping."""
    params = ASMG1Params() if params is None else params
    return ActivatedSludgeBiology(
        schema=ASMG1_SCHEMA,
        kinetics=ASMG1Kinetics(),
        kinetics_params=params,
        composition_matrix=asmg1_composition,
        oxygen_channel="s_o",
        influent_mapping=asm1_to_asmg1,
    )
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Guo', 'Vanrolleghem'),
        year=2014,
        title='Calibration and validation of an activated sludge model for greenhouse gases no. 1 (ASMG1): prediction of temperature-dependent N2O emission dynamics',
        venue='Bioprocess and Biosystems Engineering',
        doi='10.1007/s00449-013-0978-3',
        note='Model provenance for the assembled ASMG1 biology bundle; no local kinetics or parameters are introduced.',
    ),
)
