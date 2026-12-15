from dataclasses import dataclass, replace

import numpy as np
from process_control.interfaces.asm1_to_asmg1 import asm1_to_asmg1
from process_control.plants.activated_sludge import BSM1_LAYOUT, ActivatedSludgeLayout, AdditionalFeedInlet
from process_control.units.asm1 import ASM1_SCHEMA
from process_control.units.asmg1.biology import asmg1_biology
from process_control.units.asmg1.gas_exchange import asmg1_gas_exchanges
from process_control.units.asmg1.parameters import ASMG1Params
from process_control.units.asmg1.schema import ASMG1_SCHEMA

from process_control_benchmarks.bsm1.model import OPEN_LOOP_REACTORS


@dataclass(frozen=True)
class BSM1AvNInitialState:
    reactors: np.ndarray
    layer_tss: np.ndarray
    settler_components: np.ndarray
    effluent_ammonium: np.ndarray


def avn_layout(biology_params: ASMG1Params | None = None) -> ActivatedSludgeLayout[ASMG1Params]:
    return ActivatedSludgeLayout(
        volumes=BSM1_LAYOUT.volumes,
        biology=asmg1_biology(biology_params),
        aeration=BSM1_LAYOUT.aeration,
        aeration_params=BSM1_LAYOUT.aeration_params,
        context=BSM1_LAYOUT.context,
        projection=BSM1_LAYOUT.projection,
        settler=BSM1_LAYOUT.settler,
        particulates=BSM1_LAYOUT.particulates,
        additional_exchanges=asmg1_gas_exchanges(),
    )


def avn_layout_with_carbon(biology_params: ASMG1Params | None = None) -> ActivatedSludgeLayout[ASMG1Params]:
    return replace(avn_layout(biology_params), additional_inlets=(AdditionalFeedInlet("external_carbon", "reactor_1"),))


def seeded_reactors(params: ASMG1Params | None = None) -> np.ndarray:
    params = ASMG1Params() if params is None else params
    asm1 = np.asarray(OPEN_LOOP_REACTORS, dtype=np.float64)
    asmg1 = asm1_to_asmg1(asm1)
    x_ba = asm1[:, ASM1_SCHEMA.index("x_ba")]
    total_yield = params.y_aob + params.y_nob
    asmg1[:, ASMG1_SCHEMA.index("x_aob")] = x_ba * (params.y_aob / total_yield)
    asmg1[:, ASMG1_SCHEMA.index("x_nob")] = x_ba * (params.y_nob / total_yield)
    return asmg1
