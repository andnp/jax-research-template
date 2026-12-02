"""Map BSM1 ASM1 components to ASMG1, including saturated S_N2 from Guo (2014), Fig. 4.10, p. 114."""

import numpy as np
from process_control.units.asm1 import ASM1_SCHEMA
from process_control.units.asmg1.schema import ASMG1_SCHEMA

INFLUENT_N2_MG_N_PER_L = 13.32


def asm1_to_asmg1(components: np.ndarray) -> np.ndarray:
    """Map a 13-component ASM1 vector into ASMG1's 18-component order."""
    result = np.zeros((*components.shape[:-1], len(ASMG1_SCHEMA.names)), dtype=components.dtype)
    mapping = (
        ("s_i", "s_i"),
        ("s_s", "s_s"),
        ("x_i", "x_i"),
        ("x_s", "x_s"),
        ("x_bh", "x_h"),
        ("x_p", "x_p"),
        ("s_o", "s_o"),
        ("s_no", "s_no3"),
        ("s_nh", "s_nh4"),
        ("s_nd", "s_nd"),
        ("x_nd", "x_nd"),
        ("s_alk", "s_alk"),
    )
    for source, target in mapping:
        result[..., ASMG1_SCHEMA.index(target)] = components[..., ASM1_SCHEMA.index(source)]
    result[..., ASMG1_SCHEMA.index("s_n2")] = INFLUENT_N2_MG_N_PER_L
    return result
