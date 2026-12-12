"""Tests for the BSM1 ASM1 to ASMG1 component mapping."""

import numpy as np
from process_control.interfaces.asm1_to_asmg1 import INFLUENT_N2_MG_N_PER_L, asm1_to_asmg1
from process_control.units.asm1 import ASM1_SCHEMA
from process_control.units.asmg1.schema import ASMG1_SCHEMA


def test_bsm1_components_map_to_the_asmg1_schema():
    """
    Guo (2014), Fig. 4.10, p. 114, supplies S_N2 and the nitrogen-state mapping.
    """
    source = np.arange(1.0, len(ASM1_SCHEMA.names) + 1.0)

    mapped = asm1_to_asmg1(source)

    assert mapped.shape == (len(ASMG1_SCHEMA.names),)
    for source_name, target_name in (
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
    ):
        assert mapped[ASMG1_SCHEMA.index(target_name)] == source[ASM1_SCHEMA.index(source_name)]
    assert mapped[ASMG1_SCHEMA.index("s_n2")] == INFLUENT_N2_MG_N_PER_L == 13.32
    assert mapped[ASMG1_SCHEMA.index("s_no2")] == 0.0
    assert mapped[ASMG1_SCHEMA.index("s_no")] == 0.0
    assert mapped[ASMG1_SCHEMA.index("s_n2o")] == 0.0
    assert mapped[ASMG1_SCHEMA.index("x_aob")] == 0.0
    assert mapped[ASMG1_SCHEMA.index("x_nob")] == 0.0
