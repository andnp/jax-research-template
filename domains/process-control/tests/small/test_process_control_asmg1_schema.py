from process_control.components import ComponentBasis, Quantity
from process_control.units.asmg1.schema import ASMG1_SCHEMA


def test_schema_uses_guo_appendix_state_order():
    """
    Guo (2014), Appendices D and F, pp. 185–191, define these 18 component columns.
    """
    assert ASMG1_SCHEMA.names == (
        "s_o",
        "s_s",
        "s_i",
        "s_nh4",
        "s_no3",
        "s_no2",
        "s_no",
        "s_n2o",
        "s_n2",
        "s_nd",
        "s_alk",
        "x_i",
        "x_s",
        "x_h",
        "x_aob",
        "x_nob",
        "x_p",
        "x_nd",
    )
    assert len(ASMG1_SCHEMA.names) == 18


def test_schema_bases_match_asmg1_component_units():
    """
    Guo (2014), Appendices D and F, pp. 185–191, distinguish oxygen, COD, nitrogen and alkalinity bases.
    """
    bases = dict(zip(ASMG1_SCHEMA.names, ASMG1_SCHEMA.bases, strict=True))

    assert bases["s_o"] == ComponentBasis("g/m3", Quantity.SPECIES, "O2")
    assert bases["x_h"] == ComponentBasis("g/m3", Quantity.COD, "COD")
    assert bases["s_n2"] == ComponentBasis("g/m3", Quantity.ELEMENT, "N")
    assert bases["s_alk"] == ComponentBasis("mol/m3", Quantity.EQUIVALENT, "HCO3-")
