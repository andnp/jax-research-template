"""Source and unit checks for ASMG1 nitrogen gas exchange."""

import math

import jax
import jax.numpy as jnp
from process_control.gas_transfer.diffusivity_ferrell_himmelblau_1967 import (
    N2_DIFFUSIVITY_M2_PER_S_AT_25_C,
    O2_DIFFUSIVITY_M2_PER_S_AT_25_C,
)
from process_control.gas_transfer.diffusivity_foley_2010 import (
    N2O_DIFFUSIVITY_M2_PER_S_AT_20_C,
    O2_DIFFUSIVITY_M2_PER_S_AT_20_C,
)
from process_control.gas_transfer.diffusivity_zacharia_deen_2005 import NO_DIFFUSIVITY_M2_PER_S_AT_25_C
from process_control.units.asmg1.gas_exchange import asmg1_gas_exchanges
from process_control.units.bsm1_oxygen import BSM1_PRESSURE_PA


def test_asmg1_gas_exchange_uses_measured_ratios_and_rest_floor():
    """
    Foley (2010), pp. 837–838; Sander 2023 v5 CASRN 10024-97-2/7727-37-9; Sander et al. (2011) JPL NO row; Ferrell Table II p. 112; Zacharia & Deen p. 214.
    """
    exchanges = asmg1_gas_exchanges()
    n2o, no, n2 = exchanges

    assert [exchange[0].gas for exchange in exchanges] == ["N2O", "NO", "N2"]
    assert [exchange[2] for exchange in exchanges] == [{"N2O": "s_n2o"}, {"NO": "s_no"}, {"N2": "s_n2"}]
    assert n2o[0].kla_ratio == (N2O_DIFFUSIVITY_M2_PER_S_AT_20_C / O2_DIFFUSIVITY_M2_PER_S_AT_20_C) ** 0.5
    assert no[0].kla_ratio == (NO_DIFFUSIVITY_M2_PER_S_AT_25_C / O2_DIFFUSIVITY_M2_PER_S_AT_25_C) ** 0.5
    assert n2[0].kla_ratio == (N2_DIFFUSIVITY_M2_PER_S_AT_25_C / O2_DIFFUSIVITY_M2_PER_S_AT_25_C) ** 0.5
    assert all(exchange[0].kla_minimum == 3.5 / 24.0 for exchange in exchanges)
    assert all(jnp.isfinite(exchange[0].saturation(jnp.array(15.0))) for exchange in exchanges)
    assert asmg1_gas_exchanges(rest_kla_per_day=0.0)[0][0].kla_minimum == 0.0


def test_n2_saturation_matches_sander_henry_row():
    """
    Sander 2023 v5, CASRN 7727-37-9, gives Hcp_ref=6.4e-6 and B=1300 K at 298.15 K.
    """
    n2 = asmg1_gas_exchanges()[2][0]
    hcp = 6.4e-6 * math.exp(1300.0 * (1.0 / 288.15 - 1.0 / 298.15))
    expected = hcp * BSM1_PRESSURE_PA * 0.780848 * 28.0

    with jax.enable_x64(True):
        actual = n2.saturation(jnp.array(15.0))
        assert jnp.isclose(actual, expected, rtol=1e-6)
