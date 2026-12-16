"""ASMG1 gas exchange uses Sander Henry rows, measured diffusivities and Foley's floor.

Dry-air N₂ is 0.780848 (Picard et al. 2008, via NIST); N₂O is 339.1 ppb from
the Japan Meteorological Agency's "Nitrous Oxide (N₂O)" page, Global average
section (WDCGG global mean annual mole fraction for 2025, accessed 2026-12-02):
https://www.data.jma.go.jp/ghg/kanshi/ghgp/n2o_e.html. NO back-pressure is set
to zero as a trace-gas stripping boundary. Foley et al. (2010), p. 837, supplies
the quiescent range.
"""

from collections.abc import Callable

import jax
from process_control.chemistry.constants.sander_2011 import NO_HENRY
from process_control.chemistry.constants.sander_2023 import HENRY_RECORDS
from process_control.chemistry.solubility import henry_hcp
from process_control.chemistry.species import HenrySolubility
from process_control.components import ComponentBasis, Quantity
from process_control.gas_transfer.diffusivity_ferrell_himmelblau_1967 import (
    N2_DIFFUSIVITY_M2_PER_S_AT_25_C,
    O2_DIFFUSIVITY_M2_PER_S_AT_25_C,
)
from process_control.gas_transfer.diffusivity_foley_2010 import (
    N2O_DIFFUSIVITY_M2_PER_S_AT_20_C,
    O2_DIFFUSIVITY_M2_PER_S_AT_20_C,
)
from process_control.gas_transfer.diffusivity_zacharia_deen_2005 import NO_DIFFUSIVITY_M2_PER_S_AT_25_C
from process_control.kinetics import ZERO_CELSIUS
from process_control.units.bsm1_oxygen import BSM1_PRESSURE_PA
from process_control.units.exchange import DissolvedGasExchange, DissolvedGasExchangeParams

_NITROGEN_BASIS = ComponentBasis("g/m3", Quantity.ELEMENT, "N")
_HENRY = {record.species: record for record in (*HENRY_RECORDS, NO_HENRY)}
_N2_DRY_AIR_MOLE_FRACTION = 0.780848
_N2O_DRY_AIR_MOLE_FRACTION = 339.1e-9


def _nitrogen_saturation(record: HenrySolubility, mole_fraction: float, nitrogen_atoms: int) -> Callable[[jax.Array], jax.Array]:
    def saturation(temperature_c: jax.Array):
        equilibrium = henry_hcp(record, temperature_c + ZERO_CELSIUS)
        return equilibrium.value * BSM1_PRESSURE_PA * mole_fraction * (14.0 * nitrogen_atoms)

    return saturation


def asmg1_gas_exchanges(rest_kla_per_day: float = 3.5):
    """Return N₂O, NO and N₂ exchanges with a configurable rest-period floor in d⁻¹."""
    rest_kla_per_hour = rest_kla_per_day / 24.0
    common = DissolvedGasExchangeParams()
    return (
        (
            DissolvedGasExchange(
                "N2O",
                _NITROGEN_BASIS,
                _nitrogen_saturation(_HENRY["N2O"], _N2O_DRY_AIR_MOLE_FRACTION, 2),
                (N2O_DIFFUSIVITY_M2_PER_S_AT_20_C / O2_DIFFUSIVITY_M2_PER_S_AT_20_C) ** 0.5,
                rest_kla_per_hour,
            ),
            common,
            {"N2O": "s_n2o"},
        ),
        (
            DissolvedGasExchange(
                "NO",
                _NITROGEN_BASIS,
                _nitrogen_saturation(_HENRY["NO"], 0.0, 1),
                (NO_DIFFUSIVITY_M2_PER_S_AT_25_C / O2_DIFFUSIVITY_M2_PER_S_AT_25_C) ** 0.5,
                rest_kla_per_hour,
            ),
            common,
            {"NO": "s_no"},
        ),
        (
            DissolvedGasExchange(
                "N2",
                _NITROGEN_BASIS,
                _nitrogen_saturation(_HENRY["N2"], _N2_DRY_AIR_MOLE_FRACTION, 2),
                (N2_DIFFUSIVITY_M2_PER_S_AT_25_C / O2_DIFFUSIVITY_M2_PER_S_AT_25_C) ** 0.5,
                rest_kla_per_hour,
            ),
            common,
            {"N2": "s_n2"},
        ),
    )

CITATION_EXCEPTION = "No verified published source covers every equation and parameter in this module."
