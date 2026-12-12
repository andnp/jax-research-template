"""Integration tests for activated-sludge exchange source wiring."""

from dataclasses import replace

import jax.numpy as jnp
from process_control.plants.activated_sludge import BSM1_LAYOUT, activated_sludge_flowsheet
from process_control.units.exchange import OXYGEN_BASIS, DissolvedGasExchange, DissolvedGasExchangeParams
from process_control.units.reactive_cstr import ReactiveCSTR


def test_additional_exchange_is_bound_to_every_reactor():
    """
    The extra exchange reaches every reactor while the default BSM1 keeps its two sources.
    """
    additional = (
        DissolvedGasExchange("O2", OXYGEN_BASIS, lambda temperature: jnp.zeros_like(temperature)),
        DissolvedGasExchangeParams(),
        {"O2": "s_o"},
    )
    layout = replace(BSM1_LAYOUT, additional_exchanges=(additional,))
    default_flowsheet = activated_sludge_flowsheet(BSM1_LAYOUT)
    extended_flowsheet = activated_sludge_flowsheet(layout)

    default_sources = tuple(default_flowsheet.nodes[name].unit for name in BSM1_LAYOUT.reactors)
    extended_sources = tuple(extended_flowsheet.nodes[name].unit for name in BSM1_LAYOUT.reactors)

    assert all(isinstance(unit, ReactiveCSTR) and len(unit.sources) == 2 for unit in default_sources)
    assert all(isinstance(unit, ReactiveCSTR) and len(unit.sources) == 3 for unit in extended_sources)
