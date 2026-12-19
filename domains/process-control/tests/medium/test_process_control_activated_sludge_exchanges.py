"""Integration tests for activated-sludge exchange source wiring."""

from dataclasses import replace

import jax.numpy as jnp
from process_control.authoring import Exogenous
from process_control.plants.activated_sludge import BSM1_LAYOUT, ActivatedSludgeInputs, ActivatedSludgeLayout, activated_sludge_train
from process_control.units.exchange import OXYGEN_BASIS, DissolvedGasExchange, DissolvedGasExchangeParams
from process_control.units.reactive_cstr import ReactiveCSTR


def _reactor_units(layout: ActivatedSludgeLayout) -> tuple[object, ...]:
    kla = tuple(Exogenous(f"kla_{index}", "h-1", 0.0, 1e6) for index in range(1, len(layout.reactors) + 1))
    flow = Exogenous("flow", "m3/h", 0.0, 1e6)
    inputs = ActivatedSludgeInputs(kla, flow, flow, flow, Exogenous("temperature", "degC", 0.0, 35.0), Exogenous("temperature_k", "K", 273.15, 323.15))
    units = {item.name: item.unit for item in activated_sludge_train(layout, inputs).equipment}
    return tuple(units[name] for name in layout.reactors)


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
    default_sources = _reactor_units(BSM1_LAYOUT)
    extended_sources = _reactor_units(layout)

    assert all(isinstance(unit, ReactiveCSTR) and len(unit.sources) == 2 for unit in default_sources)
    assert all(isinstance(unit, ReactiveCSTR) and len(unit.sources) == 3 for unit in extended_sources)
