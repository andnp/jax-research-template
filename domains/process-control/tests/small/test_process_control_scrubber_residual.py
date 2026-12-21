"""A declared residual on the scrubber sump acts on its liquor, and a zero-weight residual leaves the plant unchanged."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from process_control.fields import Phase
from process_control.streams import Stream
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA
from process_control.units.h2s_scrubber.plant import ScrubberPlantParams, ScrubberPlantUnit, initial_plant_state
from process_control.units.h2s_scrubber.sump import sump_unit
from process_control.units.residual_rate import ResidualRate, ResidualRateParams, zero_residual
from process_control_benchmarks.h2s_scrubber.config import H2SScrubberConfig
from process_control_benchmarks.h2s_scrubber.model import SCRUBBER, build_h2s_scrubber_model

CARBONATE = "total_carbonate"
CARBONATE_RESIDUAL = ResidualRate("carbonate_offset", LIQUID_SCHEMA, ((CARBONATE, 1.0),))
CONFIG = H2SScrubberConfig()


def _plant_params(residuals: tuple[ResidualRateParams, ...]) -> ScrubberPlantParams:
    model = build_h2s_scrubber_model(replace(CONFIG, residuals=(CARBONATE_RESIDUAL,)))
    node = model.default_params().nodes[SCRUBBER]
    assert isinstance(node, ScrubberPlantParams)
    return node._replace(residuals=residuals)


def _derivative(unit: ScrubberPlantUnit, params: ScrubberPlantParams) -> tuple[jax.Array, jax.Array]:
    """Plant state derivative at the nominal start with zero flows and gas, so only the residual acts on the liquor."""
    state = initial_plant_state(
        CONFIG.sump.geometry.volume_m3(CONFIG.sump.nominal_level_m),
        jnp.asarray(CONFIG.sump.initial_temperature_c),
        CONFIG.sulfate_fraction,
        jnp.asarray(CONFIG.sump.initial_free_chlorine_mol_per_m3),
        jnp.asarray(CONFIG.sump.initial_chloride_mol_per_m3),
        jnp.asarray(CONFIG.sump.initial_excess_base_mol_per_m3),
        params.reserve.fraction,
    )
    inputs = {name: jnp.zeros(unit.input_fields[name].shape) for name in unit.input_ports}
    no_flow = Stream(jnp.zeros(()), jnp.zeros(len(LIQUID_SCHEMA.names)), jnp.asarray(298.15), jnp.asarray(101325.0), LIQUID_SCHEMA, Phase.LIQUID)
    outlets = {"overflow": no_flow, "recirculation": no_flow}
    derivative = unit.derivatives(state, {}, inputs, params, outlets)
    return derivative.sump.amount_coordinates, state.sump.volume_m3


def test_zero_weight_residual_leaves_the_plant_derivative_unchanged() -> None:
    """An unfitted residual on the sump contributes exactly nothing to the plant's rates."""
    plain = ScrubberPlantUnit(CONFIG.sulfate_fraction)
    with_residual = ScrubberPlantUnit(CONFIG.sulfate_fraction, (CARBONATE_RESIDUAL,))

    expected, _ = _derivative(plain, _plant_params(()))
    actual, _ = _derivative(with_residual, _plant_params((zero_residual(CARBONATE_RESIDUAL),)))

    assert bool(jnp.all(actual == expected))


def test_intercept_residual_adds_active_volume_times_weight_to_carbonate() -> None:
    """A carbonate residual with intercept w adds active_volume * w to the carbonate amount rate, through the chart."""
    weight = 0.25
    residual = ResidualRateParams(jnp.array([weight]), jnp.zeros(0), jnp.zeros(0))
    unit = ScrubberPlantUnit(CONFIG.sulfate_fraction, (CARBONATE_RESIDUAL,))
    chart = sump_unit(CONFIG.sulfate_fraction)[0].chart

    baseline, volume = _derivative(unit, _plant_params((zero_residual(CARBONATE_RESIDUAL),)))
    shifted, _ = _derivative(unit, _plant_params((residual,)))

    amount_rate = jnp.zeros(len(LIQUID_SCHEMA.names)).at[LIQUID_SCHEMA.index(CARBONATE)].set(volume * weight)
    assert jnp.allclose(shifted - baseline, chart.coordinate_rate(amount_rate), rtol=1e-5, atol=1e-8)


def test_residual_signal_feature_must_be_a_scrubber_input() -> None:
    """A residual may only read signal features that the scrubber declares as inputs."""
    rate = ResidualRate(
        "bad", LIQUID_SCHEMA, ((CARBONATE, 1.0),), signal_features=(("not_a_scrubber_input", "K"),)
    )

    with pytest.raises(ValueError, match="not_a_scrubber_input"):
        ScrubberPlantUnit(CONFIG.sulfate_fraction, (rate,))
