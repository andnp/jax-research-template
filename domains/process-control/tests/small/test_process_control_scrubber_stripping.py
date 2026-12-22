"""A held stripping load cannot take more carbonate or sulfide than the sump holds."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from process_control.fields import Phase
from process_control.streams import Stream
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA
from process_control.units.h2s_scrubber.plant import (
    STEP_COLUMN,
    STEP_HOURS,
    ScrubberPlantParams,
    ScrubberPlantUnit,
    initial_plant_state,
)
from process_control.units.h2s_scrubber.sump import absorbed_load, available_load, sump_concentrations, sump_unit
from process_control.units.residual_rate import ResidualRate, ResidualRateParams
from process_control_benchmarks.h2s_scrubber.config import H2SScrubberConfig
from process_control_benchmarks.h2s_scrubber.model import SCRUBBER, build_h2s_scrubber_model

CONFIG = H2SScrubberConfig()
CARBONATE = LIQUID_SCHEMA.index("total_carbonate")
SULFIDE = LIQUID_SCHEMA.index("total_sulfide")
THIOSULFATE = LIQUID_SCHEMA.index("thiosulfate")
STEP_H = 1.0 / 12.0
SUBSTEPS = 16
VOLUME_M3 = 2.0


def _load(channel: int, stripped_mol_per_m3: float) -> jax.Array:
    """Every channel loaded at 1 mol/h, but one stripped by the given concentration over one step."""
    return jnp.ones(len(LIQUID_SCHEMA.names)).at[channel].set(-stripped_mol_per_m3 * VOLUME_M3 / STEP_H)


def _tapered(load: jax.Array, channel: int, concentration: float) -> jax.Array:
    liquor = jnp.zeros(len(LIQUID_SCHEMA.names)).at[channel].set(concentration)
    return available_load(load, liquor, jnp.asarray(VOLUME_M3), jnp.asarray(STEP_H))


STRIPPED_CHANNELS = pytest.mark.parametrize("channel", [CARBONATE, SULFIDE], ids=["carbonate", "sulfide"])


@STRIPPED_CHANNELS
@pytest.mark.parametrize("stripped", [0.0, 5.0, -5.0], ids=["none", "stripping", "absorbing"])
def test_load_is_untouched_while_the_gas_lasts(channel: int, stripped: float) -> None:
    """Absorption, and stripping from liquor above the taper, pass through bitwise."""
    load = _load(channel, stripped)

    assert bool(jnp.all(_tapered(load, channel, 0.4) == load))


@STRIPPED_CHANNELS
def test_stripping_fades_to_zero_with_the_last_dissolved_gas(channel: int) -> None:
    """Below 5% of the step's stripping the load falls in proportion, and other channels keep theirs."""
    load = _load(channel, 5.0)

    halfway = _tapered(load, channel, 0.125)
    empty = _tapered(load, channel, 0.0)

    assert jnp.allclose(halfway[channel], 0.5 * load[channel])
    assert float(empty[channel]) == 0.0
    assert bool(jnp.all(jnp.delete(halfway, channel) == 1.0))


@STRIPPED_CHANNELS
def test_absorption_into_empty_liquor_is_not_tapered(channel: int) -> None:
    """Uptake does not depend on the dissolved gas already being present."""
    load = _load(channel, -5.0)

    assert bool(jnp.all(_tapered(load, channel, 0.0) == load))


def test_only_absorbed_sulfide_is_retained_as_thiosulfate() -> None:
    """Stripping H2S removes sulfide alone: thiosulfate is not volatile, so the retained fraction applies to uptake only."""
    absorbing = absorbed_load(4.0, 0.0, 0.25)
    stripping = absorbed_load(-4.0, 0.0, 0.25)

    assert (float(absorbing[SULFIDE]), float(absorbing[THIOSULFATE])) == (3.0, 0.5)
    assert (float(stripping[SULFIDE]), float(stripping[THIOSULFATE])) == (-4.0, 0.0)


def test_fan_restart_on_acidic_liquor_leaves_carbonate_non_negative() -> None:
    """A step that strips 5 of 5.4 mol/m³ stays physical when a residual also removes carbonate."""
    rate = ResidualRate("sink", LIQUID_SCHEMA, (("total_carbonate", 1.0),))
    model = build_h2s_scrubber_model(replace(CONFIG, residuals=(rate,)))
    params = model.default_params().nodes[SCRUBBER]
    assert isinstance(params, ScrubberPlantParams)
    params = params._replace(residuals=(ResidualRateParams(jnp.array([-16.0]), jnp.zeros(0), jnp.zeros(0)),))
    unit = ScrubberPlantUnit(CONFIG.sulfate_fraction, (rate,))
    state = initial_plant_state(
        jnp.asarray(VOLUME_M3), jnp.asarray(20.0), CONFIG.sulfate_fraction, jnp.asarray(0.0), jnp.asarray(30.0), jnp.asarray(0.0), 0.0
    )
    start = sump_concentrations(state.sump, CONFIG.sulfate_fraction)[CARBONATE]
    added = jnp.zeros(len(LIQUID_SCHEMA.names)).at[CARBONATE].set((5.4 - start) * VOLUME_M3)
    chart = sump_unit(CONFIG.sulfate_fraction)[0].chart
    inputs = {name: jnp.zeros(unit.input_fields[name].shape) for name in unit.input_ports}
    inputs[STEP_HOURS] = jnp.asarray(STEP_H)
    column = jnp.zeros(unit.input_fields[STEP_COLUMN].shape)
    inputs[STEP_COLUMN] = column.at[4 + CARBONATE].set(-5.0 * VOLUME_M3 / STEP_H)
    no_flow = Stream(jnp.zeros(()), jnp.zeros(len(LIQUID_SCHEMA.names)), jnp.asarray(293.15), jnp.asarray(101325.0), LIQUID_SCHEMA, Phase.LIQUID)
    outlets = {"overflow": no_flow, "recirculation": no_flow}
    h = STEP_H / SUBSTEPS

    def rates(amounts: jax.Array) -> jax.Array:
        current = state._replace(sump=replace(state.sump, amount_coordinates=amounts))
        return unit.derivatives(current, {}, inputs, params, outlets).sump.amount_coordinates

    def advance(amounts: jax.Array, _: None) -> tuple[jax.Array, jax.Array]:
        k1 = rates(amounts)
        k2 = rates(amounts + 0.5 * h * k1)
        k3 = rates(amounts + 0.5 * h * k2)
        k4 = rates(amounts + h * k3)
        following = amounts + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return following, sump_concentrations(replace(state.sump, amount_coordinates=following), CONFIG.sulfate_fraction)[CARBONATE]

    _, carbonate = jax.lax.scan(advance, state.sump.amount_coordinates + chart.coordinate_rate(added), None, length=SUBSTEPS)

    assert bool(jnp.all(carbonate >= 0.0))
    assert float(carbonate[-1]) < 0.4
