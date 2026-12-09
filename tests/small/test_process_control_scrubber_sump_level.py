"""The default scrubber sump level follows its overflow-pipe weir law and drives the makeup valve."""

import math
from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from process_control.benchmarks.h2s_scrubber import (
    H2SScrubberConfig,
    H2SScrubberState,
    make_h2s_scrubber_benchmark,
    scrubber_sump_params,
)
from process_control.fields import Phase
from process_control.integration_records import AdvanceStatus
from process_control.inventory import HoldupState
from process_control.streams import Stream
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA
from process_control.units.h2s_scrubber.sump import advance_sump, initial_sump, sump_concentrations
from process_control.units.hydraulics import GRAVITY_M_PER_S2, RectangularWeir

CONFIG = H2SScrubberConfig(
    caustic=replace(H2SScrubberConfig.caustic, sensor_noise=0.0, sensor_drift_std_per_sqrt_h=0.0),
    bleach=replace(H2SScrubberConfig.bleach, sensor_noise=0.0, sensor_drift_std_per_sqrt_h=0.0),
    makeup=replace(H2SScrubberConfig.makeup, sensor_noise=0.0, sensor_drift_std_per_sqrt_h=0.0),
)
WEIR = RectangularWeir(
    CONFIG.sump_overflow_crest_m,
    math.pi * CONFIG.sump_overflow_pipe_diameter_m,
    CONFIG.sump_overflow_discharge_coefficient,
)
PARAMS = scrubber_sump_params(CONFIG)
MAKEUP_L_PER_MIN = 23.0
TEMPERATURE_C = jnp.array(25.0)


def _water(m3_per_h: float) -> Stream:
    zeros = jnp.zeros(len(LIQUID_SCHEMA.names))
    return Stream(jnp.asarray(m3_per_h), zeros, TEMPERATURE_C + 273.15, jnp.asarray(101325.0), LIQUID_SCHEMA, Phase.LIQUID)


def _makeup_only(l_per_min: float) -> dict[str, Stream]:
    return {"makeup": _water(l_per_min * 60.0 / 1000.0), "caustic": _water(0.0), "bleach": _water(0.0), "evaporation": _water(0.0)}


def _at_level(level_m: float) -> HoldupState:
    state = initial_sump(
        CONFIG.sump_geometry.volume_m3(CONFIG.sump_nominal_level_m),
        CONFIG.sulfate_fraction,
        1.0,
        CONFIG.sump_initial_chloride_mol_per_m3,
        CONFIG.sump_initial_excess_base_mol_per_m3,
    )
    return replace(state, volume_m3=jnp.asarray(CONFIG.sump_geometry.volume_m3(level_m)))


def _advance(state: HoldupState, inlets: dict[str, Stream], dt_h: float, n_steps: int) -> tuple[HoldupState, float]:
    """Advance n_steps and return the final state with the weir volume discharged (m3, trapezoid in level)."""
    no_load = jnp.zeros(len(LIQUID_SCHEMA.names))

    @jax.jit
    def advance(current: HoldupState):
        return advance_sump(current, inlets, no_load, TEMPERATURE_C, PARAMS, jnp.array(dt_h), CONFIG.sump_substeps, CONFIG.sulfate_fraction)

    discharged = 0.0
    for _ in range(n_steps):
        before = float(WEIR.flow_m3_per_h(CONFIG.sump_geometry.level_m(state.volume_m3)))
        result = advance(state)
        assert int(result.status) == AdvanceStatus.SUCCESS
        state = result.state
        after = float(WEIR.flow_m3_per_h(CONFIG.sump_geometry.level_m(state.volume_m3)))
        discharged += 0.5 * (before + after) * dt_h
    return state, discharged


class TestOverflowLaw:
    def test_steady_level_is_crest_plus_the_head_that_passes_the_makeup(self):
        """Constant makeup settles where the weir discharges exactly the inflow: level = crest + head."""
        inflow_m3_per_h = MAKEUP_L_PER_MIN * 60.0 / 1000.0
        weir_coefficient = 3600.0 * (2.0 / 3.0) * WEIR.discharge_coefficient * WEIR.width_m * math.sqrt(2.0 * GRAVITY_M_PER_S2)
        expected_head = (inflow_m3_per_h / weir_coefficient) ** (2.0 / 3.0)
        start = _at_level(CONFIG.sump_nominal_level_m)

        settled, _ = _advance(start, _makeup_only(MAKEUP_L_PER_MIN), 1.0 / 12.0, 300)

        level = float(CONFIG.sump_geometry.level_m(settled.volume_m3))
        assert level - CONFIG.sump_overflow_crest_m == pytest.approx(expected_head, rel=1e-3)
        assert 0.005 < expected_head < 0.015, "default crest should put the head near 1 cm at 23 L/min"

    def test_volume_is_conserved_when_spilling(self):
        """Inflow minus weir discharge equals the change in stored volume while draining from a high level."""
        start = _at_level(CONFIG.sump_overflow_crest_m + 0.05)
        dt_h, n_steps = 1.0 / 1200.0, 60

        end, discharged = _advance(start, _makeup_only(MAKEUP_L_PER_MIN), dt_h, n_steps)

        inflow = MAKEUP_L_PER_MIN * 60.0 / 1000.0 * dt_h * n_steps
        assert discharged > 0.0
        assert inflow - discharged == pytest.approx(float(end.volume_m3 - start.volume_m3), abs=1e-4)

    def test_no_overflow_below_the_crest(self):
        """Below the crest every litre of makeup is stored."""
        start = _at_level(CONFIG.sump_overflow_crest_m - 0.1)

        end, discharged = _advance(start, _makeup_only(MAKEUP_L_PER_MIN), 1.0 / 12.0, 3)

        assert discharged == 0.0
        assert float(end.volume_m3 - start.volume_m3) == pytest.approx(MAKEUP_L_PER_MIN * 60.0 / 1000.0 / 12.0 * 3, rel=1e-4)


class TestMakeupValveLevels:
    @staticmethod
    def _closed_after_step_at(level_m: float, valve_closed: bool) -> bool:
        rng = jax.random.key(42)
        reset_fn, step_fn = make_h2s_scrubber_benchmark(CONFIG)
        state, _ = reset_fn(rng)
        at_level = replace(
            state,
            sump=replace(state.sump, volume_m3=jnp.asarray(CONFIG.sump_geometry.volume_m3(level_m))),
            makeup_valve_closed=jnp.array(valve_closed),
        )
        _, _, _, _, info = step_fn(at_level, jnp.zeros(3), rng)
        return bool(info["makeup_valve_closed"])

    def test_default_valve_closes_at_695_mm(self):
        """An open valve stays open just under 695 mm and closes just over it."""
        assert not self._closed_after_step_at(0.694, valve_closed=False)
        assert self._closed_after_step_at(0.696, valve_closed=False)

    def test_default_valve_reopens_at_600_mm(self):
        """A closed valve stays closed just over 600 mm and reopens just under it."""
        assert self._closed_after_step_at(0.601, valve_closed=True)
        assert not self._closed_after_step_at(0.599, valve_closed=True)

    def test_default_reset_level_leaves_the_valve_open(self):
        """The default start level (595 mm) is under the close threshold, so makeup flows."""
        reset_fn, _ = make_h2s_scrubber_benchmark(CONFIG)
        state, _ = reset_fn(jax.random.key(42))
        assert not bool(state.makeup_valve_closed)


class TestEvaporation:
    def test_evaporation_removes_water_and_keeps_the_solutes(self):
        """A negative pure-water inlet lowers the stored volume by its flow and leaves every solute amount unchanged."""
        start = _at_level(CONFIG.sump_overflow_crest_m - 0.1)
        inlets = _makeup_only(0.0) | {"evaporation": _water(-0.5)}

        end, discharged = _advance(start, inlets, 1.0 / 12.0, 3)

        before = sump_concentrations(start, CONFIG.sulfate_fraction) * start.volume_m3
        after = sump_concentrations(end, CONFIG.sulfate_fraction) * end.volume_m3
        assert discharged == 0.0
        assert float(start.volume_m3 - end.volume_m3) == pytest.approx(0.5 / 12.0 * 3, rel=1e-4)
        assert jnp.allclose(after, before, rtol=1e-5, atol=1e-6)

    def test_the_gas_s_humidity_gain_concentrates_the_liquor(self):
        """The water the gas carries off leaves its sodium behind, so a day's liquor ends richer than without it."""

        def sodium_after_a_day(gain: float):
            config = replace(CONFIG, liquid=replace(CONFIG.liquid, gas_humidity_gain_g_per_m3=gain))
            reset_fn, step_fn = make_h2s_scrubber_benchmark(config)

            def body(carry: H2SScrubberState, i: jax.Array):
                return step_fn(carry, jnp.array([9.8, 700.0, 20.0]), jax.random.fold_in(jax.random.key(1), i))[0], None

            def day(start: H2SScrubberState):
                return jax.lax.scan(body, start, jnp.arange(288))[0]

            state = jax.jit(day)(reset_fn(jax.random.key(0))[0])
            return float(sump_concentrations(state.sump, config.sulfate_fraction)[LIQUID_SCHEMA.index("sodium")])

        assert sodium_after_a_day(5.0) > sodium_after_a_day(0.0)
