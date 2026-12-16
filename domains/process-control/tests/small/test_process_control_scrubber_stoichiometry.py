"""Scrubber sump chemistry checked against reaction stoichiometry and charge balance."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from process_control.fields import Phase
from process_control.inventory import HoldupState
from process_control.streams import Stream
from process_control.units.h2s_scrubber.bulk_chlorine_decay import BulkChlorineDecayParams
from process_control.units.h2s_scrubber.chlorine_demand import FreeChlorineDemandParams
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA
from process_control.units.h2s_scrubber.orp import liquor_readings
from process_control.units.h2s_scrubber.sulfide_oxidation import oxidation, sulfate_yield
from process_control.units.h2s_scrubber.sump import absorbed_load, advance_sump, initial_sump, sump_concentrations, sump_params
from process_control.units.h2s_scrubber.thiosulfate_oxidation import ThiosulfateOxidationParams
from process_control_benchmarks.h2s_scrubber.config import H2SScrubberConfig

CONFIG = H2SScrubberConfig(
    caustic=replace(H2SScrubberConfig.caustic, sensor_noise=0.0, sensor_drift_std_per_sqrt_h=0.0),
    bleach=replace(H2SScrubberConfig.bleach, sensor_noise=0.0, sensor_drift_std_per_sqrt_h=0.0),
    makeup=replace(H2SScrubberConfig.makeup, sensor_noise=0.0, sensor_drift_std_per_sqrt_h=0.0),
)
SUMP_PARAMS = sump_params(
    CONFIG.sump.level_min_m,
    CONFIG.sump.geometry,
    CONFIG.sump.overflow_crest_m,
    CONFIG.sump.overflow_pipe_diameter_m,
    CONFIG.sump.overflow_discharge_coefficient,
)
TEMPERATURE_C = jnp.array(25.0)
INDEX = {name: i for i, name in enumerate(LIQUID_SCHEMA.names)}


def _no_flow() -> dict[str, Stream]:
    still = Stream(jnp.asarray(0.0), jnp.zeros(len(LIQUID_SCHEMA.names)), TEMPERATURE_C + 273.15, jnp.asarray(101325.0), LIQUID_SCHEMA, Phase.LIQUID)
    return {"makeup": still, "caustic": still, "bleach": still, "evaporation": still}


def _sulfide_load(mol_per_h: float) -> jax.Array:
    return jnp.zeros(len(LIQUID_SCHEMA.names)).at[INDEX["total_sulfide"]].set(mol_per_h)


def _below_crest(free_chlorine: float, sulfate_fraction: float = CONFIG.sulfate_fraction) -> HoldupState:
    """A closed sump under the overflow crest, so every mol stays in the inventory."""
    volume = CONFIG.sump.geometry.volume_m3(CONFIG.sump.overflow_crest_m - 0.1)
    sump = initial_sump(
        CONFIG.sump.geometry.volume_m3(CONFIG.sump.nominal_level_m),
        sulfate_fraction,
        free_chlorine,
        CONFIG.sump.initial_chloride_mol_per_m3,
        CONFIG.sump.initial_excess_base_mol_per_m3,
    )
    return replace(sump, volume_m3=jnp.asarray(volume))


def _amounts(state: HoldupState, sulfate_fraction: float = CONFIG.sulfate_fraction) -> dict[str, float]:
    concentrations = sump_concentrations(state, sulfate_fraction)
    return {name: float(v) * float(state.volume_m3) for name, v in zip(LIQUID_SCHEMA.names, concentrations, strict=True)}


def _absorb(state: HoldupState, mol_per_h: float, hours: float, sulfate_fraction: float = CONFIG.sulfate_fraction) -> HoldupState:
    params = SUMP_PARAMS
    result = advance_sump(state, _no_flow(), _sulfide_load(mol_per_h), TEMPERATURE_C, params, jnp.asarray(hours), 10, sulfate_fraction)
    assert int(result.status) == 0
    return result.state


class TestSulfideOxidation:
    def test_one_mol_sulfide_consumes_four_mol_chlorine_into_one_sulfate(self):
        """Absorbing 2 mol sulfide into excess chlorine removes 8 mol chlorine and adds 2 sulfate, 8 chloride."""
        before = _below_crest(free_chlorine=10.0, sulfate_fraction=1.0)
        after = _absorb(before, mol_per_h=2.0, hours=1.0, sulfate_fraction=1.0)
        start, end = _amounts(before, 1.0), _amounts(after, 1.0)

        assert end["total_sulfide"] == pytest.approx(0.0, abs=1e-9)
        assert start["free_chlorine"] - end["free_chlorine"] == pytest.approx(8.0, rel=1e-4)
        assert end["total_sulfate"] - start["total_sulfate"] == pytest.approx(2.0, rel=1e-4)
        assert end["chloride"] - start["chloride"] == pytest.approx(8.0, rel=1e-4)

    def test_partial_sulfur_pathway_consumes_between_one_and_four_chlorine_per_sulfide(self):
        """A quarter-sulfate split takes 1.75 mol chlorine per sulfide and leaves the rest as elemental sulfur."""
        before = _below_crest(free_chlorine=10.0, sulfate_fraction=0.25)
        after = _absorb(before, mol_per_h=2.0, hours=1.0, sulfate_fraction=0.25)
        start, end = _amounts(before, 0.25), _amounts(after, 0.25)

        assert end["total_sulfide"] == pytest.approx(0.0, abs=1e-9)
        assert start["free_chlorine"] - end["free_chlorine"] == pytest.approx(3.5, rel=1e-4)
        assert end["total_sulfate"] - start["total_sulfate"] == pytest.approx(0.5, rel=1e-4)
        assert end["elemental_sulfur"] - start["elemental_sulfur"] == pytest.approx(1.5, rel=1e-4)

    def test_exhausted_oxidant_lets_sulfide_accumulate_and_orp_fall(self):
        """Past the chlorine equivalence point the excess sulfide stays dissolved and the ORP reading leaves its HOCl/Cl- domain."""
        liquid = CONFIG.liquid
        before = _below_crest(free_chlorine=1.0, sulfate_fraction=1.0)
        free_chlorine_mol = _amounts(before, 1.0)["free_chlorine"]
        after = _absorb(before, mol_per_h=free_chlorine_mol, hours=1.0, sulfate_fraction=1.0)

        assert _amounts(after, 1.0)["free_chlorine"] == pytest.approx(0.0, abs=1e-9)
        assert _amounts(after, 1.0)["total_sulfide"] == pytest.approx(0.75 * free_chlorine_mol, rel=1e-4)
        _, _, _, in_domain_before = liquor_readings(sump_concentrations(before, 1.0), TEMPERATURE_C, liquid.electrode)
        _, _, _, in_domain_after = liquor_readings(sump_concentrations(after, 1.0), TEMPERATURE_C, liquid.electrode)
        assert bool(in_domain_before)
        assert not bool(in_domain_after)


class TestSulfateYield:
    def test_mid_ph_yield_matches_the_paper_equivalents(self):
        """At pH 10 and 12.5 the paper's 1.50 and 1.86 NaOCl per Na2S give sulfate shares of 0.5/3 and 0.86/3."""
        assert sulfate_yield(10.0) == pytest.approx(0.5 / 3)
        assert sulfate_yield(12.5) == pytest.approx(0.86 / 3)

    def test_strongly_acidic_yield_is_at_most_one(self):
        """At pH 1 the paper's four equivalents per sulfide mean all sulfate, never more."""
        assert sulfate_yield(1.0) == 1.0


class TestBulkChlorineDecay:
    def test_sealed_sump_loses_free_chlorine_exponentially_into_chloride(self):
        """With no flows or load, 0.1 per hour at 20 C leaves exp(-0.2) of the free chlorine after two hours, the rest as chloride."""
        before = _below_crest(free_chlorine=10.0)
        decay = BulkChlorineDecayParams(rate_per_h=0.1, activation_temperature_k=9_000.0)
        no_load = jnp.zeros(len(LIQUID_SCHEMA.names))
        result = advance_sump(before, _no_flow(), no_load, jnp.array(20.0), SUMP_PARAMS, jnp.asarray(2.0), 10, CONFIG.sulfate_fraction, decay)
        start, end = _amounts(before), _amounts(result.state)

        assert int(result.status) == 0
        assert end["free_chlorine"] / start["free_chlorine"] == pytest.approx(float(jnp.exp(-0.2)), rel=1e-3)
        assert end["chloride"] - start["chloride"] == pytest.approx(start["free_chlorine"] - end["free_chlorine"], rel=1e-4)


class TestFreeChlorineDemand:
    def test_sealed_sump_loses_the_prescribed_demand_into_chloride(self):
        """0.5 mol/m3/h for two hours removes one mol/m3 of free chlorine from an oxidising liquor, all as chloride."""
        before = _below_crest(free_chlorine=10.0)
        no_load = jnp.zeros(len(LIQUID_SCHEMA.names))
        params = SUMP_PARAMS
        result = advance_sump(before, _no_flow(), no_load, jnp.array(20.0), params, jnp.asarray(2.0), 10, CONFIG.sulfate_fraction, demand=FreeChlorineDemandParams(0.5))
        start, end = _amounts(before), _amounts(result.state)
        volume = float(before.volume_m3)

        assert int(result.status) == 0
        assert start["free_chlorine"] - end["free_chlorine"] == pytest.approx(1.0 * volume, rel=1e-2)
        assert end["chloride"] - start["chloride"] == pytest.approx(start["free_chlorine"] - end["free_chlorine"], rel=1e-4)


def _base(amounts: dict[str, float]) -> float:
    """Strong-base equivalents against H2S, H2CO3 and OCl- as the reference forms; sodium is the only strong cation."""
    return amounts["sodium"] - amounts["chloride"] - amounts["chlorate"] - amounts["free_chlorine"] - 2.0 * amounts["total_sulfate"] - 2.0 * amounts["thiosulfate"]


def _sulfur(amounts: dict[str, float]) -> float:
    return amounts["total_sulfide"] + amounts["total_sulfate"] + amounts["elemental_sulfur"] + 2.0 * amounts["thiosulfate"]


def _chlorine(amounts: dict[str, float]) -> float:
    return amounts["free_chlorine"] + amounts["chloride"] + amounts["chlorate"]


def _absorb_split(state: HoldupState, mol_per_h: float, hours: float, retained: float, rate: float = 0.0) -> HoldupState:
    load = absorbed_load(jnp.asarray(mol_per_h), jnp.asarray(0.0), jnp.asarray(retained))
    pool = ThiosulfateOxidationParams(rate)
    substeps = max(10, int(20 * hours))
    result = advance_sump(state, _no_flow(), load, TEMPERATURE_C, SUMP_PARAMS, jnp.asarray(hours), substeps, CONFIG.sulfate_fraction, thiosulfate=pool)
    assert int(result.status) == 0
    return result.state


class TestRetainedSulfurPool:
    def test_no_retained_share_books_every_absorbed_sulfide_as_free(self):
        """The default split is the fast-closure path alone, so a zero share leaves earlier behaviour untouched."""
        load = absorbed_load(jnp.asarray(2.0), jnp.asarray(0.5), jnp.asarray(0.0))

        assert float(load[INDEX["total_sulfide"]]) == 2.0
        assert float(load[INDEX["thiosulfate"]]) == 0.0
        assert float(load[INDEX["total_carbonate"]]) == 0.5

    def test_retained_sulfide_takes_one_base_per_sulfur_without_chlorine(self):
        """2 H2S + 2 O2 -> S2O3-- + H2O + 2 H+: the retained share costs one base per S and no chlorine on absorption."""
        before = _below_crest(free_chlorine=10.0)
        after = _absorb_split(before, mol_per_h=2.0, hours=1.0, retained=1.0)
        start, end = _amounts(before), _amounts(after)

        assert end["total_sulfide"] == pytest.approx(0.0, abs=1e-9)
        assert end["thiosulfate"] - start["thiosulfate"] == pytest.approx(1.0, rel=1e-4)
        assert end["free_chlorine"] == pytest.approx(start["free_chlorine"], rel=1e-5)
        assert _base(start) - _base(end) == pytest.approx(2.0, rel=1e-3)

    def test_pool_oxidation_conserves_sulfur_chlorine_and_sodium(self):
        """Free chlorine oxidising the pool moves S into sulfate and Cl into chloride, four Cl and two base per thiosulfate."""
        loaded = _absorb_split(_below_crest(free_chlorine=10.0), mol_per_h=2.0, hours=1.0, retained=1.0)
        after = _absorb_split(loaded, mol_per_h=0.0, hours=2.0, retained=1.0, rate=1.0)
        start, end = _amounts(loaded), _amounts(after)
        oxidised = start["thiosulfate"] - end["thiosulfate"]

        assert oxidised > 0.1
        assert _sulfur(end) == pytest.approx(_sulfur(start), rel=1e-4)
        assert _chlorine(end) == pytest.approx(_chlorine(start), rel=1e-4)
        assert end["sodium"] == pytest.approx(start["sodium"], rel=1e-6)
        assert start["free_chlorine"] - end["free_chlorine"] == pytest.approx(4.0 * oxidised, rel=1e-3)
        assert _base(start) - _base(end) == pytest.approx(2.0 * oxidised, rel=1e-3)

    def test_sump_oxidation_stops_at_thiosulfate_depletion(self):
        """A large chlorine residual cannot make an accepted sump inventory negative.

        The finite step must stop oxidation at available thiosulfate while retaining its stoichiometric balances.
        """
        # From projects/process-control-baselines/results/015-h2s-multiseason-calibration/domain_randomization_r1/old_b3_draw14_column_feed.json.
        chlorine = 457.4320068359375
        rate = 0.8868774175643921
        volume = CONFIG.sump.geometry.volume_m3(CONFIG.sump.overflow_crest_m - 0.1)
        chart = oxidation(CONFIG.sulfate_fraction)
        amounts = jnp.zeros(len(LIQUID_SCHEMA.names))
        amounts = amounts.at[INDEX["chloride"]].set(30.0 * volume)
        amounts = amounts.at[INDEX["free_chlorine"]].set(chlorine * volume)
        amounts = amounts.at[INDEX["thiosulfate"]].set(0.02 * volume)
        amounts = amounts.at[INDEX["sodium"]].set((chlorine + 30.14) * volume)
        before = HoldupState(jnp.asarray(volume), chart.coordinates(amounts))

        result = advance_sump(
            before,
            _no_flow(),
            jnp.zeros(len(LIQUID_SCHEMA.names)),
            TEMPERATURE_C,
            SUMP_PARAMS,
            jnp.asarray(CONFIG.dt),
            CONFIG.sump.substeps,
            CONFIG.sulfate_fraction,
            thiosulfate=ThiosulfateOxidationParams(rate),
        )
        start, end = _amounts(before), _amounts(result.state)
        oxidised = start["thiosulfate"] - end["thiosulfate"]

        assert int(result.status) == 0
        assert int(result.checks.retries) > 0
        assert end["thiosulfate"] >= 0.0
        assert _sulfur(end) == pytest.approx(_sulfur(start), rel=1e-5)
        assert _chlorine(end) == pytest.approx(_chlorine(start), rel=1e-5)
        assert _base(start) - _base(end) == pytest.approx(2.0 * oxidised, abs=1e-3)

    @pytest.mark.parametrize("retained", [0.0, 0.5, 0.9])
    def test_base_per_absorbed_sulfur_rises_toward_two_with_the_retained_share(self, retained: float):
        """Once the pool is oxidised, base per S is 2r + 2f(1 - r): the retained share approaches sulfate's stoichiometric two."""
        before = _below_crest(free_chlorine=10.0)
        after = _absorb_split(_absorb_split(before, 2.0, 1.0, retained), 0.0, 12.0, retained, rate=1.0)
        start, end = _amounts(before), _amounts(after)
        expected = 2.0 * retained + 2.0 * CONFIG.sulfate_fraction * (1.0 - retained)

        assert end["thiosulfate"] == pytest.approx(0.0, abs=1e-3)
        assert (_base(start) - _base(end)) / 2.0 == pytest.approx(expected, abs=2e-3)

    def test_pool_alone_never_frees_sulfide_to_switch_the_reading(self):
        """Absorbing past the chlorine equivalence into the pool exhausts no couple: free sulfide stays absent and the reading
        stays in the HOCl/Cl- domain."""
        liquid = CONFIG.liquid
        before = _below_crest(free_chlorine=1.0)
        free_chlorine_mol = _amounts(before)["free_chlorine"]
        after = _absorb_split(before, mol_per_h=free_chlorine_mol, hours=1.0, retained=1.0, rate=1.0)
        end = _amounts(after)
        _, orp_before, _, _ = liquor_readings(sump_concentrations(before, CONFIG.sulfate_fraction), TEMPERATURE_C, liquid.electrode)
        _, orp_after, _, in_domain_after = liquor_readings(sump_concentrations(after, CONFIG.sulfate_fraction), TEMPERATURE_C, liquid.electrode)

        assert end["total_sulfide"] == pytest.approx(0.0, abs=1e-9)
        assert end["free_chlorine"] > end["total_sulfide"]
        assert float(orp_after) > float(orp_before) - 300.0
        assert bool(in_domain_after)
