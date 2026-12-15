"""Tests for the gas-liquid contactor module."""

import math
from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from process_control.chemistry.acid_base_enhancement import H2SLiquor
from process_control.chemistry.aqueous import DEFAULT_REGISTRY, WATER_AUTOIONIZATION
from process_control.chemistry.speciation import fractions, hydroxide_mol_per_m3
from process_control.chemistry.thermo import STANDARD_PRESSURE_PA
from process_control.fluids.gas_diffusivity_fuller import AIR_DIFFUSION_VOLUME, H2S_DIFFUSION_VOLUME, fuller_diffusivity_m2_per_s
from process_control.fluids.liquid_diffusivity_tamimi import h2s_liquid_diffusivity_m2_per_s
from process_control.gas_transfer.kremser import kremser_fraction
from process_control.gas_transfer.packed_column import ColumnFilms, column_films
from process_control.units.h2s_scrubber.contactor import (
    ContactorLiquor,
    ContactorParams,
    ContactorResult,
    GasInlet,
    co2_absorption_mol_per_h,
    compute_removal,
    h2s_equilibrium_ppmv,
)
from process_control.units.h2s_scrubber.film_enhancement import FilmLiquor

_H2S_MOLAR_MASS = DEFAULT_REGISTRY.get_species("H2S").molar_mass_g_per_mol
_CO2_MOLAR_MASS = 44.01
_AIR_MOLAR_MASS = 28.96546
_SUPPLY_PPMV = 50.0


@pytest.fixture
def params() -> ContactorParams:
    return ContactorParams()


@pytest.fixture
def nominal_gas() -> GasInlet:
    return GasInlet(
        gas_flow=jnp.array(500.0),
        h2s_ppm=jnp.array(50.0),
        temperature=jnp.array(25.0),
    )


def _log_ka(family: str, temperature_c: float) -> jax.Array:
    temperature_k = jnp.float32(temperature_c + 273.15)
    return jnp.stack([constant.evaluate(temperature_k).value for constant in DEFAULT_REGISTRY.get_family(family).log_ka])


def _liquor(
    ph: float,
    sulfide_mg_per_l: float = 0.0,
    carbonate_mol_per_m3: float = 0.0,
    free_chlorine_mol_per_m3: float = 0.0,
    temperature_c: float = 25.0,
) -> ContactorLiquor:
    """Speciated feed liquor from total sulfide (mg H2S/L), total carbonate and total free chlorine (mol/m³)."""
    ph_array = jnp.float32(ph)
    sulfide = fractions(_log_ka("sulfide", temperature_c), ph_array)
    carbonate = fractions(_log_ka("carbonate", temperature_c), ph_array)
    hypochlorite = fractions(_log_ka("hypochlorous", temperature_c), ph_array)
    total_sulfide = sulfide_mg_per_l / _H2S_MOLAR_MASS
    water_log_kw = WATER_AUTOIONIZATION.evaluate(jnp.float32(temperature_c + 273.15)).value
    film = FilmLiquor(
        acid_base=H2SLiquor(
            h2s=total_sulfide * sulfide[0],
            bisulfide=total_sulfide * sulfide[1],
            hydroxide=hydroxide_mol_per_m3(ph_array, water_log_kw),
            hydrogen_ion=jnp.power(10.0, -ph_array) * 1000.0,
            carbonate=carbonate_mol_per_m3 * carbonate[2],
            bicarbonate=carbonate_mol_per_m3 * carbonate[1],
            dissolved_co2=carbonate_mol_per_m3 * carbonate[0],
        ),
        hypochlorous_mol_per_m3=free_chlorine_mol_per_m3 * hypochlorite[0],
        hypochlorite_mol_per_m3=free_chlorine_mol_per_m3 * hypochlorite[1],
    )
    return ContactorLiquor(ph=ph_array, film=film)


def _removal(
    gas: GasInlet,
    params: ContactorParams,
    recirc_flow: float = 50.0,
    ph: float = 9.8,
    sulfide: float = 1.0,
    free_chlorine: float = 0.07,
    carbonate: float = 0.0,
    liquid_temperature: float = 25.0,
) -> ContactorResult:
    liquor = _liquor(ph, sulfide, carbonate, free_chlorine, liquid_temperature)
    return compute_removal(gas, liquor, jnp.array(recirc_flow), jnp.array(liquid_temperature), params)


def _central_case(
    params: ContactorParams,
    ph: float = 10.0,
    recirc_flow: float = 36.0,
    carbonate: float = 100.0 / _CO2_MOLAR_MASS,
    liquid_temperature: float = 20.0,
) -> ContactorResult:
    """Azizi et al. (2014) Table 2's central case: 10 000 m³/h of gas with 20 mg/m³ H2S (14.1 ppmv) on oxidant-free liquor
    holding 100 mg CO2/L of carbonate, L/G = 3 by mass ≈ 36 m³/h; his model is isothermal, so the gas is at the liquor temperature."""
    gas = GasInlet(jnp.array(10_000.0), jnp.array(14.12), jnp.array(liquid_temperature))
    return _removal(gas, params, recirc_flow, ph, 0.0, 0.0, carbonate, liquid_temperature)


def _column_films(gas_flow: float, recirc_flow: float, params: ContactorParams) -> ColumnFilms:
    """Films at 20 °C liquor and gas, with the same diffusivities the contactor uses."""
    gas_diffusivity = fuller_diffusivity_m2_per_s(
        293.15,
        params.pressure_pa / STANDARD_PRESSURE_PA,
        _H2S_MOLAR_MASS,
        _AIR_MOLAR_MASS,
        H2S_DIFFUSION_VOLUME,
        AIR_DIFFUSION_VOLUME,
    )
    return column_films(
        jnp.array(gas_flow),
        jnp.array(recirc_flow),
        params.column_area_m2,
        params.packing,
        jnp.array(20.0),
        jnp.array(20.0),
        params.pressure_pa,
        h2s_liquid_diffusivity_m2_per_s(20.0),
        gas_diffusivity,
    )


def test_result_shapes(params: ContactorParams, nominal_gas: GasInlet):
    result = _removal(nominal_gas, params)
    assert result.removal_efficiency.shape == ()
    assert result.outlet_h2s_ppm.shape == ()
    assert result.sulfide_load.shape == ()


def test_outlet_h2s_consistent_with_efficiency(params: ContactorParams, nominal_gas: GasInlet):
    result = _removal(nominal_gas, params)
    expected_outlet = float(nominal_gas.h2s_ppm) * (1.0 - float(result.removal_efficiency))
    assert jnp.isclose(result.outlet_h2s_ppm, expected_outlet, atol=1e-4)


def test_gas_film_controls_when_liquid_enhancement_is_large(params: ContactorParams):
    """At pH 12 with free chlorine the enhancement is ~1e4, so the liquid term is under 5 % of HTU_OG and clean liquor transfers at the gas-film rate."""
    gas = GasInlet(jnp.array(10_000.0), jnp.array(_SUPPLY_PPMV), jnp.array(20.0))
    result = _removal(gas, params, recirc_flow=36.0, ph=12.0, sulfide=0.0, free_chlorine=1.0, liquid_temperature=20.0)
    films = _column_films(10_000.0, 36.0, params)
    gas_film_ntu = params.transfer_multiplier * params.packed_height_m * films.gas_side_beta_a_per_s / films.gas_velocity_m_per_s

    assert math.log(_SUPPLY_PPMV / float(result.outlet_h2s_ppm)) == pytest.approx(float(gas_film_ntu), rel=0.05)


def test_transfer_multiplier_scales_transfer_units_linearly(params: ContactorParams):
    """Clean chlorinated liquor has no back-pressure, so ln(y_in/y_out) is the NTU and η multiplies it exactly."""
    gas = GasInlet(jnp.array(10_000.0), jnp.array(_SUPPLY_PPMV), jnp.array(20.0))

    def transfer_units(multiplier: float) -> float:
        result = _removal(gas, replace(params, transfer_multiplier=multiplier), recirc_flow=36.0, ph=10.0, sulfide=0.0, liquid_temperature=20.0)
        return math.log(_SUPPLY_PPMV / float(result.outlet_h2s_ppm))

    assert transfer_units(2.0) == pytest.approx(2.0 * transfer_units(1.0), rel=1e-5)


def test_outlet_never_below_equilibrium_while_absorbing(params: ContactorParams, nominal_gas: GasInlet):
    """The liquid's back-pressure is a floor on the outlet when the inlet exceeds it."""
    result = _removal(nominal_gas, params, ph=9.0, sulfide=5.0)
    y_star = h2s_equilibrium_ppmv(jnp.array(5.0), jnp.array(9.0), nominal_gas.temperature, params.pressure_pa)
    assert float(y_star) < float(nominal_gas.h2s_ppm)
    assert float(result.outlet_h2s_ppm) >= float(y_star)
    assert float(result.sulfide_load) > 0.0


def test_removal_rises_with_ph_at_the_central_case(params: ContactorParams):
    """Azizi et al. (2014) Fig 4: higher pH means more H2S-capturing alkalinity and a lower back-pressure."""
    removals = [float(_central_case(params, ph=ph).removal_efficiency) for ph in (9.0, 10.0, 11.0)]
    assert removals[0] < removals[1] < removals[2]


def test_removal_rises_with_liquid_flow_at_the_central_case(params: ContactorParams):
    """Azizi et al. (2014) Fig 6: more liquid per unit gas lowers the stripping factor and raises the transfer units."""
    removals = [float(_central_case(params, recirc_flow=flow).removal_efficiency) for flow in (12.0, 36.0, 60.0)]
    assert removals[0] < removals[1] < removals[2]


def test_removal_rises_with_total_carbonate_at_the_central_case(params: ContactorParams):
    """Azizi et al. (2014) Fig 7: carbonate and bicarbonate add to the liquid-film enhancement."""
    fresh = _central_case(params, carbonate=0.0)
    carbonated = _central_case(params, carbonate=100.0 / _CO2_MOLAR_MASS)
    assert float(carbonated.removal_efficiency) > float(fresh.removal_efficiency)


def test_removal_rises_with_liquid_temperature_at_the_central_case(params: ContactorParams):
    """Azizi et al. (2014) Fig 5: warmer liquid raises the removal from 5 to 20 to 50 °C."""
    removals = [float(_central_case(params, liquid_temperature=t).removal_efficiency) for t in (5.0, 20.0, 50.0)]
    assert removals[0] < removals[1] < removals[2]


def test_free_chlorine_raises_removal_at_fixed_ph(params: ContactorParams):
    """Chlorine adds the irreversible H2S + HOCl/OCl- enhancement, so the same liquor removes more."""
    gas = GasInlet(jnp.array(10_000.0), jnp.array(_SUPPLY_PPMV), jnp.array(20.0))
    bare = _removal(gas, params, recirc_flow=36.0, ph=9.5, sulfide=5.0, free_chlorine=0.0, liquid_temperature=20.0)
    chlorinated = _removal(gas, params, recirc_flow=36.0, ph=9.5, sulfide=5.0, free_chlorine=0.5, liquid_temperature=20.0)
    assert float(chlorinated.removal_efficiency) > float(bare.removal_efficiency)


def test_higher_gas_flow_reduces_removal(params: ContactorParams):
    low_flow = GasInlet(gas_flow=jnp.array(5_000.0), h2s_ppm=jnp.array(_SUPPLY_PPMV), temperature=jnp.array(20.0))
    high_flow = GasInlet(gas_flow=jnp.array(10_000.0), h2s_ppm=jnp.array(_SUPPLY_PPMV), temperature=jnp.array(20.0))

    low = _removal(low_flow, params, recirc_flow=36.0, ph=10.0, sulfide=0.0, free_chlorine=0.0, liquid_temperature=20.0)
    high = _removal(high_flow, params, recirc_flow=36.0, ph=10.0, sulfide=0.0, free_chlorine=0.0, liquid_temperature=20.0)
    assert float(low.removal_efficiency) > float(high.removal_efficiency)


def test_lower_ph_reduces_removal(params: ContactorParams, nominal_gas: GasInlet):
    """Lower pH leaves more dissolved sulfide as H2S(aq), raising the liquid's back-pressure."""
    low_ph = _removal(nominal_gas, params, ph=7.5, sulfide=1.0)
    high_ph = _removal(nominal_gas, params, ph=9.8, sulfide=1.0)
    assert float(high_ph.removal_efficiency) > float(low_ph.removal_efficiency)


def test_higher_dissolved_sulfide_reduces_removal(params: ContactorParams, nominal_gas: GasInlet):
    """A liquid already loaded with sulfide exerts more back-pressure."""
    low_load = _removal(nominal_gas, params, sulfide=0.1)
    high_load = _removal(nominal_gas, params, sulfide=50.0)
    assert float(low_load.removal_efficiency) > float(high_load.removal_efficiency)


def test_liquid_strips_h2s_when_back_pressure_exceeds_inlet(params: ContactorParams):
    """Loaded, low-pH liquid facing nearly clean gas returns sulfide to the gas phase."""
    lean_gas = GasInlet(gas_flow=jnp.array(500.0), h2s_ppm=jnp.array(1.0), temperature=jnp.array(25.0))
    result = _removal(lean_gas, params, ph=7.0, sulfide=20.0)
    assert float(result.sulfide_load) < 0.0
    assert float(result.removal_efficiency) < 0.0
    assert float(result.outlet_h2s_ppm) > float(lean_gas.h2s_ppm)


def test_stripping_cannot_exceed_the_sulfide_the_liquid_carries_in(params: ContactorParams):
    """Acidic, oxidant-free liquid facing clean gas gives up at most its own sulfide flow, however volatile the sulfide is."""
    clean_gas = GasInlet(gas_flow=jnp.array(500.0), h2s_ppm=jnp.array(0.0), temperature=jnp.array(25.0))
    deep_column = replace(params, transfer_multiplier=1e3)
    result = _removal(clean_gas, deep_column, recirc_flow=50.0, ph=5.0, sulfide=20.0, free_chlorine=0.0)
    stripped_g_per_h = -float(result.sulfide_load) * 60.0 / 1000.0
    supply_g_per_h = 50.0 * 20.0
    assert stripped_g_per_h <= supply_g_per_h * (1.0 + 1e-5)  # float32 rounding at the bound
    assert stripped_g_per_h == pytest.approx(supply_g_per_h, rel=1e-2)
    assert float(result.equilibration_flow) == pytest.approx(50.0, rel=1e-2)


@pytest.mark.parametrize("free_chlorine", [0.0, 0.07])
@pytest.mark.parametrize(("gas_flow", "recirc_flow"), [(500.0, 0.0), (0.0, 50.0)])
def test_no_counter_current_flow_transfers_nothing(params: ContactorParams, free_chlorine: float, gas_flow: float, recirc_flow: float):
    """With the fan or the recirculation pump stopped nothing crosses the films: the gas leaves as it came, and the result
    stays finite."""
    gas = GasInlet(jnp.array(gas_flow), jnp.array(50.0), jnp.array(25.0))
    result = _removal(gas, params, recirc_flow=recirc_flow, free_chlorine=free_chlorine)
    assert float(result.outlet_h2s_ppm) == pytest.approx(50.0)
    assert float(result.sulfide_load) == 0.0
    assert float(result.equilibration_flow) == 0.0


@pytest.mark.parametrize("stripping_factor", [1.0 - 1e-7, 1.0, 1.0 + 1e-7])
def test_kremser_fraction_is_continuous_at_equal_capacities(stripping_factor: float):
    """Where gas and liquid capacities match, the column reaches NTU/(1 + NTU) of equilibrium from either side."""
    assert float(kremser_fraction(jnp.array(2.0), jnp.array(stripping_factor))) == pytest.approx(2.0 / 3.0, rel=1e-5)


def test_sulfide_load_positive(params: ContactorParams, nominal_gas: GasInlet):
    """Sulfide load transferred to liquid should be positive when removing H2S."""
    result = _removal(nominal_gas, params)
    assert float(result.sulfide_load) > 0.0


def test_no_h2s_no_removal_needed(params: ContactorParams):
    """With zero inlet H₂S and a clean liquid, outlet should be zero and no sulfide load."""
    clean_gas = GasInlet(gas_flow=jnp.array(500.0), h2s_ppm=jnp.array(0.0), temperature=jnp.array(25.0))
    result = _removal(clean_gas, params, sulfide=0.0)
    assert jnp.isclose(result.outlet_h2s_ppm, 0.0, atol=1e-6)
    assert jnp.isclose(result.sulfide_load, 0.0, atol=1e-6)


def test_sulfide_load_density_factor_matches_ideal_gas_law(params: ContactorParams):
    """Mass transferred per removed ppmv shrinks with temperature (ideal gas law), not fixed at STP."""
    cold_gas = GasInlet(gas_flow=jnp.array(500.0), h2s_ppm=jnp.array(50.0), temperature=jnp.array(0.0))
    warm_gas = GasInlet(gas_flow=jnp.array(500.0), h2s_ppm=jnp.array(50.0), temperature=jnp.array(20.0))

    cold = _removal(cold_gas, params, sulfide=0.0)
    warm = _removal(warm_gas, params, sulfide=0.0)
    # Gas temperature also moves the film coefficients, so compare load per removed ppmv, which isolates the density factor.
    density_ratio = 293.15 / 273.15
    cold_per_ppmv = float(cold.sulfide_load) / (float(cold_gas.h2s_ppm) - float(cold.outlet_h2s_ppm))
    warm_per_ppmv = float(warm.sulfide_load) / (float(warm_gas.h2s_ppm) - float(warm.outlet_h2s_ppm))
    assert cold_per_ppmv / warm_per_ppmv == pytest.approx(density_ratio, rel=1e-3)


def _pka1_at(celsius: float) -> float:
    log_ka1 = DEFAULT_REGISTRY.get_family("sulfide").log_ka[0].evaluate(jnp.float32(celsius + 273.15)).value
    return -float(log_ka1)


def test_h2s_equilibrium_matches_hand_calculation_at_pka1():
    """At pH = pKa1 half the sulfide is H2S(aq), so y* = C/Hcp/P at 25 C."""
    hcp = DEFAULT_REGISTRY.get_henry("H2S").hcp_ref_mol_per_m3_pa
    molar_mass = DEFAULT_REGISTRY.get_species("H2S").molar_mass_g_per_mol
    result = h2s_equilibrium_ppmv(
        sulfide=jnp.float32(molar_mass),
        ph=jnp.float32(_pka1_at(25.0)),
        temperature_c=jnp.float32(25.0),
        pressure_pa=101325.0,
    )
    assert float(result) == pytest.approx(0.5 / hcp / 101325.0 * 1e6, rel=1e-5)


def test_h2s_equilibrium_falls_tenfold_per_ph_unit_above_pka1():
    """Well above pKa1 the un-ionised fraction scales as 10^-pH, so y* drops about 10x per pH unit."""
    low_ph = h2s_equilibrium_ppmv(jnp.float32(10.0), jnp.float32(9.0), jnp.float32(25.0), 101325.0)
    high_ph = h2s_equilibrium_ppmv(jnp.float32(10.0), jnp.float32(10.0), jnp.float32(25.0), 101325.0)
    assert float(low_ph / high_ph) == pytest.approx(10.0, rel=0.03)


def test_h2s_equilibrium_is_higher_when_cooler_at_fixed_sulfide_and_ph():
    """Cooler liquid has a higher pKa1 (more H2S(aq)), which outweighs its higher Henry solubility here."""
    cool = h2s_equilibrium_ppmv(jnp.float32(10.0), jnp.float32(9.0), jnp.float32(10.0), 101325.0)
    warm = h2s_equilibrium_ppmv(jnp.float32(10.0), jnp.float32(9.0), jnp.float32(25.0), 101325.0)
    assert float(cool) > float(warm)


def test_h2s_equilibrium_is_zero_without_dissolved_sulfide():
    """An empty liquid exerts no H2S back-pressure."""
    result = h2s_equilibrium_ppmv(jnp.float32(0.0), jnp.float32(9.8), jnp.float32(15.0), 101325.0)
    assert float(result) == 0.0


def test_colder_liquid_raises_back_pressure_and_lowers_removal(params: ContactorParams, nominal_gas: GasInlet):
    """Colder liquid holds more H2S(aq) at the same pH, so an oxidant-free, sulfide-laden liquor at the same gas temperature strips less."""
    warm = _removal(nominal_gas, params, free_chlorine=0.0, ph=9.0, sulfide=20.0, liquid_temperature=25.0)
    cold = _removal(nominal_gas, params, free_chlorine=0.0, ph=9.0, sulfide=20.0, liquid_temperature=3.0)
    assert float(cold.removal_efficiency) < float(warm.removal_efficiency)


def test_gas_temperature_alone_leaves_h2s_equilibrium_unchanged():
    """With ample transfer units the outlet reaches the liquid's equilibrium, so it must not move when only the gas temperature changes."""
    deep_column = ContactorParams(transfer_multiplier=1e3)
    equilibrium = h2s_equilibrium_ppmv(jnp.array(1.0), jnp.array(9.8), jnp.array(25.0), deep_column.pressure_pa)
    for gas_temperature in (5.0, 40.0):
        gas = GasInlet(gas_flow=jnp.array(500.0), h2s_ppm=jnp.array(50.0), temperature=jnp.array(gas_temperature))
        result = _removal(gas, deep_column, ph=9.8, sulfide=1.0, free_chlorine=0.0, liquid_temperature=25.0)
        assert float(result.outlet_h2s_ppm) == pytest.approx(float(equilibrium), rel=1e-3)


class TestCo2Absorption:
    @staticmethod
    def _uptake(
        oh: float, params: ContactorParams, dissolved: float = 0.0, co2_ppm: float = 420.0, gas: float = 500.0, recirc: float = 1.8
    ) -> float:
        return float(
            co2_absorption_mol_per_h(
                jnp.array(gas),
                jnp.array(recirc),
                jnp.array(co2_ppm),
                jnp.array(oh),
                jnp.array(dissolved),
                jnp.array(25.0),
                jnp.array(25.0),
                params,
            )
        )

    def test_hydroxide_enhances_uptake_without_exceeding_the_inlet_supply(self):
        """More OH- absorbs more CO2, but never more than the gas brings in."""
        params = ContactorParams(column_area_m2=0.0992)
        inlet = 500.0 * 101325.0 / (8.314462618 * 298.15) * 420e-6
        uptakes = [self._uptake(oh, params) for oh in (0.01, 1.0, 100.0)]
        assert uptakes[0] < uptakes[1] < uptakes[2] <= inlet

    def test_no_inlet_co2_absorbs_nothing(self):
        """Uptake scales with the inlet CO2."""
        assert self._uptake(1.0, ContactorParams(column_area_m2=0.0992), co2_ppm=0.0) == 0.0

    @pytest.mark.parametrize(("gas", "recirc"), [(500.0, 0.0), (0.0, 1.8)])
    def test_no_counter_current_flow_absorbs_nothing(self, gas: float, recirc: float):
        """With the fan or the recirculation pump stopped no CO2 crosses the films."""
        assert self._uptake(1.0, ContactorParams(column_area_m2=0.0992), gas=gas, recirc=recirc) == 0.0

    def test_dissolved_co2_back_pressure_slows_then_reverses_uptake(self):
        """Liquid CO2(aq) exerts a Henry's-law back-pressure: none at zero, no transfer at equilibrium, stripping above it."""
        params = ContactorParams(column_area_m2=0.0992)
        hcp = 3.3e-4  # mol/(m3 Pa) near 25 C, so 420 ppmv balances about 0.014 mol/m3
        equilibrium = 420e-6 * 101325.0 * hcp

        assert self._uptake(1.0, params) > self._uptake(1.0, params, dissolved=0.5 * equilibrium) > 0.0
        assert self._uptake(1.0, params, dissolved=4.0 * equilibrium) < 0.0

    def test_low_hydroxide_uptake_is_film_limited_and_rises_with_transfer_multiplier(self):
        """At low OH- the liquid film sets the rate, so more transfer units absorb more, still within the inlet supply."""
        params = ContactorParams(column_area_m2=0.0992)
        inlet = 500.0 * 101325.0 / (8.314462618 * 298.15) * 420e-6
        base = self._uptake(0.01, params)
        doubled = self._uptake(0.01, replace(params, transfer_multiplier=2.0))
        assert base < doubled <= inlet


def test_h2s_equilibrium_uses_the_shared_neutral_fraction():
    """Gas equilibrium reflects the neutral molecular fraction of total sulfide."""
    ph = jnp.array(9.8)
    temperature_c = jnp.array(25.0)
    temperature_k = temperature_c + 273.15
    total_sulfide = jnp.array(4.0)
    log_ka = DEFAULT_REGISTRY.get_family("sulfide").log_ka[0].evaluate(temperature_k).value
    neutral_fraction = fractions(log_ka[..., None], ph)[..., 0]
    molecular_sulfide = total_sulfide / DEFAULT_REGISTRY.get_species("H2S").molar_mass_g_per_mol * neutral_fraction
    henry = DEFAULT_REGISTRY.get_henry("H2S")
    hcp = henry.hcp_ref_mol_per_m3_pa * jnp.exp(
        henry.b_kelvin * (1.0 / temperature_k - 1.0 / henry.t_ref_k)
    )
    expected = molecular_sulfide / hcp / 101325.0 * 1e6

    actual = h2s_equilibrium_ppmv(total_sulfide, ph, temperature_c, 101325.0)
    assert jnp.allclose(actual, expected, rtol=1e-6)
