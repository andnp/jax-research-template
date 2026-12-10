"""Tests for the gas-liquid contactor module."""

import math

import jax.numpy as jnp
import pytest
from process_control.chemistry.aqueous import DEFAULT_REGISTRY
from process_control.chemistry.speciation import fractions
from process_control.gas_transfer.kremser import kremser_fraction
from process_control.units.h2s_scrubber.contactor import ContactorParams, ContactorResult, GasInlet, co2_absorption_mol_per_h, compute_removal, h2s_equilibrium_ppmv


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


def _removal(
    gas: GasInlet,
    params: ContactorParams,
    oxidant: float = 5.0,
    alkalinity: float = 3.0,
    recirc_flow: float = 50.0,
    ph: float = 9.8,
    sulfide: float = 1.0,
    liquid_temperature: float = 25.0,
) -> ContactorResult:
    return compute_removal(
        gas,
        oxidant=jnp.array(oxidant),
        alkalinity=jnp.array(alkalinity),
        recirc_flow=jnp.array(recirc_flow),
        ph=jnp.array(ph),
        sulfide=jnp.array(sulfide),
        liquid_temperature_c=jnp.array(liquid_temperature),
        params=params,
    )


def _ntu(params: ContactorParams, gas_flow: float, recirc_flow: float, oxidant: float, alkalinity: float):
    enhancement = 1.0 + oxidant / params.oxidant_enhancement_conc + alkalinity / params.alkalinity_enhancement_conc
    return (
        params.ntu_ref
        * (gas_flow / params.nominal_gas_flow) ** params.gas_flow_exponent
        * (recirc_flow / params.nominal_recirc) ** params.liquid_flow_exponent
        * enhancement
        / (enhancement + params.liquid_resistance)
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


def test_clean_liquid_outlet_decays_with_transfer_units_at_any_temperature(params: ContactorParams):
    """With no dissolved sulfide there is no back-pressure, so outlet = y_in * exp(-NTU) regardless of temperature."""
    expected = 50.0 * math.exp(-_ntu(params, 500.0, 50.0, 5.0, 3.0))
    for temperature in (5.0, 25.0, 40.0):
        gas = GasInlet(gas_flow=jnp.array(500.0), h2s_ppm=jnp.array(50.0), temperature=jnp.array(temperature))
        result = _removal(gas, params, sulfide=0.0)
        assert float(result.outlet_h2s_ppm) == pytest.approx(expected, rel=1e-4)


def test_outlet_never_below_equilibrium_while_absorbing(params: ContactorParams, nominal_gas: GasInlet):
    """The liquid's back-pressure is a floor on the outlet when the inlet exceeds it."""
    result = _removal(nominal_gas, params, ph=9.0, sulfide=5.0)
    y_star = h2s_equilibrium_ppmv(jnp.array(5.0), jnp.array(9.0), nominal_gas.temperature, params.pressure_pa)
    assert float(y_star) < float(nominal_gas.h2s_ppm)
    assert float(result.outlet_h2s_ppm) >= float(y_star)
    assert float(result.sulfide_load) > 0.0


def test_higher_oxidant_improves_removal_when_scarce(params: ContactorParams, nominal_gas: GasInlet):
    low = _removal(nominal_gas, params, oxidant=0.2, alkalinity=0.2)
    high = _removal(nominal_gas, params, oxidant=3.0, alkalinity=0.2)
    assert float(high.removal_efficiency) > float(low.removal_efficiency)


def test_higher_alkalinity_improves_removal_when_scarce(params: ContactorParams, nominal_gas: GasInlet):
    low = _removal(nominal_gas, params, oxidant=0.2, alkalinity=0.2)
    high = _removal(nominal_gas, params, oxidant=0.2, alkalinity=2.0)
    assert float(high.removal_efficiency) > float(low.removal_efficiency)


def test_higher_gas_flow_reduces_removal(params: ContactorParams):
    low_flow = GasInlet(gas_flow=jnp.array(200.0), h2s_ppm=jnp.array(50.0), temperature=jnp.array(25.0))
    high_flow = GasInlet(gas_flow=jnp.array(800.0), h2s_ppm=jnp.array(50.0), temperature=jnp.array(25.0))

    r_low = _removal(low_flow, params)
    r_high = _removal(high_flow, params)
    assert float(r_low.removal_efficiency) > float(r_high.removal_efficiency)


def test_higher_recirc_improves_removal(params: ContactorParams, nominal_gas: GasInlet):
    low = _removal(nominal_gas, params, recirc_flow=10.0)
    high = _removal(nominal_gas, params, recirc_flow=100.0)
    assert float(high.removal_efficiency) > float(low.removal_efficiency)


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
    result = _removal(clean_gas, params, oxidant=0.0, recirc_flow=50.0, ph=5.0, sulfide=20.0)
    stripped_g_per_h = -float(result.sulfide_load) * 60.0 / 1000.0
    supply_g_per_h = 50.0 * 20.0
    assert stripped_g_per_h == pytest.approx(supply_g_per_h, rel=1e-2)
    assert stripped_g_per_h <= supply_g_per_h
    assert float(result.equilibration_flow) == pytest.approx(50.0, rel=1e-2)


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
    # With a clean liquid both runs remove the same fraction, so the load
    # ratio is the density-factor ratio alone: 0°C molar volume is smaller.
    density_ratio = 293.15 / 273.15
    assert float(cold.sulfide_load) / float(warm.sulfide_load) == pytest.approx(density_ratio, rel=1e-3)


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
    warm = _removal(nominal_gas, params, oxidant=0.0, alkalinity=0.0, ph=9.0, sulfide=20.0, liquid_temperature=25.0)
    cold = _removal(nominal_gas, params, oxidant=0.0, alkalinity=0.0, ph=9.0, sulfide=20.0, liquid_temperature=3.0)
    assert float(cold.removal_efficiency) < float(warm.removal_efficiency)


def test_gas_temperature_alone_leaves_h2s_equilibrium_unchanged():
    """With ample transfer units the outlet reaches the liquid's equilibrium, so it must not move when only the gas temperature changes."""
    deep_column = ContactorParams(ntu_ref=1e3)
    equilibrium = h2s_equilibrium_ppmv(jnp.array(1.0), jnp.array(9.8), jnp.array(25.0), deep_column.pressure_pa)
    for gas_temperature in (5.0, 40.0):
        gas = GasInlet(gas_flow=jnp.array(500.0), h2s_ppm=jnp.array(50.0), temperature=jnp.array(gas_temperature))
        result = _removal(gas, deep_column, oxidant=0.0, alkalinity=0.0, ph=9.8, sulfide=1.0, liquid_temperature=25.0)
        assert float(result.outlet_h2s_ppm) == pytest.approx(float(equilibrium), rel=1e-3)


class TestCo2Absorption:
    def test_hydroxide_enhances_uptake_without_exceeding_the_inlet_supply(self):
        """More OH- absorbs more CO2, but never more than the gas brings in."""
        params = ContactorParams()
        inlet = 500.0 * 101325.0 / (8.314462618 * 298.15) * 420e-6
        uptakes = [
            float(co2_absorption_mol_per_h(jnp.array(500.0), jnp.array(420.0), jnp.array(oh), jnp.array(0.0), jnp.array(25.0), jnp.array(25.0), params))
            for oh in (0.01, 1.0, 100.0)
        ]
        assert uptakes[0] < uptakes[1] < uptakes[2] <= inlet

    def test_no_inlet_co2_absorbs_nothing(self):
        """Uptake scales with the inlet CO2."""
        assert float(co2_absorption_mol_per_h(jnp.array(500.0), jnp.array(0.0), jnp.array(1.0), jnp.array(0.0), jnp.array(25.0), jnp.array(25.0), ContactorParams())) == 0.0

    def test_dissolved_co2_back_pressure_slows_then_reverses_uptake(self):
        """Liquid CO2(aq) exerts a Henry's-law back-pressure: none at zero, no transfer at equilibrium, stripping above it."""
        params = ContactorParams()
        hcp = 3.3e-4  # mol/(m3 Pa) near 25 C, so 420 ppmv balances about 0.014 mol/m3
        equilibrium = 420e-6 * 101325.0 * hcp

        def uptake(dissolved: float):
            return float(co2_absorption_mol_per_h(jnp.array(500.0), jnp.array(420.0), jnp.array(1.0), jnp.array(dissolved), jnp.array(25.0), jnp.array(25.0), params))

        assert uptake(0.0) > uptake(0.5 * equilibrium) > 0.0
        assert uptake(4.0 * equilibrium) < 0.0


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
