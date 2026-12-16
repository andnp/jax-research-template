"""Source-owned chemistry constants retain their published records and units."""

import jax.numpy as jnp
from process_control.chemistry.aqueous_species import AQUEOUS_SPECIES
from process_control.chemistry.constants.bates_pinching_1949 import AMMONIUM_KA, WATER_AUTOIONIZATION
from process_control.chemistry.constants.batstone_2002 import (
    CARBON_DIOXIDE_HENRY_LOG10_MOL_L_ATM,
    CARBONATE_KA1_LOG10,
    METHANE_HENRY_LOG10_MOL_L_ATM,
    REFERENCE_TEMPERATURE_K,
)
from process_control.chemistry.constants.hershey_1988 import SULFIDE_KA1
from process_control.chemistry.constants.iupac_atomic_weights import MOLAR_MASSES_G_PER_MOL
from process_control.chemistry.constants.morris_1966 import HYPOCHLOROUS_KA
from process_control.chemistry.constants.phreeqc_wateq import BISULFATE_KA
from process_control.chemistry.constants.plummer_busenberg_1982 import CARBON_DIOXIDE_STAR, CARBONATE_KA1, CARBONATE_KA2
from process_control.chemistry.constants.sander_2011 import NO_HENRY
from process_control.chemistry.constants.sander_2023 import HENRY_RECORDS


def test_iupac_aqueous_molar_masses_match_the_existing_species_values():
    """The sourced mass table preserves every current aqueous species value."""
    assert MOLAR_MASSES_G_PER_MOL == {
        "H+": 1.008,
        "OH-": 17.007,
        "Na+": 22.990,
        "Cl-": 35.45,
        "HCO3-": 61.017,
        "CO3--": 60.009,
        "H2S": 34.08,
        "HS-": 33.07,
        "HOCl": 52.46,
        "OCl-": 51.45,
        "NH4+": 18.039,
        "NH3": 17.031,
        "HSO4-": 97.07,
        "SO4--": 96.06,
        "CO2": 44.009,
        "O2": 31.998,
        "N2O": 44.013,
        "N2": 28.014,
        "NO": 30.006,
        "CH4": 16.043,
        "H2O": 18.015,
        "ClO3-": 83.45,
        "S2O3--": 112.13,
        "S8(s)": 256.48,
    }


def test_aqueous_species_records_preserve_order_and_provenance():
    """The default species order and source metadata remain stable for registry assembly."""
    assert tuple(species.name for species in AQUEOUS_SPECIES) == tuple(MOLAR_MASSES_G_PER_MOL)
    assert all(species.sources == AQUEOUS_SPECIES[0].sources for species in AQUEOUS_SPECIES)
    assert AQUEOUS_SPECIES[0].sources[0].doi == "10.1515/pac-2019-0603"


def test_bates_pinching_water_and_ammonium_equations():
    """Water Kw and ammonium Ka retain the Bates-Pinching coefficient forms."""
    temperature_k = jnp.array([273.15, 298.15, 323.15])
    expected_kw = 6.0875 - 0.017060 * temperature_k - 4470.99 / temperature_k
    expected_ammonium = 0.6322 - 0.001225 * temperature_k - 2835.76 / temperature_k

    assert jnp.allclose(WATER_AUTOIONIZATION.evaluate(temperature_k).value, expected_kw)
    assert jnp.allclose(AMMONIUM_KA.evaluate(temperature_k).value, expected_ammonium)
    assert (WATER_AUTOIONIZATION.t_min_k, WATER_AUTOIONIZATION.t_max_k) == (273.15, 323.15)
    assert (AMMONIUM_KA.t_min_k, AMMONIUM_KA.t_max_k) == (273.15, 323.15)


def test_plummer_busenberg_carbonate_records_and_pool():
    """The carbonate ladder and CO2-star pool retain their sourced conventions."""
    temperature_k = jnp.array([273.15, 298.15, 363.15])
    expected_ka1 = -356.3094 - 0.06091964 * temperature_k + 21834.37 / temperature_k
    expected_ka1 += 126.8339 * jnp.log10(temperature_k) - 1684915.0 / temperature_k**2
    expected_ka2 = -107.8871 - 0.03252849 * temperature_k + 5151.79 / temperature_k
    expected_ka2 += 38.92561 * jnp.log10(temperature_k) - 563713.9 / temperature_k**2

    assert jnp.allclose(CARBONATE_KA1.evaluate(temperature_k).value, expected_ka1)
    assert jnp.allclose(CARBONATE_KA2.evaluate(temperature_k).value, expected_ka2)
    assert (CARBON_DIOXIDE_STAR.name, CARBON_DIOXIDE_STAR.charge, CARBON_DIOXIDE_STAR.conserved_element) == (
        "CO2_star",
        0,
        "C",
    )


def test_hershey_sulfide_constant_matches_the_cited_expression():
    """The H2S dissociation fit retains its coefficients and fitted range."""
    temperature_k = jnp.array([273.15, 298.15, 318.15])
    expected = 98.080 - 5765.4 / temperature_k - 15.0455 * jnp.log(temperature_k)

    assert jnp.allclose(SULFIDE_KA1.evaluate(temperature_k).value, expected)
    assert (SULFIDE_KA1.t_min_k, SULFIDE_KA1.t_max_k) == (273.15, 318.15)


def test_morris_hypochlorous_constant_matches_equation_13():
    """The HOCl dissociation fit retains the Morris coefficients and range."""
    temperature_k = jnp.array([273.15, 298.15, 308.15])
    expected = 10.0686 - 0.0253 * temperature_k - 3000.0 / temperature_k

    assert jnp.allclose(HYPOCHLOROUS_KA.evaluate(temperature_k).value, expected)
    assert (HYPOCHLOROUS_KA.t_min_k, HYPOCHLOROUS_KA.t_max_k) == (273.15, 308.15)


def test_phreeqc_bisulfate_association_is_reversed_for_dissociation():
    """The database association fit retains the reversed Ka coefficient signs."""
    temperature_k = jnp.array([273.15, 298.15, 323.15])
    expected = 56.889 - 0.006473 * temperature_k - 2307.9 / temperature_k - 19.8858 * jnp.log10(temperature_k)

    assert jnp.allclose(BISULFATE_KA.evaluate(temperature_k).value, expected)
    assert "provisional range" in BISULFATE_KA.quantity


def test_sander_2023_henry_rows_preserve_values_units_and_keys():
    """The compilation rows retain their Hcp basis, B coefficients, ranges and species keys."""
    expected = (
        ("H2S", 1.0e-3, 2100.0),
        ("CO2", 3.4e-4, 2300.0),
        ("O2", 1.3e-5, 1500.0),
        ("N2O", 2.4e-4, 2600.0),
        ("N2", 6.4e-6, 1300.0),
        ("NH3", 5.9e-1, 4200.0),
        ("CH4", 1.4e-5, 1600.0),
    )
    actual = tuple((row.species, row.hcp_ref_mol_per_m3_pa, row.b_kelvin) for row in HENRY_RECORDS)

    assert actual == expected
    assert all((row.guard_t_min_k, row.guard_t_max_k) == (278.15, 308.15) for row in HENRY_RECORDS)
    assert all(row.sources[0].doi == "10.5194/acp-23-10901-2023" for row in HENRY_RECORDS)
    assert all(
        row.sources[1].url is not None and "henrys-law.org/henry/casrn/" in row.sources[1].url for row in HENRY_RECORDS
    )


def test_jpl_nitric_oxide_henry_record_is_separate():
    """The corrected NO record stays on its JPL source and measured values."""
    assert (NO_HENRY.species, NO_HENRY.hcp_ref_mol_per_m3_pa, NO_HENRY.b_kelvin) == ("NO", 1.9e-5, 1600.0)
    assert (NO_HENRY.guard_t_min_k, NO_HENRY.guard_t_max_k) == (278.15, 308.15)
    assert NO_HENRY.sources[1].venue == "JPL Publication 10-6, Evaluation No. 17"


def test_batstone_constants_use_shared_van_t_hoff_with_the_expected_drift():
    """ADM1 reference values remain exact while CODATA R changes the temperature slope slightly."""
    temperature_k = jnp.array([293.15, REFERENCE_TEMPERATURE_K, 313.15])
    old_r = 8.3145
    old_log_ka = -6.35 - 7646.0 / (old_r * jnp.log(10.0)) * (1.0 / temperature_k - 1.0 / REFERENCE_TEMPERATURE_K)
    old_ch4 = 0.0014 * jnp.exp(14240.0 / old_r * (1.0 / temperature_k - 1.0 / REFERENCE_TEMPERATURE_K))
    old_co2 = 0.035 * jnp.exp(19410.0 / old_r * (1.0 / temperature_k - 1.0 / REFERENCE_TEMPERATURE_K))
    new_ch4 = 10.0**METHANE_HENRY_LOG10_MOL_L_ATM(temperature_k)
    new_co2 = 10.0**CARBON_DIOXIDE_HENRY_LOG10_MOL_L_ATM(temperature_k)

    assert jnp.allclose(CARBONATE_KA1_LOG10(temperature_k)[1], -6.35)
    assert jnp.allclose(new_ch4[1], 0.0014)
    assert jnp.allclose(new_co2[1], 0.035)
    assert jnp.max(jnp.abs(CARBONATE_KA1_LOG10(temperature_k) - old_log_ka)) < 1e-6
    assert jnp.max(jnp.abs(new_ch4 / old_ch4 - 1.0)) < 2e-6
    assert jnp.max(jnp.abs(new_co2 / old_co2 - 1.0)) < 2e-6
