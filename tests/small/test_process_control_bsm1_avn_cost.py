import dataclasses
from collections.abc import Iterator

import jax
import jax.numpy as jnp
import pytest
from process_control.benchmarks.bsm1 import BSM1Config, Observation, make_bsm1_benchmark
from process_control.benchmarks.bsm1_avn_cost import REWARD_SCALE, AvNCostScorer
from process_control.economics.de_abwag import assessed_annual_levy_eur
from process_control.plants.activated_sludge import BSM1_LAYOUT
from process_control.units.asmg1.biology import asmg1_biology
from process_control.units.asmg1.gas_exchange import asmg1_gas_exchanges
from process_control.units.asmg1.schema import ASMG1_SCHEMA


@pytest.fixture
def float64() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


def test_avn_scorer_integrates_euros_and_uses_the_plant_n2o_exchange(float64: None) -> None:
    """
    Alex et al. (2008) §6 energy, AbwAG §§4/9, Methanex, ESMA and IPCC AR6 values compose in euro units.
    """
    del float64
    reset, _ = make_bsm1_benchmark(BSM1Config(observations=(Observation("oxygen_5", 1.0),)))
    start, _ = reset(jax.random.key(0))
    zero_levy = {
        "maximum_n_ges_exceedance_percent": jnp.asarray(0.0),
        "nh4_violation_count": jnp.asarray(0),
        "n_ges_violation_count": jnp.asarray(0),
        "levy_assessment_year": jnp.asarray(2021),
        "annual_maximum_n_ges_exceedance_percent": jnp.asarray(0.0),
        "annual_n_ges_violation_count": jnp.asarray(0),
    }
    violating_levy = {
        "maximum_n_ges_exceedance_percent": jnp.asarray(10.0),
        "n_ges_violation_count": jnp.asarray(1),
        "levy_assessment_year": jnp.asarray(2021),
        "annual_maximum_n_ges_exceedance_percent": jnp.asarray(10.0),
        "annual_n_ges_violation_count": jnp.asarray(1),
    }
    other_extension = {
        **violating_levy,
        "rolling_24h_effluent_nh4": jnp.asarray(2.0),
        "rolling_24h_effluent_n_ges": jnp.asarray(16.0),
        "last_composite_nh4": jnp.asarray(2.0),
        "last_composite_n_ges": jnp.asarray(16.0),
        "last_composite_assessed": jnp.asarray(True),
        "nh4_violation_count": jnp.asarray(0),
        "n_ges_violation_count": jnp.asarray(1),
        "composite_count": jnp.asarray(1),
        "assessed_composite_count": jnp.asarray(1),
    }
    start = dataclasses.replace(start, extension_state=zero_levy)
    end = dataclasses.replace(start, extension_state=other_extension)
    components = jnp.zeros((2, len(ASMG1_SCHEMA.names)))
    components = components.at[:, ASMG1_SCHEMA.index("s_nh4")].set(2.0)
    components = components.at[:, ASMG1_SCHEMA.index("s_no2")].set(1.0)
    components = components.at[:, ASMG1_SCHEMA.index("s_no3")].set(3.0)
    components = components.at[:, ASMG1_SCHEMA.index("s_nd")].set(6.0)
    reactors = jnp.zeros((2, 5, len(ASMG1_SCHEMA.names))).at[:, :, ASMG1_SCHEMA.index("s_n2o")].set(500.0)
    record = {
        "kla": jnp.full((2, 5), 0.1),
        "effluent": components,
        "effluent_flow": jnp.ones((2,)),
        "q_a": jnp.zeros((2,)),
        "q_r": jnp.zeros((2,)),
        "q_w": jnp.zeros((2,)),
        "q_in": jnp.ones((2,)),
        "influent_n_tot": jnp.ones((2,)),
        "additional_inlet_external_carbon_flow": jnp.full((2,), 0.01),
        "reactors": reactors,
        "temperature_k": jnp.full((2,), 293.15),
        "action_do_setpoint": jnp.full((2,), 2.0),
        "action_aerated_fraction": jnp.full((2,), 0.5),
        "action_carbon_flow": jnp.full((2,), 0.01),
    }
    scorer = AvNCostScorer(
        volumes=BSM1_LAYOUT.volumes,
        schema=ASMG1_SCHEMA,
        composition_matrix=asmg1_biology().composition_matrix(asmg1_biology().kinetics_params),
        exchanges=asmg1_gas_exchanges(),
        annual_influent_flow_m3=6_000_000.0,
        interval_hours=1.0 / 60.0,
    )

    reward, info = scorer.score(record, start, end, {})

    assert info["aeration_eur"] > 0.0
    assert info["carbon_proxy_eur"] > 0.0
    assert info["n2o_eur"] > 0.0
    assert info["energy_eur"] == info["aeration_eur"] + info["pumping_eur"] + info["mixing_eur"]
    assert info["n2o_n_kg"] > 0.0
    assert info["influent_n_kg"] > 0.0
    assert info["effluent_n_ges_mg_l"] < info["effluent_tn_mg_l"]
    assert jnp.allclose(
        info["permit_levy_increment_eur"],
        assessed_annual_levy_eur(18.0, 6_000_000.0, 10.0, 1) - assessed_annual_levy_eur(18.0, 6_000_000.0, 0.0, 0),
    )
    assert jnp.allclose(reward, -REWARD_SCALE * info["total_cost_eur"])
    assert info["n2o_emission_factor"] > 0.0

    new_year = {
        **other_extension,
        "levy_assessment_year": jnp.asarray(2022),
        "annual_n_ges_violation_count": jnp.asarray(0),
        "annual_maximum_n_ges_exceedance_percent": jnp.asarray(0.0),
    }
    previous_year_state = dataclasses.replace(start, extension_state=other_extension)
    new_year_state = dataclasses.replace(start, extension_state=new_year)
    _, boundary_info = scorer.score(record, previous_year_state, new_year_state, {})
    assert boundary_info["permit_levy_increment_eur"] >= 0.0
    assert jnp.allclose(boundary_info["permit_levy_increment_eur"], 0.0)

    renewed_violation = {
        **new_year,
        "annual_n_ges_violation_count": jnp.asarray(1),
        "annual_maximum_n_ges_exceedance_percent": jnp.asarray(10.0),
    }
    _, renewed_info = scorer.score(record, new_year_state, dataclasses.replace(start, extension_state=renewed_violation), {})
    assert renewed_info["permit_levy_increment_eur"] > 0.0
