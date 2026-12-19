from collections.abc import Iterator, Mapping

import jax
import jax.numpy as jnp
import pytest
from process_control.feeds.bsm1_influent import BSM1_INFLUENT
from process_control.fields import Phase
from process_control.flowsheet import advance_unit
from process_control.integration_policy import finite_only_policy
from process_control.plants.activated_sludge import BSM1_LAYOUT
from process_control.plants.bsm1_totalizer import BSM1Totalizer, BSM1TotalizerState
from process_control.streams import Stream
from process_control.units.bsm1_oxygen import BSM1_PRESSURE_PA
from process_control.units.contract import unit_outlets
from process_control_benchmarks.bsm1.config import BSM1Config, RecordedTemperature, bsm1_reference_closed_loop, bsm1_supervisory_control
from process_control_benchmarks.bsm1.environment import _decision_metrics, make_bsm1_environment
from process_control_benchmarks.bsm1.model import build_bsm1_model


@pytest.fixture(scope="module", autouse=True)
def float64() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


def test_bsm1_totalizer_forwards_streams_and_integrates_stage_rates() -> None:
    """Effluent loads and energy accumulate as RK quadratures while both streams pass unchanged."""
    schema = BSM1_LAYOUT.biology.schema
    totalizer = BSM1Totalizer(
        schema,
        BSM1_LAYOUT.biology.composition_matrix(BSM1_LAYOUT.biology.kinetics_params),
        BSM1_LAYOUT.volumes,
    )
    effluent = Stream(
        flow=jnp.asarray(100.0),
        components=jnp.asarray(BSM1_INFLUENT),
        temperature_k=jnp.asarray(288.15),
        pressure_pa=jnp.asarray(BSM1_PRESSURE_PA),
        schema=schema,
        phase=Phase.LIQUID,
    )
    waste = Stream(
        flow=jnp.asarray(2.0),
        components=jnp.asarray(BSM1_INFLUENT),
        temperature_k=jnp.asarray(288.15),
        pressure_pa=jnp.asarray(BSM1_PRESSURE_PA),
        schema=schema,
        phase=Phase.LIQUID,
    )
    state = BSM1TotalizerState(
        jnp.asarray(0.0), jnp.zeros((len(schema.names),)), jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0),
        jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0), jnp.zeros((5,)), jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0),
        jnp.asarray(0.0), jnp.asarray(0.0)
    )
    handles = {f"kla_{index}": jnp.asarray(value) for index, value in enumerate((0.0, 0.0, 10.0, 10.0, 3.5), 1)}
    inputs = handles | {
        "q_a": jnp.asarray(1000.0),
        "q_r": jnp.asarray(700.0),
        "q_w": jnp.asarray(20.0),
        "influent_flow": jnp.asarray(120.0),
        "temperature": jnp.asarray(15.0),
    }
    inlets: Mapping[str, Stream] = {"effluent": effluent, "waste": waste}

    result = advance_unit(
        totalizer,
        state,
        inlets,
        inputs,
        None,
        dt=0.25,
        substeps=4,
        integrator="rk4",
        policy=finite_only_policy(),
    )

    outputs = unit_outlets(totalizer, result.state, inlets, inputs, None)
    assert jnp.array_equal(outputs["out_effluent"].components, effluent.components)
    assert outputs["out_effluent"].flow == effluent.flow
    assert jnp.array_equal(outputs["out_waste"].components, waste.components)
    assert outputs["out_waste"].flow == waste.flow
    assert jnp.allclose(result.state.effluent_flow_m3, 25.0)
    assert jnp.allclose(result.state.effluent_load_g, 25.0 * effluent.components)
    assert jnp.allclose(result.state.pumping_kwh, 0.25 * (4.0 + 5.6 + 1.0))


def test_bsm1_model_requires_float64() -> None:
    """The bound BSM1 model refuses construction when x64 is disabled."""
    with jax.enable_x64(False), pytest.raises(RuntimeError, match="float64"):
        from process_control_benchmarks.bsm1.model import build_bsm1_model

        build_bsm1_model()


def test_bsm1_decision_metrics_use_totalizer_deltas() -> None:
    """Decision performance and control means derive from accumulated interval rates."""
    start = {
        "effluent_flow_m3": jnp.asarray(5.0),
        "effluent_load_g": jnp.zeros((len(BSM1_LAYOUT.biology.schema.names),)),
        "effluent_quality_kg": jnp.asarray(1.0),
        "aeration_kwh": jnp.asarray(2.0),
        "pumping_kwh": jnp.asarray(3.0),
        "mixing_kwh": jnp.asarray(4.0),
        "waste_solids_kg": jnp.asarray(5.0),
        "limit_violation_h": jnp.asarray(0.0),
        "kla_h": jnp.zeros((5,)),
        "q_a_m3": jnp.asarray(0.0),
        "q_r_m3": jnp.asarray(0.0),
        "q_w_m3": jnp.asarray(0.0),
        "influent_flow_m3": jnp.asarray(0.0),
        "temperature_h": jnp.asarray(0.0),
        "solids_inventory_kg": jnp.asarray(10.0),
    }
    end = {
        **start,
        "effluent_flow_m3": jnp.asarray(20.0),
        "effluent_load_g": jnp.asarray(BSM1_INFLUENT) * 15.0,
        "effluent_quality_kg": jnp.asarray(2.0),
        "aeration_kwh": jnp.asarray(3.0),
        "pumping_kwh": jnp.asarray(3.5),
        "mixing_kwh": jnp.asarray(4.25),
        "waste_solids_kg": jnp.asarray(6.0),
        "limit_violation_h": jnp.asarray(0.25),
        "kla_h": jnp.asarray((0.0, 0.0, 2.5, 2.5, 1.0)),
        "q_a_m3": jnp.asarray(100.0),
        "q_r_m3": jnp.asarray(200.0),
        "q_w_m3": jnp.asarray(5.0),
        "influent_flow_m3": jnp.asarray(30.0),
        "temperature_h": jnp.asarray(3.75),
        "solids_inventory_kg": jnp.asarray(11.0),
    }

    metrics = _decision_metrics(start, end, BSM1Config())

    assert metrics["effluent_flow"] == 60.0
    assert metrics["effluent_quality"] == 96.0
    assert metrics["aeration_energy"] == 96.0
    assert metrics["pumping_energy"] == 48.0
    assert metrics["mixing_energy"] == 24.0
    assert metrics["limit_violation"] == 1.0
    assert jnp.allclose(metrics["kla"], jnp.asarray((0.0, 0.0, 10.0, 10.0, 4.0)))
    assert metrics["q_a"] == 400.0
    assert metrics["q_r"] == 800.0
    assert metrics["q_w"] == 20.0
    assert metrics["q_in"] == 120.0
    assert metrics["temperature"] == 15.0


def test_bsm1_environment_runs_one_decision_with_latched_actions() -> None:
    """The bound environment advances its configured decision intervals and returns finite metrics."""
    environment = make_bsm1_environment(BSM1Config(decision_intervals=1))
    params = environment.default_params()
    observation, state = environment.reset(jax.random.PRNGKey(0), params)
    action = jnp.asarray((10.0, 3.5, 385.0 / 24.0))

    observation, _, reward, done, info = environment.step(jax.random.PRNGKey(1), state, action, params)

    assert observation.shape == (len(environment.observation_space.low),)
    assert not done
    assert jnp.isfinite(reward)
    assert jnp.isfinite(info["effluent_quality"])


def test_reactors_sharing_an_aeration_command_follow_one_lagged_kla() -> None:
    """Reactors 3 and 4 share the kla_34 command, so both lag from 10 toward 15 h-1 together."""
    environment = make_bsm1_environment(BSM1Config(decision_intervals=1))
    params = environment.default_params()
    _, state = environment.reset(jax.random.PRNGKey(0), params)

    _, next_state, _, _, _ = environment.step(jax.random.PRNGKey(1), state, jnp.asarray((15.0, 3.5, 385.0 / 24.0)), params)

    sensors = next_state.scenario_state.last_sensors
    assert sensors["kla_4"] == sensors["kla_3"]
    assert 10.0 < sensors["kla_3"] < 15.0


def test_recorded_temperature_starts_at_the_selected_record_day() -> None:
    """A configured hourly temperature record begins at its selected day."""
    temperature = jnp.arange(48, dtype=jnp.float64) + 5.0
    environment = make_bsm1_environment(
        BSM1Config(temperature=RecordedTemperature(temperature, start_day=1), decision_intervals=1)
    )
    _, state = environment.reset(jax.random.PRNGKey(0), environment.default_params())

    assert state.scenario_state.temperature_phase == 24.0
    assert state.scenario_state.last_sensors["temperature"] == temperature[24]


def test_bsm1_supervisory_setpoints_have_preset_bounds() -> None:
    """Supervisory oxygen and nitrate actions declare the published setpoint ranges."""
    model = build_bsm1_model(bsm1_supervisory_control())
    actions = {spec.name: spec for spec in model.specs.actions}

    assert (actions["kla_5_setpoint"].low, actions["kla_5_setpoint"].high) == (0.5, 4.0)
    assert (actions["q_a_setpoint"].low, actions["q_a_setpoint"].high) == (0.0, 4.0)


def test_bsm1_reference_closed_loop_has_an_empty_action_space() -> None:
    """The no-agent reference configuration accepts an empty action vector."""
    environment = make_bsm1_environment(bsm1_reference_closed_loop())

    assert environment.action_space.shape == (0,)
