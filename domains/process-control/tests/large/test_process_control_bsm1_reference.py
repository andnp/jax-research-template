"""Bound BSM1 reference results from Alex et al. (2008), Appendices 4 and 5."""

import dataclasses
from collections.abc import Iterator

import jax
import jax.numpy as jnp
import pytest
from process_control.plants.activated_sludge import BSM1_LAYOUT
from process_control.scenarios.tabular_influent import NO_RANDOMIZATION
from process_control_benchmarks.bsm1.config import BSM1Config, Drive, Fixed, bsm1_reference_closed_loop
from process_control_benchmarks.bsm1.environment import BSM1Environment, BSM1ScenarioState, EnvState, Handle, make_bsm1_environment

STEPS_PER_DAY = 96
DRY_DAYS = 28
EVALUATION_START = 21 * STEPS_PER_DAY
EVALUATION_STOP = 28 * STEPS_PER_DAY

OPEN_LOOP_DRY = {
    "effluent_s_nh": 4.7589,
    "effluent_s_no": 8.8238,
    "effluent_tss": 12.9917,
    "effluent_tkn": 6.7448,
    "effluent_n_tot": 15.5686,
    "effluent_cod": 48.2958,
    "effluent_bod5": 2.7746,
    "effluent_quality": 6690.1066,
    "aeration_energy": 3341.3867,
    "pumping_energy": 388.17,
    "sludge_production": 2435.6901,
    "mixing_energy": 240.0,
    "operational_cost": 16148.0073,
}
CLOSED_LOOP_DRY = {
    "effluent_s_nh": 2.5392,
    "effluent_s_no": 12.4199,
    "effluent_tss": 13.0038,
    "effluent_tkn": 4.5046,
    "effluent_n_tot": 16.9245,
    "effluent_cod": 48.2201,
    "effluent_bod5": 2.7568,
    "effluent_quality": 6123.0182,
    "aeration_energy": 3698.3438,
    "pumping_energy": 241.0305,
    "sludge_production": 2440.6057,
    "mixing_energy": 240.0,
    "operational_cost": 16382.4027,
}
OPEN_LOOP_DRY_COMPLIANCE = {
    "s_nh_95": 8.8818,
    "n_tot_95": 18.5332,
    "tss_95": 15.7415,
    "n_tot_percent": 8.1845,
    "s_nh_percent": 62.5,
    "n_tot_violations": 5,
    "s_nh_violations": 7,
}
CLOSED_LOOP_DRY_COMPLIANCE = {
    "s_nh_95": 7.3902,
    "n_tot_95": 20.2693,
    "tss_95": 15.7663,
    "n_tot_percent": 18.3036,
    "s_nh_percent": 17.1131,
    "n_tot_violations": 7,
    "s_nh_violations": 5,
}
CLOSED_LOOP_STEADY_STATE = (
    (30.0, 3.2439, 1149.1683, 98.6029, 2552.1095, 151.6721, 446.9249, 0.0076964, 3.5133, 11.8312, 1.3621, 6.1775, 5.3399),
    (30.0, 1.6707, 1149.1683, 91.7032, 2552.3711, 151.5303, 448.0839, 6.0271e-05, 1.0, 12.5482, 0.78899, 5.9537, 5.5706),
    (30.0, 1.2195, 1149.1683, 69.6594, 2560.2025, 152.6873, 449.6336, 1.635, 6.2289, 7.3197, 0.8307, 4.7131, 4.8236),
    (30.0, 0.97326, 1149.1683, 54.4484, 2563.3104, 153.7108, 451.1853, 2.4745, 11.0693, 2.7825, 0.75276, 3.8403, 4.1538),
    (30.0, 0.80801, 1149.1683, 44.4828, 2562.8514, 154.163, 452.7367, 2.0, 13.5243, 0.67193, 0.6645, 3.2605, 3.8277),
)


@pytest.fixture(scope="module", autouse=True)
def float64() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


def _config(weather: str, *, closed_loop: bool) -> BSM1Config:
    profiles = ("constant", "dry", "rain", "storm")
    if weather not in profiles:
        raise ValueError(f"weather must be one of {profiles}, got {weather!r}")
    influent = dataclasses.replace(NO_RANDOMIZATION, profile_weights=tuple(float(name == weather) for name in profiles))
    if closed_loop:
        return dataclasses.replace(bsm1_reference_closed_loop(), influent=influent, sensor_noise=False)
    handles = (0.0, 0.0, 10.0, 10.0, 3.5, 55338.0 / 24.0, 18446.0 / 24.0, 385.0 / 24.0)
    drives: dict[str, Drive] = {
        name: Fixed(value)
        for name, value in zip(("kla_1", "kla_2", "kla_3", "kla_4", "kla_5", "q_a", "q_r", "q_w"), handles, strict=True)
    }
    return BSM1Config(drives=drives, influent=influent, sensor_noise=False)


def _rollout(
    environment: BSM1Environment,
    initial: tuple[jax.Array, EnvState[Handle, BSM1ScenarioState]],
    days: int,
) -> tuple[EnvState[Handle, BSM1ScenarioState], dict[str, jax.Array]]:
    params = environment.default_params()
    keys = jax.random.split(jax.random.PRNGKey(7), days * STEPS_PER_DAY)

    def body(
        state: EnvState[Handle, BSM1ScenarioState], key: jax.Array
    ) -> tuple[EnvState[Handle, BSM1ScenarioState], dict[str, jax.Array]]:
        observation, next_state, reward, done, info = environment.step(
            key, state, jnp.zeros(environment.action_space.shape), params
        )
        del observation, reward, done
        return next_state, info

    def run(state: EnvState[Handle, BSM1ScenarioState]) -> tuple[EnvState[Handle, BSM1ScenarioState], dict[str, jax.Array]]:
        return jax.lax.scan(body, state, keys)

    return jax.jit(run)(initial[1])


def _report(info: dict[str, jax.Array], start: int, end: int) -> dict[str, jax.Array]:
    window = {name: values[start:end] for name, values in info.items()}
    flow = jnp.sum(window["effluent_flow"])
    average_components = jnp.sum(window["effluent_load"], axis=0) / flow
    qualities = average_components @ BSM1_LAYOUT.biology.composition_matrix(BSM1_LAYOUT.biology.kinetics_params)
    quality_names = ("cod", "tkn", "n_tot", "tss", "bod5", "s_nh", "s_nox")
    report = {f"effluent_{name}": qualities[index] for index, name in enumerate(quality_names)}
    report["effluent_s_no"] = report["effluent_s_nox"]
    report.update({name: jnp.mean(window[name]) for name in (
        "effluent_quality", "aeration_energy", "pumping_energy", "sludge_production", "mixing_energy", "operational_cost"
    )})
    return report


def _compliance(info: dict[str, jax.Array], start: int, end: int) -> dict[str, jax.Array]:
    window = {name: values[start:end] for name, values in info.items()}
    result: dict[str, jax.Array] = {}
    for quality, limit in (("s_nh", 4.0), ("n_tot", 18.0), ("tss", 30.0)):
        values = window[f"effluent_{quality}"]
        result[f"{quality}_95"] = jnp.percentile(values, 95.0)
        above = values > limit
        result[f"{quality}_percent"] = 100.0 * jnp.mean(above)
        result[f"{quality}_violations"] = jnp.sum(above[1:] & ~above[:-1])
    return result


def _assert_reference(measured: dict[str, jax.Array], expected: dict[str, float], tolerance: float) -> None:
    for name, reference in expected.items():
        actual = float(measured[name])
        assert abs(actual - reference) < tolerance * reference, (name, actual, reference)


def test_dry_weather_open_loop_matches_appendix_4() -> None:
    """Bound open-loop daily decisions reproduce the published dry-weather week metrics."""
    environment = make_bsm1_environment(_config("dry", closed_loop=False))
    initial = environment.reset(jax.random.PRNGKey(0), environment.default_params())
    _, info = _rollout(environment, initial, DRY_DAYS)
    _assert_reference(_report(info, EVALUATION_START, EVALUATION_STOP), OPEN_LOOP_DRY, 0.005)
    compliance = _compliance(info, EVALUATION_START, EVALUATION_STOP)
    for name, reference in OPEN_LOOP_DRY_COMPLIANCE.items():
        tolerance = 0.2 if name.endswith("_percent") else 0.005 * reference
        assert abs(float(compliance[name]) - reference) < tolerance, (name, compliance[name], reference)


def test_constant_influent_closed_loop_reaches_appendix_5_steady_state() -> None:
    """The bound nitrate and oxygen controllers settle to the published reactor states."""
    environment = make_bsm1_environment(_config("constant", closed_loop=True))
    initial = environment.reset(jax.random.PRNGKey(0), environment.default_params())
    final, _ = _rollout(environment, initial, 100)
    scenario = final.scenario_state
    assert isinstance(scenario, BSM1ScenarioState)
    reactors = jnp.stack([scenario.last_sensors[f"reactor_{index}_state"] for index in range(1, 6)])

    assert jnp.allclose(reactors, jnp.asarray(CLOSED_LOOP_STEADY_STATE), rtol=0.002, atol=1e-4)


def test_dry_weather_closed_loop_matches_appendix_5() -> None:
    """From a constant-influent stabilisation, the bound closed loop reproduces Appendix 5 metrics."""
    environment = make_bsm1_environment(_config("constant", closed_loop=True))
    initial = environment.reset(jax.random.PRNGKey(0), environment.default_params())
    stabilised, _ = _rollout(environment, initial, 100)
    dry_environment = make_bsm1_environment(_config("dry", closed_loop=True))
    fresh = dry_environment.reset(jax.random.PRNGKey(3), dry_environment.default_params())[1]
    start_scenario = dataclasses.replace(
        stabilised.scenario_state,
        influent=fresh.scenario_state.influent,
        time_h=jnp.asarray(0.0),
    )
    start = dataclasses.replace(fresh, handle=stabilised.handle, scenario_state=start_scenario)
    _, info = _rollout(dry_environment, (jnp.zeros(0), start), DRY_DAYS)
    _assert_reference(_report(info, EVALUATION_START, EVALUATION_STOP), CLOSED_LOOP_DRY, 0.01)
    compliance = _compliance(info, EVALUATION_START, EVALUATION_STOP)
    for name, reference in CLOSED_LOOP_DRY_COMPLIANCE.items():
        tolerance = 1.0 if name.endswith("_percent") else 0.01 * reference
        assert abs(float(compliance[name]) - reference) < tolerance, (name, compliance[name], reference)
