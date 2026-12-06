"""BSM1 reference results of Alex et al. (2008), Appendices 4 and 5, reproduced by the configurable benchmark.

https://www2.iea.lth.se/publications/Reports/LTH-IEA-7229.pdf
"""

import dataclasses
from collections.abc import Iterator, Mapping

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from process_control.benchmarks.bsm1 import (
    BSM1_OPEN_LOOP_REACTORS,
    BSM1State,
    OperatingPoint,
    StepFn,
    bsm1_reference_closed_loop,
    make_bsm1_benchmark,
)
from process_control.benchmarks.bsm1_metrics import evaluate
from process_control.control_slots.loop import Loop
from process_control.control_slots.sources import Fixed, Source
from process_control.feeds.bsm1_profiles import bsm1_influent_profiles
from process_control.fields import Phase
from process_control.integration_records import AdvanceStatus
from process_control.kinetics import ZERO_CELSIUS
from process_control.plants.activated_sludge import BSM1_LAYOUT, activated_sludge_flowsheet, settled_state
from process_control.streams import Stream
from process_control.units.asm1 import ASM1_SCHEMA
from process_control.units.bsm1_oxygen import BSM1_PRESSURE_PA

STEPS_PER_DAY = 96
# The reference evaluates days 7-14 of a dry-weather run that itself starts from 14 dry days.
DRY_DAYS = 28
EVALUATION = slice(21 * STEPS_PER_DAY, 28 * STEPS_PER_DAY)

# Appendix 4, open loop, dry weather: flow-weighted effluent averages (g/m³) and indices (per day).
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
# Appendix 4, open loop, dry weather: 95th percentiles (g/m³), percent of time above and crossings of the limits.
OPEN_LOOP_DRY_COMPLIANCE = {
    "s_nh_95": 8.8818,
    "n_tot_95": 18.5332,
    "tss_95": 15.7415,
    "n_tot_percent": 8.1845,
    "s_nh_percent": 62.5,
    "n_tot_violations": 5,
    "s_nh_violations": 7,
}
# Appendix 5, closed loop, dry weather.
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
CLOSED_LOOP_DRY_COMPLIANCE = {
    "s_nh_95": 7.3902,
    "n_tot_95": 20.2693,
    "tss_95": 15.7663,
    "n_tot_percent": 18.3036,
    "s_nh_percent": 17.1131,
    "n_tot_violations": 7,
    "s_nh_violations": 5,
}
# Appendix 5, closed-loop steady state under constant influent and ideal sensors: reactors 1-5.
CLOSED_LOOP_STEADY_STATE = (
    (30.0, 3.2439, 1149.1683, 98.6029, 2552.1095, 151.6721, 446.9249, 0.0076964, 3.5133, 11.8312, 1.3621, 6.1775, 5.3399),
    (30.0, 1.6707, 1149.1683, 91.7032, 2552.3711, 151.5303, 448.0839, 6.0271e-05, 1.0, 12.5482, 0.78899, 5.9537, 5.5706),
    (30.0, 1.2195, 1149.1683, 69.6594, 2560.2025, 152.6873, 449.6336, 1.635, 6.2289, 7.3197, 0.8307, 4.7131, 4.8236),
    (30.0, 0.97326, 1149.1683, 54.4484, 2563.3104, 153.7108, 451.1853, 2.4745, 11.0693, 2.7825, 0.75276, 3.8403, 4.1538),
    (30.0, 0.80801, 1149.1683, 44.4828, 2562.8514, 154.163, 452.7367, 2.0, 13.5243, 0.67193, 0.6645, 3.2605, 3.8277),
)
# Open loop is deterministic, so only the 15-minute sampling of the reference evaluation separates the two.
OPEN_LOOP_RTOL = 0.005
# Closed loop adds sensor noise drawn differently from the reference's noise file; the controllers average
# it out over the week, leaving differences an order of magnitude below this.
CLOSED_LOOP_RTOL = 0.01
# Percent of time above a limit, in percentage points: one 15-minute sample of the week is 0.15, and the
# closed loop's different noise realisation moves a few samples across the limits.
OPEN_LOOP_PERCENT_ATOL = 0.2
CLOSED_LOOP_PERCENT_ATOL = 1.0


@pytest.fixture(scope="module", autouse=True)
def float64() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


def _run(step: StepFn, state: BSM1State, days: int) -> tuple[BSM1State, dict[str, jax.Array]]:
    def body(current: BSM1State, key: jax.Array) -> tuple[BSM1State, dict[str, jax.Array]]:
        current, _, _, _, info = step(current, jnp.zeros(0), key)
        return current, info

    def run(start: BSM1State) -> tuple[BSM1State, dict[str, jax.Array]]:
        return jax.lax.scan(body, start, jax.random.split(jax.random.key(7), days * STEPS_PER_DAY))

    return jax.jit(run)(state)


def _evaluate(info: Mapping[str, jax.Array]) -> dict[str, float]:
    """The reference's effluent averages and indices over the evaluation week."""
    report = evaluate(info, EVALUATION.start, EVALUATION.stop)
    effluent = {f"effluent_{quality}": float(value) for quality, value in report.effluent.items()}
    return effluent | {name: float(value) for name, value in report.indices.items()}


def _compliance(info: Mapping[str, jax.Array]) -> dict[str, float]:
    """The reference's effluent violation statistics over the evaluation week."""
    report = evaluate(info, EVALUATION.start, EVALUATION.stop)
    return {
        **{f"{quality}_95": float(value) for quality, value in report.percentile_95.items()},
        **{f"{quality}_percent": float(report.percent_time_above_limit[quality]) for quality in ("n_tot", "s_nh")},
        **{f"{quality}_violations": float(report.violations[quality]) for quality in ("n_tot", "s_nh")},
    }


def _assert_complies_like(measured: Mapping[str, float], reference: Mapping[str, float], rtol: float, percent_atol: float) -> None:
    for name, value in reference.items():
        if name.endswith("_95"):
            assert abs(measured[name] - value) < rtol * value, (name, measured[name], value)
        elif name.endswith("_percent"):
            assert abs(measured[name] - value) < percent_atol, (name, measured[name], value)
        else:
            assert measured[name] == value, (name, measured[name], value)


def _array(value: object) -> jax.Array:
    assert isinstance(value, jax.Array)
    return value


def _relative_errors(measured: Mapping[str, float], reference: Mapping[str, float]) -> dict[str, float]:
    return {name: abs(measured[name] - value) / value for name, value in reference.items()}


class TestOpenLoop:
    def test_dry_weather_matches_appendix_4(self) -> None:
        """Every handle at the open-loop point, the dry-weather week reproduces the open-loop effluent, cost and violation report."""
        drives: dict[str, Source | Loop] = {name: Fixed(value) for name, value in OperatingPoint().values().items()}
        config = dataclasses.replace(bsm1_reference_closed_loop("dry"), drives=drives, drive_sensors={})
        reset, step = make_bsm1_benchmark(config)

        _, info = _run(step, reset(jax.random.key(0))[0], DRY_DAYS)

        errors = _relative_errors(_evaluate(info), OPEN_LOOP_DRY)
        assert max(errors.values()) < OPEN_LOOP_RTOL, errors
        _assert_complies_like(_compliance(info), OPEN_LOOP_DRY_COMPLIANCE, OPEN_LOOP_RTOL, OPEN_LOOP_PERCENT_ATOL)

    def test_constant_influent_settles_to_tables_6_to_8_from_anywhere(self) -> None:
        """From a uniform plant, 150 days of the stabilisation influent reach the published open-loop steady state."""
        flowsheet = activated_sludge_flowsheet(BSM1_LAYOUT)
        constant = bsm1_influent_profiles()["constant"]
        influent = Stream(
            flow=jnp.array(constant.flow[0]),
            components=jnp.array(constant.components[0]),
            temperature_k=jnp.array(constant.temperature[0] + ZERO_CELSIUS),
            pressure_pa=jnp.array(BSM1_PRESSURE_PA),
            schema=ASM1_SCHEMA,
            phase=Phase.LIQUID,
        )
        inlets = {"influent": influent}
        signals = {name: jnp.asarray(value) for name, value in OperatingPoint().values().items() if name != "q_w"}
        signals |= {"q_underflow": signals["q_r"] + 385.0 / 24.0, "temperature": jnp.array(15.0), "temperature_k": jnp.array(288.15)}
        uniform = jnp.tile(jnp.array([30.0, 5.0, 1000.0, 100.0, 2000.0, 100.0, 400.0, 1.0, 5.0, 5.0, 1.0, 5.0, 5.0]), (5, 1))
        start = settled_state(BSM1_LAYOUT, uniform, jnp.full(10, 1000.0))

        def hour(_: int, carry: tuple[Mapping[str, object], jax.Array]) -> tuple[Mapping[str, object], jax.Array]:
            result = flowsheet.advance(carry[0], inlets, signals, jnp.array(1.0), 240, flowsheet.initial_context({}))
            return result.state, carry[1] & (result.status == AdvanceStatus.SUCCESS)

        def settle(state: Mapping[str, object]) -> tuple[Mapping[str, object], jax.Array]:
            return jax.lax.fori_loop(0, 150 * 24, hour, (state, jnp.array(True)))

        end, succeeded = jax.jit(settle)(start)

        assert bool(succeeded)

        reactors = jnp.stack([_array(end[name]) for name in BSM1_LAYOUT.reactors])
        assert jnp.allclose(reactors, jnp.array(BSM1_OPEN_LOOP_REACTORS), rtol=0.002, atol=1e-4)


@pytest.fixture(scope="module")
def stabilised(float64: None) -> BSM1State:
    """The default closed loop after 100 days of constant influent with ideal sensors."""
    reset, step = make_bsm1_benchmark(bsm1_reference_closed_loop("constant", sensor_noise=False))
    end, _ = _run(step, reset(jax.random.key(0))[0], 100)
    return end


class TestClosedLoop:
    def test_stabilisation_reaches_the_closed_loop_steady_state(self, stabilised: BSM1State) -> None:
        """The default controllers settle the plant at the closed-loop steady state of Appendix 5."""
        reactors = jnp.stack([stabilised.plant[name] for name in BSM1_LAYOUT.reactors])

        assert jnp.allclose(reactors, jnp.array(CLOSED_LOOP_STEADY_STATE), rtol=0.002, atol=1e-4)

    def test_dry_weather_matches_appendix_5(self, stabilised: BSM1State) -> None:
        """From the stabilised plant, the noisy dry-weather week reproduces the closed-loop effluent, cost and violation report."""
        reset, step = make_bsm1_benchmark(bsm1_reference_closed_loop("dry"))
        fresh, _ = reset(jax.random.key(3))
        start = dataclasses.replace(
            stabilised,
            influent=fresh.influent,
            time=fresh.time,
            controller_sensors={
                name: dataclasses.replace(sensor, noise_key=fresh.controller_sensors[name].noise_key)
                for name, sensor in stabilised.controller_sensors.items()
            },
        )

        _, info = _run(step, start, DRY_DAYS)

        errors = _relative_errors(_evaluate(info), CLOSED_LOOP_DRY)
        assert max(errors.values()) < CLOSED_LOOP_RTOL, errors
        _assert_complies_like(_compliance(info), CLOSED_LOOP_DRY_COMPLIANCE, CLOSED_LOOP_RTOL, CLOSED_LOOP_PERCENT_ATOL)
        assert np.allclose(np.mean(np.asarray(info["q_a"][EVALUATION])) * 24.0, 18610.0822, rtol=0.01)
        assert np.allclose(np.mean(np.asarray(info["kla"][EVALUATION, 4])) * 24.0, 144.1219, rtol=0.01)
