"""Daily BSM1 evaluation windows over bound-environment decision integrals."""

import dataclasses
from collections.abc import Iterator

import jax
import jax.numpy as jnp
import pytest
from process_control.benchmarks.bsm1_measurements import stream_qualities
from process_control.benchmarks.bsm1_metrics import EffluentLimits, evaluate
from process_control.plants.activated_sludge import BSM1_LAYOUT
from process_control.scenarios.tabular_influent import NO_RANDOMIZATION
from process_control_benchmarks.bsm1.config import BSM1Config, Fixed
from process_control_benchmarks.bsm1.environment import BSM1ScenarioState, EnvState, Handle, make_bsm1_environment

STEPS_PER_DAY = 96
WINDOW = (STEPS_PER_DAY // 2, STEPS_PER_DAY)


@pytest.fixture(scope="module", autouse=True)
def float64() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


@pytest.fixture(scope="module")
def dry_day(float64: None) -> dict[str, jax.Array]:
    """One open-loop dry day from the published BSM1 initial state."""
    influent = dataclasses.replace(NO_RANDOMIZATION, profile_weights=(0.0, 1.0, 0.0, 0.0))
    handles = (0.0, 0.0, 10.0, 10.0, 3.5, 55338.0 / 24.0, 18446.0 / 24.0, 385.0 / 24.0)
    names = ("kla_1", "kla_2", "kla_3", "kla_4", "kla_5", "q_a", "q_r", "q_w")
    config = BSM1Config(
        drives=dict(zip(names, map(Fixed, handles), strict=True)),
        influent=influent,
        sensor_noise=False,
    )
    environment = make_bsm1_environment(config)
    params = environment.default_params()
    _, start = environment.reset(jax.random.key(0), params)
    keys = jax.random.split(jax.random.key(1), STEPS_PER_DAY)

    def body(state: EnvState[Handle, BSM1ScenarioState], key: jax.Array):
        _, next_state, _, _, info = environment.step(key, state, jnp.zeros(0), params)
        return next_state, info

    def run(state: EnvState[Handle, BSM1ScenarioState]) -> dict[str, jax.Array]:
        return jax.lax.scan(body, state, keys)[1]

    return jax.jit(run)(start)


def _window(info: dict[str, jax.Array], name: str) -> jax.Array:
    return info[name][slice(*WINDOW)]


class TestAverages:
    def test_effluent_averages_are_flow_weighted(self, dry_day: dict[str, jax.Array]) -> None:
        """The BSM1 evaluation utility weights interval-integrated loads by interval-integrated flow."""
        report = evaluate(dry_day, *WINDOW)
        flow = _window(dry_day, "effluent_flow")
        average_components = jnp.sum(_window(dry_day, "effluent_load"), axis=0) / jnp.sum(flow)
        composition = BSM1_LAYOUT.biology.composition_matrix(BSM1_LAYOUT.biology.kinetics_params)
        expected = stream_qualities(average_components, composition, BSM1_LAYOUT.biology.schema)

        for quality in ("s_nh", "s_no", "s_nox", "tss", "tkn", "n_tot", "cod", "bod5"):
            assert jnp.allclose(report.effluent[quality], expected[quality], rtol=1e-9), quality

    def test_indices_average_the_window(self, dry_day: dict[str, jax.Array]) -> None:
        """EQ, energy, SP and OCI over the evaluation window are means of decision indices."""
        report = evaluate(dry_day, *WINDOW)
        indices = report.indices
        expected_oci = indices["aeration_energy"] + indices["pumping_energy"] + 5.0 * indices["sludge_production"] + indices["mixing_energy"]

        assert jnp.allclose(indices["effluent_quality"], jnp.mean(_window(dry_day, "effluent_quality")))
        assert jnp.allclose(indices["operational_cost"], expected_oci)

    def test_window_selects_the_evaluated_steps(self, dry_day: dict[str, jax.Array]) -> None:
        """The report uses only the per-decision EQ values inside each requested window."""
        night = evaluate(dry_day, 0, STEPS_PER_DAY // 2)
        day = evaluate(dry_day, *WINDOW)

        assert jnp.allclose(night.indices["effluent_quality"], jnp.mean(dry_day["effluent_quality"][: STEPS_PER_DAY // 2]))
        assert jnp.allclose(day.indices["effluent_quality"], jnp.mean(dry_day["effluent_quality"][WINDOW[0] : WINDOW[1]]))


class TestLimitCompliance:
    def test_reports_every_table_9_limit(self, dry_day: dict[str, jax.Array]) -> None:
        """Compliance covers all five Table 9 limits and publishes the three 95th percentiles."""
        report = evaluate(dry_day, *WINDOW)

        assert set(report.percent_time_above_limit) == {name for name, _ in EffluentLimits().items()}
        assert set(report.violations) == {name for name, _ in EffluentLimits().items()}
        assert set(report.percentile_95) == {"s_nh", "n_tot", "tss"}

    def test_percentile_is_in_the_upper_tail(self, dry_day: dict[str, jax.Array]) -> None:
        """The ammonia 95th percentile lies above its median and at or below its maximum."""
        ammonia = _window(dry_day, "effluent_s_nh")
        report = evaluate(dry_day, *WINDOW)

        assert jnp.median(ammonia) <= report.percentile_95["s_nh"] <= jnp.max(ammonia)
