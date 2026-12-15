"""Long bound BSM1 controller preset rollouts."""

import dataclasses
from collections.abc import Iterator

import jax
import jax.numpy as jnp
import pytest
from process_control.scenarios.tabular_influent import NO_RANDOMIZATION, InfluentRandomization, Uniform
from process_control_benchmarks.bsm1.config import (
    BSM1Config,
    bsm1_combined_control,
    bsm1_recycle_control,
    bsm1_reference_closed_loop,
    bsm1_sludge_control,
    bsm1_supervisory_control,
)
from process_control_benchmarks.bsm1.environment import BSM1ScenarioState, EnvState, Handle, make_bsm1_environment

STEPS_PER_DAY = 96
CONSTANT_INFLUENT = dataclasses.replace(NO_RANDOMIZATION, profile_weights=(1.0, 0.0, 0.0, 0.0))
Q0 = 18446.0 / 24.0
OBSERVATION_INDEX = {
    "oxygen_3": 0,
    "oxygen_5": 2,
    "s_nox_2": 3,
    "s_nox_5": 4,
    "s_nh_5": 5,
    "effluent_s_nh": 6,
    "mlss": 10,
    "underflow_tss": 11,
    "blanket_height": 12,
}
type Rollout = tuple[EnvState[Handle, BSM1ScenarioState], tuple[jax.Array, jax.Array, dict[str, jax.Array]]]


@pytest.fixture(scope="module", autouse=True)
def float64() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


def _rollout(
    config: BSM1Config,
    actions: jax.Array,
    steps: int = STEPS_PER_DAY,
    states: EnvState[Handle, BSM1ScenarioState] | None = None,
    influent: InfluentRandomization = CONSTANT_INFLUENT,
):
    environment = make_bsm1_environment(dataclasses.replace(config, influent=influent, sensor_noise=False))
    params = environment.default_params()
    if states is None:
        _, start = environment.reset(jax.random.key(0), params)

        def repeat(leaf: jax.Array) -> jax.Array:
            return jnp.stack([leaf] * actions.shape[0])

        states = jax.tree.map(repeat, start)
    keys = jax.random.split(jax.random.key(1), steps)

    def run(action: jax.Array, state: EnvState[Handle, BSM1ScenarioState]):
        def body(current: EnvState[Handle, BSM1ScenarioState], key: jax.Array):
            observation, next_state, reward, _, info = environment.step(key, current, action, params)
            return next_state, (observation, reward, info)

        return jax.lax.scan(body, state, keys)

    return jax.jit(jax.vmap(run))(actions, states)


def _late_mean(rollout: Rollout, row: int, quantity: str) -> jax.Array:
    observations, _, _ = rollout[1]
    scale = (
        10.0
        if quantity.startswith("oxygen")
        else 20.0
        if quantity in {"s_nox_2", "s_nox_5", "s_nh_5", "effluent_s_nh"}
        else 10000.0
        if quantity in {"mlss", "underflow_tss"}
        else 4.0
        if quantity == "blanket_height"
        else 1.0
    )
    return jnp.mean(observations[row, -STEPS_PER_DAY // 4 :, OBSERVATION_INDEX[quantity]]) * scale


class TestRecycleControl:
    def test_internal_recycle_returns_nitrate_to_the_anoxic_zone(self) -> None:
        """A larger agent-set Qa raises reactor 2 nitrate and costs more pumping energy."""
        config = bsm1_recycle_control()
        actions = jnp.array([[92230.0 / 24.0, Q0], [5000.0 / 24.0, Q0]])
        rollout = _rollout(config, actions)

        assert tuple(spec.name for spec in make_bsm1_environment(config).model.specs.actions) == ("q_a", "q_r")
        assert _late_mean(rollout, 0, "s_nox_2") > _late_mean(rollout, 1, "s_nox_2") + 1.0
        assert jnp.mean(rollout[1][2]["pumping_energy"][0]) > jnp.mean(rollout[1][2]["pumping_energy"][1])


class TestCombinedControl:
    def test_agent_drives_aeration_and_both_recycles(self) -> None:
        """Aeration raises reactor 3 oxygen and a larger return flow thins the settler underflow."""
        config = bsm1_combined_control()
        actions = jnp.array([[15.0, 5.0, 2000.0, 1.5 * Q0], [3.0, 5.0, 2000.0, 0.5 * Q0]])
        rollout = _rollout(config, actions)

        assert tuple(spec.name for spec in make_bsm1_environment(config).model.specs.actions) == ("kla_34", "kla_5", "q_a", "q_r")
        assert _late_mean(rollout, 0, "oxygen_3") > _late_mean(rollout, 1, "oxygen_3")
        assert _late_mean(rollout, 0, "underflow_tss") < _late_mean(rollout, 1, "underflow_tss")


class TestSludgeControl:
    def test_wastage_and_return_sludge_move_the_solids(self) -> None:
        """Wasting lowers mixed liquor and blanket height, while weak return flow lets the blanket rise."""
        config = bsm1_sludge_control()
        actions = jnp.array([[Q0, 1844.6 / 24.0], [Q0, 0.0], [0.4 * Q0, 0.0]])
        rollout = _rollout(config, actions)

        assert tuple(spec.name for spec in make_bsm1_environment(config).model.specs.actions) == ("q_r", "q_w")
        assert _late_mean(rollout, 0, "mlss") < 0.95 * _late_mean(rollout, 1, "mlss")
        assert _late_mean(rollout, 0, "blanket_height") < 0.9 * _late_mean(rollout, 1, "blanket_height")
        assert _late_mean(rollout, 2, "blanket_height") > _late_mean(rollout, 1, "blanket_height")

    def test_hydraulic_overload_raises_the_blanket(self) -> None:
        """Doubling constant influent flow loads the settler and lifts its blanket."""
        config = bsm1_sludge_control()
        overloaded = dataclasses.replace(
            config,
            influent=dataclasses.replace(CONSTANT_INFLUENT, flow_scale=Uniform(2.0, 2.0)),
        )
        action = jnp.array([[Q0, 0.0]])

        nominal = _rollout(config, action)
        high_flow = _rollout(overloaded, action, influent=overloaded.influent)

        assert _late_mean(high_flow, 0, "blanket_height") > 1.5 * _late_mean(nominal, 0, "blanket_height")


class TestSupervisoryControl:
    @pytest.mark.parametrize(("oxygen", "nitrate"), [(1.0, 0.5), (3.0, 2.0)])
    def test_controllers_track_agent_setpoints(self, oxygen: float, nitrate: float) -> None:
        """The supervisory controllers bring dissolved oxygen and nitrate to agent setpoints."""
        config = bsm1_supervisory_control()
        rollout = _rollout(config, jnp.array([[oxygen, nitrate]]))

        assert tuple(spec.name for spec in make_bsm1_environment(config).model.specs.actions) == ("kla_5_setpoint", "q_a_setpoint")
        assert jnp.allclose(_late_mean(rollout, 0, "oxygen_5"), oxygen, atol=0.1)
        assert jnp.allclose(_late_mean(rollout, 0, "s_nox_2"), nitrate, atol=0.2)


class TestReferenceClosedLoop:
    def test_default_controllers_need_no_agent(self) -> None:
        """The reference controller holds dissolved oxygen and nitrate without agent actions."""
        config = bsm1_reference_closed_loop()
        environment = make_bsm1_environment(dataclasses.replace(config, influent=CONSTANT_INFLUENT, sensor_noise=False))
        _, start = environment.reset(jax.random.key(0), environment.default_params())
        rollout = _rollout(config, jnp.zeros((1, 0)))

        assert environment.action_space.shape == (0,)
        assert _late_mean(rollout, 0, "oxygen_5") == pytest.approx(2.0, abs=0.1)
        assert _late_mean(rollout, 0, "s_nox_2") == pytest.approx(1.0, abs=0.2)
        assert isinstance(start.scenario_state, BSM1ScenarioState)
