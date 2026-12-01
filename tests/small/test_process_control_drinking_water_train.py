import dataclasses
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import pytest
from process_control.benchmarks.drinking_water_train import (
    DrinkingWaterTrainConfig,
    make_drinking_water_train_benchmark,
)


class TestChlorineDemandTracksDOC:
    def test_underdosing_coagulant_raises_chlorine_demand(self) -> None:
        """Less coagulant removes less DOC, so more chlorine is consumed reaching the same dose."""
        config = DrinkingWaterTrainConfig()
        reset_fn, step_fn = make_drinking_water_train_benchmark(config)
        key = jax.random.PRNGKey(0)
        state, _ = reset_fn(key)

        low_action = jnp.array([0.1, 0.0, 0.5])
        high_action = jnp.array([1.0, 0.0, 0.5])

        _, _, _, _, info_low = step_fn(state, low_action, key)
        _, _, _, _, info_high = step_fn(state, high_action, key)

        assert float(info_low["permeate_doc"]) > float(info_high["permeate_doc"])
        assert float(info_low["cl2_residual"]) < float(info_high["cl2_residual"])


class TestContactTimeTracksFlow:
    def test_contact_time_shrinks_as_permeate_flow_rises(self) -> None:
        """Contact time is basin volume / flow, so higher throughput must shorten it."""
        config = DrinkingWaterTrainConfig()
        reset_fn, step_fn = make_drinking_water_train_benchmark(config)
        key = jax.random.PRNGKey(1)
        state, _ = reset_fn(key)

        _, _, _, _, info = step_fn(state, jnp.array([0.5, 0.0, 0.5]), key)
        expected_contact_time = config.contact_basin_volume / float(info["q_permeate"])

        assert jnp.allclose(info["contact_time"], expected_contact_time, rtol=1e-5)


class TestChlorineBulkDecay:
    def test_residual_uses_shared_bulk_decay_after_benchmark_demand(self) -> None:
        """Apply the shared first-order law after this train computes its own chlorine demand."""
        config = DrinkingWaterTrainConfig()
        reset_fn, step_fn = make_drinking_water_train_benchmark(config)
        key = jax.random.PRNGKey(11)
        state, _ = reset_fn(key)

        _, _, _, _, info = step_fn(state, jnp.array([0.4, 0.0, 1.0]), key)

        demand = (
            info["post_coag_tss"] * (1.0 - config.membrane.rejection) * config.cl2_demand_per_tss
            + info["permeate_doc"] * config.cl2_demand_per_doc
        )
        applied = info["cl2_dose"] - demand
        expected = jnp.maximum(0.0, applied * jnp.exp(-config.cl2_decay_rate * info["contact_time"]))

        assert jnp.allclose(info["cl2_residual"], expected)


class TestResetPressure:
    def test_clean_membrane_reset_tmp_is_a_small_fraction_of_the_limit(self) -> None:
        """compute_tmp takes flux in m/s, so a clean membrane must not start far above max TMP."""
        config = DrinkingWaterTrainConfig()
        reset_fn, _ = make_drinking_water_train_benchmark(config)

        _, obs = reset_fn(jax.random.PRNGKey(0))

        assert 0.0 < float(obs[2]) < 0.2


class TestPlantMassBalance:
    def test_permeate_follows_raw_feed_when_not_backwashing(self) -> None:
        """Production tracks raw feed flow, so the contact basin is fed at plant throughput."""
        config = DrinkingWaterTrainConfig()
        reset_fn, step_fn = make_drinking_water_train_benchmark(config)
        step_fn = jax.jit(step_fn)
        state, _ = reset_fn(jax.random.PRNGKey(0))

        for i in range(50):
            state, _, _, _, info = step_fn(state, jnp.array([0.3, 0.0, 0.5]), jax.random.PRNGKey(i))
            assert jnp.allclose(info["q_permeate"], info["q_in"], rtol=1e-4)

    def test_contact_time_stays_in_design_range_over_a_day(self) -> None:
        """Basin HRT stays within 0.5-2 h across the diurnal feed swing."""
        config = DrinkingWaterTrainConfig()
        reset_fn, step_fn = make_drinking_water_train_benchmark(config)
        step_fn = jax.jit(step_fn)
        state, _ = reset_fn(jax.random.PRNGKey(0))

        times = []
        for i in range(config.steps_per_day):
            action = jnp.array([0.3, 0.0, 0.5])
            state, _, _, _, info = step_fn(state, action, jax.random.PRNGKey(i))
            times.append(float(info["contact_time"]))

        assert 0.5 <= min(times) and max(times) <= 2.0

    def test_backwash_lengthens_contact_time_through_lower_downstream_flow(self) -> None:
        """Backwash interrupts permeate production, so downstream HRT rises for that step."""
        config = DrinkingWaterTrainConfig()
        reset_fn, step_fn = make_drinking_water_train_benchmark(config)
        key = jax.random.PRNGKey(2)
        state, _ = reset_fn(key)

        _, _, _, _, normal = step_fn(state, jnp.array([0.3, 0.0, 0.5]), key)
        _, _, _, _, washing = step_fn(state, jnp.array([0.3, 1.0, 0.5]), key)

        assert float(washing["q_permeate"]) < float(normal["q_permeate"])
        assert float(washing["contact_time"]) > float(normal["contact_time"])


class TestRewardUsesTrueState:
    def test_chlorine_reward_ignores_the_held_analyzer(self) -> None:
        """On the first step the analyzer still holds its initial in-band reading, but no dose leaves no residual."""
        reset_fn, step_fn = make_drinking_water_train_benchmark(DrinkingWaterTrainConfig())
        key = jax.random.PRNGKey(0)
        state, _ = reset_fn(key)

        _, _, reward_dosed, _, info_dosed = step_fn(state, jnp.array([0.3, 0.0, 1.0]), key)
        _, _, reward_undosed, _, info_undosed = step_fn(state, jnp.array([0.3, 0.0, 0.0]), key)

        assert float(info_undosed["cl2_residual"]) == 0.0
        assert float(info_dosed["cl2_residual"]) >= 0.5
        assert float(reward_dosed) > float(reward_undosed)

    def test_pressure_reward_ignores_the_held_analyzer(self) -> None:
        """A membrane fouled past the TMP alarm is penalised before the analyzer reports it."""
        config = DrinkingWaterTrainConfig()
        reset_fn, step_fn = make_drinking_water_train_benchmark(config)
        key = jax.random.PRNGKey(0)
        clean, _ = reset_fn(key)
        membrane = dataclasses.replace(clean.membrane_state, r_irreversible=jnp.array(1e14))
        fouled = dataclasses.replace(clean, membrane_state=membrane)
        action = jnp.array([0.3, 0.0, 1.0])

        _, obs_clean, reward_clean, _, _ = step_fn(clean, action, key)
        _, obs_fouled, reward_fouled, _, info_fouled = step_fn(fouled, action, key)

        assert float(info_fouled["tmp"]) > config.tmp_alarm
        assert float(obs_fouled[2]) < config.tmp_alarm / config.membrane.max_tmp
        assert float(reward_fouled) < float(reward_clean)


class TestDOCTracksTurbidity:
    def test_permeate_doc_rises_with_turbidity_within_source_water_range(self) -> None:
        """At a fixed coagulant dose, stormier water carries more DOC, bounded to 2-10 mg/L."""
        config = DrinkingWaterTrainConfig()
        reset_fn, step_fn = make_drinking_water_train_benchmark(config)
        step_fn = jax.jit(step_fn)
        state, _ = reset_fn(jax.random.PRNGKey(0))

        turbidity, doc = [], []
        for i in range(config.steps_per_day):
            state, _, _, _, info = step_fn(state, jnp.array([0.3, 0.0, 0.5]), jax.random.PRNGKey(i))
            turbidity.append(float(info["raw_turbidity"]))
            doc.append(float(info["permeate_doc"]))

        assert float(jnp.corrcoef(jnp.array(turbidity), jnp.array(doc))[0, 1]) > 0.9
        assert min(doc) > 0.0 and max(doc) <= 10.0


def _rollout(policy: Callable[[jax.Array, jax.Array], jax.Array], n_steps: int):
    """Scan a closed-loop policy over the plant; returns per-step (reward, true TMP, obs TMP)."""
    config = DrinkingWaterTrainConfig()
    reset_fn, step_fn = make_drinking_water_train_benchmark(config)

    def body(carry: tuple, i: jax.Array):
        state, obs, integ = carry
        err = 1.0 - obs[4] * 5.0
        integ = jnp.clip(integ + 0.003 * err, 0.0, 1.0)
        action = policy(obs, jnp.clip(integ + 0.15 * err, 0.0, 1.0))
        state, obs, reward, _, info = step_fn(state, action, jax.random.PRNGKey(i))
        return (state, obs, integ), (reward, info["tmp"], obs[2] * config.membrane.max_tmp)

    state, obs = reset_fn(jax.random.PRNGKey(0))
    _, out = jax.lax.scan(body, (state, obs, jnp.array(0.0)), jnp.arange(n_steps))
    return out


class TestBackwashTradeOff:
    def test_backwash_is_necessary_within_a_day_and_keeps_tmp_below_alarm(self) -> None:
        """Without backwash TMP passes the alarm in a day; a TMP-threshold backwash holds it below."""
        config = DrinkingWaterTrainConfig()
        steps = config.steps_per_day

        def no_backwash(obs: jax.Array, cl2: jax.Array):
            return jnp.array([0.2, 0.0, cl2])

        def threshold_backwash(obs: jax.Array, cl2: jax.Array):
            return jnp.array([0.2, jnp.where(obs[2] > 0.3, 1.0, 0.0), cl2])

        _, tmp_idle, _ = _rollout(no_backwash, steps)
        reward, tmp_managed, _ = _rollout(threshold_backwash, steps)

        assert float(tmp_idle.max()) > config.tmp_alarm
        assert float(tmp_managed.max()) < config.tmp_alarm
        assert float(reward.mean()) > 0.0

    def test_constant_policies_score_below_a_tuned_controller(self) -> None:
        """Do-nothing and maximum-everything constants fail where PI chlorine plus backwash succeeds."""
        steps = DrinkingWaterTrainConfig().steps_per_day

        def tuned(obs: jax.Array, cl2: jax.Array):
            return jnp.array([0.2, jnp.where(obs[2] > 0.3, 1.0, 0.0), cl2])

        tuned_score = float(_rollout(tuned, steps)[0].mean())
        for constant in ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]):
            fixed = jnp.array(constant)
            score = float(_rollout(lambda obs, cl2, fixed=fixed: fixed, steps)[0].mean())
            assert score < tuned_score - 1.0

    @pytest.mark.parametrize(
        ("flux_max", "expected_wash_water"),
        [(0.06, None), (0.03, 1.5)],
        ids=["below-rated-flow", "flow-capped-at-rated-flux"],
    )
    def test_wash_start_charges_backwash_water_against_net_product_once(
        self, flux_max: float, expected_wash_water: float | None
    ) -> None:
        """A wash start loses bw_flux_ratio x operating flux x duration from net product; a held command does not."""
        config = dataclasses.replace(
            DrinkingWaterTrainConfig(),
            flux_max=flux_max,
            reward_w_cl2_low=0.0,
            reward_w_cl2_high=0.0,
            reward_w_tmp=0.0,
            reward_w_cl2_cost=0.0,
        )
        reset_fn, step_fn = make_drinking_water_train_benchmark(config)
        key = jax.random.PRNGKey(2)
        state, _ = reset_fn(key)
        idle = jnp.array([0.3, 0.0, 0.5])
        wash = jnp.array([0.3, 1.0, 0.5])

        _, _, idle_reward, _, normal = step_fn(state, idle, key)
        washed_state, _, wash_reward, _, washing = step_fn(state, wash, key)
        _, _, _, _, held = step_fn(washed_state, wash, key)

        rated_flow = config.flux_max * config.membrane.area
        operating_flow = min(float(washing["q_in"]), rated_flow)
        wash_water = 2.0 * operating_flow * config.membrane.bw_duration
        if expected_wash_water is None:
            # Mean-flow case: about 2 x 0.04 m/h x 5000 m2 x 0.005 h = 2 m3.
            assert float(washing["q_in"]) < rated_flow
            assert wash_water == pytest.approx(2.0, rel=0.15)
        else:
            assert float(washing["q_in"]) > rated_flow
            assert wash_water == pytest.approx(expected_wash_water)
        assert float(washing["q_net"]) == pytest.approx(float(washing["q_permeate"]) - wash_water / config.dt, rel=1e-4)
        assert float(held["q_net"]) == pytest.approx(float(held["q_permeate"]))
        lost_product = float(normal["q_net"]) - float(washing["q_net"])
        assert float(idle_reward) - float(wash_reward) == pytest.approx(
            config.reward_w_throughput * lost_product / rated_flow, rel=1e-4
        )


class TestTmpFailureLoss:
    def test_loss_is_finite_past_the_damage_limit_while_true_tmp_stays_visible(self) -> None:
        """Reward penalty saturates at the damage limit but reported TMP keeps showing the fouling."""
        config = DrinkingWaterTrainConfig()
        reset_fn, step_fn = make_drinking_water_train_benchmark(config)
        key = jax.random.PRNGKey(0)
        clean, _ = reset_fn(key)
        action = jnp.array([0.3, 0.0, 1.0])

        rewards, tmps = [], []
        for resistance in (1e15, 1e16):
            membrane = dataclasses.replace(clean.membrane_state, r_irreversible=jnp.array(resistance))
            fouled = dataclasses.replace(clean, membrane_state=membrane)
            _, _, reward, _, info = step_fn(fouled, action, key)
            rewards.append(float(reward))
            tmps.append(float(info["tmp"]))

        assert tmps[0] > config.membrane.max_tmp
        assert tmps[1] > tmps[0]
        assert rewards[0] == rewards[1]
        assert rewards[1] > -config.reward_w_tmp - 1.0


def test_analyzer_t90_preserves_the_old_sampled_response_coefficients() -> None:
    """The TMP and chlorine T90 settings preserve their former sample-step coefficients."""
    config = DrinkingWaterTrainConfig()
    assert math.exp(-config.sensor_sample_interval * math.log(10.0) / config.tmp_t90) == pytest.approx(0.9)
    assert math.exp(-config.sensor_sample_interval * math.log(10.0) / config.cl2_t90) == pytest.approx(0.8)
