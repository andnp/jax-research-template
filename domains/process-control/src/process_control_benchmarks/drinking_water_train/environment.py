from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.integration_records import AdvanceStatus
from process_control.model import BoundModel, Handle, Params, StepStatus

from process_control_benchmarks.drinking_water_train.config import DrinkingWaterTrainConfig
from process_control_benchmarks.drinking_water_train.model import build_drinking_water_model
from process_control_benchmarks.drinking_water_train.scenario import (
    DrinkingWaterScenarioParams,
    DrinkingWaterScenarioState,
    advance_scenario,
    default_scenario_params,
    initial_exogenous,
    initial_scenario_state,
)
from process_control_benchmarks.environment import EnvParams, EnvState
from process_control_benchmarks.episode import status_info
from process_control_benchmarks.observations import normalize_observation
from process_control_benchmarks.rollout import (
    IntervalCarry,
    IntervalProposal,
    interval_key,
    scan_intervals,
    split_step_keys,
)
from process_control_benchmarks.spaces import BoundedArraySpace


@jax_dataclass
class DrinkingWaterMetrics:
    raw_turbidity: jax.Array
    post_coag_tss: jax.Array
    post_coag_doc: jax.Array
    tmp: jax.Array
    sensed_tmp: jax.Array
    permeate_flow: jax.Array
    permeate_tss: jax.Array
    permeate_doc: jax.Array
    chlorine_residual: jax.Array
    sensed_chlorine: jax.Array
    backwash_age_h: jax.Array
    backwash_time_total_h: jax.Array
    permeate_volume_total_m3: jax.Array
    delivered_volume_m3: jax.Array
    pumping_energy_total_kwh: jax.Array
    pumping_energy_kwh: jax.Array
    coagulant_dose: jax.Array
    coagulant_mass_kg: jax.Array
    chlorine_dose: jax.Array
    chlorine_mass_kg: jax.Array
    inflow: jax.Array

    @classmethod
    def zeros(cls, dtype: jnp.dtype) -> DrinkingWaterMetrics:
        zero = jnp.zeros((), dtype=dtype)
        return cls(*(zero for _ in range(21)))


@jax_dataclass
class DrinkingWaterEnvironmentScenario:
    scenario: DrinkingWaterScenarioState
    initial_status: StepStatus
    last_observation: jax.Array
    last_metrics: DrinkingWaterMetrics


@dataclass(frozen=True, eq=False)
class DrinkingWaterTrainEnvironment:
    config: DrinkingWaterTrainConfig
    model: BoundModel
    observation_space: BoundedArraySpace
    action_space: BoundedArraySpace

    def default_params(self) -> EnvParams[Params, DrinkingWaterScenarioParams]:
        return EnvParams(
            model_params=self.model.default_params(),
            scenario_params=default_scenario_params(self.config),
            constants={
                "reward_w_cl2_low": jnp.asarray(self.config.reward_w_cl2_low),
                "reward_w_cl2_high": jnp.asarray(self.config.reward_w_cl2_high),
                "reward_w_tmp": jnp.asarray(self.config.reward_w_tmp),
                "reward_w_coag_cost": jnp.asarray(self.config.reward_w_coag_cost),
                "reward_w_cl2_cost": jnp.asarray(self.config.reward_w_cl2_cost),
                "reward_w_throughput": jnp.asarray(self.config.reward_w_throughput),
                "cl2_target": jnp.asarray(self.config.cl2_target),
                "cl2_ceiling": jnp.asarray(self.config.cl2_ceiling),
                "tmp_alarm": jnp.asarray(self.config.tmp_alarm),
                "tmp_max": jnp.asarray(self.config.membrane.max_tmp),
                "coagulant_mass_scale": jnp.asarray(self.config.max_coagulant_kg_per_interval),
                "chlorine_mass_scale": jnp.asarray(self.config.max_chlorine_kg_per_interval),
                "volume_scale": jnp.asarray(self.config.rated_flow_m3_per_h * self.config.dt_h),
            },
        )

    def reset(
        self,
        key: jax.Array,
        params: EnvParams[Params, DrinkingWaterScenarioParams],
    ) -> tuple[jax.Array, EnvState[Handle, DrinkingWaterEnvironmentScenario]]:
        scenario_key, model_key = split_step_keys(key)
        scenario_params = params.scenario_params
        initial_scenario = initial_scenario_state(scenario_key)
        handle, sensors, status = self.model.init(
            model_key, params.model_params, initial_exogenous(self.config, scenario_params)
        )
        metrics = _metrics(sensors, DrinkingWaterMetrics.zeros(self.observation_space.dtype), self.config, scenario_params.mean_flow)
        observation = _observation(metrics, self.config, self.observation_space.dtype)
        scenario = DrinkingWaterEnvironmentScenario(initial_scenario, status, observation, metrics)
        return observation, EnvState(handle, scenario, jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32))

    def step(
        self,
        key: jax.Array,
        state: EnvState[Handle, DrinkingWaterEnvironmentScenario],
        action: jax.Array,
        params: EnvParams[Params, DrinkingWaterScenarioParams],
    ) -> tuple[jax.Array, EnvState[Handle, DrinkingWaterEnvironmentScenario], jax.Array, jax.Array, dict[str, jax.Array]]:
        if action.shape != (3,):
            raise ValueError(f"drinking-water action must have shape (3,), got {action.shape}")
        action = jnp.clip(action, jnp.asarray(self.action_space.low), jnp.asarray(self.action_space.high))
        action = jnp.asarray(action, dtype=self.observation_space.dtype)
        interval_root_key, reset_key = split_step_keys(key)
        scenario = state.scenario_state
        initial = IntervalCarry(
            handle=state.handle,
            scenario_state=scenario,
            reward_sum=jnp.zeros((), dtype=self.observation_space.dtype),
            active=(scenario.initial_status.integration_status == AdvanceStatus.SUCCESS)
            & ~scenario.initial_status.held_last_good,
            status=scenario.initial_status,
            observation=scenario.last_observation,
            metrics=scenario.last_metrics,
        )

        def transition(
            carry: IntervalCarry[Handle, DrinkingWaterEnvironmentScenario, DrinkingWaterMetrics],
            index: jax.Array,
        ) -> IntervalProposal[Handle, DrinkingWaterEnvironmentScenario, DrinkingWaterMetrics]:
            interval_root = interval_key(interval_root_key, index)
            advance = advance_scenario(
                self.config,
                params.scenario_params,
                carry.scenario_state.scenario,
                interval_key(interval_root, 1),
            )
            next_handle, sensors, status = self.model.step(
                carry.handle,
                {
                    "coagulant_dose": action[0] * self.config.coagulant_dose_max,
                    "backwash": action[1],
                    "chlorine_dose": action[2] * self.config.cl2_dose_max,
                },
                advance.exogenous,
                interval_key(interval_root, 2),
                params.model_params,
            )
            metrics = _metrics(
                sensors, carry.scenario_state.last_metrics, self.config, advance.inflow
            )
            observation = _observation(metrics, self.config, self.observation_space.dtype)
            next_scenario = replace(
                carry.scenario_state,
                scenario=advance.state,
                initial_status=status,
                last_observation=observation,
                last_metrics=metrics,
            )
            reward = _reward(metrics, params.constants)
            return IntervalProposal(next_handle, next_scenario, observation, reward, status, metrics)

        final = scan_intervals(
            initial, jnp.arange(self.config.decision_intervals, dtype=jnp.int32), transition
        )
        horizon = state.episode_step + 1 >= self.config.steps_per_day
        done = ~final.active | horizon
        next_state = EnvState(
            final.handle,
            final.scenario_state,
            state.time_index + self.config.decision_intervals,
            state.episode_step + 1,
        )
        info = status_info(final.status, horizon) | _step_info(final.metrics, done) | {
            "terminal_observation": final.observation
        }
        def reset_episode(_: None) -> tuple[jax.Array, EnvState[Handle, DrinkingWaterEnvironmentScenario]]:
            return self.reset(reset_key, params)

        def continue_episode(_: None) -> tuple[jax.Array, EnvState[Handle, DrinkingWaterEnvironmentScenario]]:
            return final.observation, next_state

        observation, next_state = jax.lax.cond(
            done,
            reset_episode,
            continue_episode,
            operand=None,
        )
        return observation, next_state, final.reward_sum, done, info


def make_drinking_water_environment(
    config: DrinkingWaterTrainConfig | None = None,
) -> DrinkingWaterTrainEnvironment:
    selected = DrinkingWaterTrainConfig() if config is None else config
    return DrinkingWaterTrainEnvironment(
        selected,
        build_drinking_water_model(selected),
        BoundedArraySpace((8,), (0.0,) * 8, (1.0,) * 8),
        BoundedArraySpace((3,), (0.0,) * 3, (1.0,) * 3),
    )


def _metrics(
    sensors: Mapping[str, jax.Array],
    previous: DrinkingWaterMetrics,
    config: DrinkingWaterTrainConfig,
    inflow: jax.Array,
) -> DrinkingWaterMetrics:
    volume_total = sensors["permeate_volume"]
    delivered_volume = jnp.maximum(volume_total - previous.permeate_volume_total_m3, 0.0)
    pumping_total = sensors["pumping_energy"]
    pumping_energy = jnp.maximum(pumping_total - previous.pumping_energy_total_kwh, 0.0)
    backwash_time_total = sensors["backwash_time"]
    backwash_elapsed = jnp.maximum(backwash_time_total - previous.backwash_time_total_h, 0.0)
    backwash_age = jnp.where(
        backwash_elapsed > 0.0,
        jnp.maximum(config.dt_h - backwash_elapsed, 0.0),
        previous.backwash_age_h + config.dt_h,
    )
    coagulant_dose = sensors["coagulant_dose"]
    chlorine_dose = sensors["chlorine_dose"]
    coagulant_mass = coagulant_dose * inflow * config.dt_h / 1000.0
    chlorine_mass = chlorine_dose * delivered_volume / 1000.0
    return DrinkingWaterMetrics(
        raw_turbidity=sensors["raw_turbidity"],
        post_coag_tss=sensors["post_coag_tss"],
        post_coag_doc=sensors["post_coag_doc"],
        tmp=sensors["tmp_ideal"],
        sensed_tmp=sensors["tmp"],
        permeate_flow=sensors["permeate_flow"],
        permeate_tss=sensors["permeate_tss"],
        permeate_doc=sensors["permeate_doc"],
        chlorine_residual=sensors["cl2_ideal"],
        sensed_chlorine=sensors["cl2_residual"],
        backwash_age_h=backwash_age,
        backwash_time_total_h=backwash_time_total,
        permeate_volume_total_m3=volume_total,
        delivered_volume_m3=delivered_volume,
        pumping_energy_total_kwh=pumping_total,
        pumping_energy_kwh=pumping_energy,
        coagulant_dose=coagulant_dose,
        coagulant_mass_kg=coagulant_mass,
        chlorine_dose=chlorine_dose,
        chlorine_mass_kg=chlorine_mass,
        inflow=inflow,
    )


def _observation(
    metrics: DrinkingWaterMetrics,
    config: DrinkingWaterTrainConfig,
    dtype: jnp.dtype,
) -> jax.Array:
    values = jnp.stack(
        (
            metrics.raw_turbidity,
            metrics.post_coag_tss,
            metrics.sensed_tmp,
            metrics.permeate_flow,
            metrics.sensed_chlorine,
            metrics.backwash_age_h,
            metrics.coagulant_dose,
            metrics.inflow,
        )
    )
    source_low = jnp.asarray((config.turbidity_min, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, config.min_flow))
    source_high = jnp.asarray(
        (
            config.turbidity_max,
            config.turbidity_max * config.coagulation.tss_per_turbidity,
            config.membrane.max_tmp * 2.0,
            config.rated_flow_m3_per_h,
            5.0,
            24.0,
            config.coagulant_dose_max,
            config.max_flow,
        )
    )
    return normalize_observation(values, source_low, source_high, jnp.zeros((8,)), jnp.ones((8,)), dtype)


def _reward(metrics: DrinkingWaterMetrics, constants: Mapping[str, jax.Array]) -> jax.Array:
    cl2_low = jnp.maximum(constants["cl2_target"] - metrics.chlorine_residual, 0.0)
    cl2_high = jnp.maximum(metrics.chlorine_residual - constants["cl2_ceiling"], 0.0)
    tmp_violation = jnp.clip(
        (metrics.tmp - constants["tmp_alarm"]) / (constants["tmp_max"] - constants["tmp_alarm"]),
        0.0,
        1.0,
    )
    return (
        constants["reward_w_throughput"]
        * (metrics.delivered_volume_m3 / constants["volume_scale"])
        - constants["reward_w_cl2_low"] * cl2_low**2
        - constants["reward_w_cl2_high"] * cl2_high**2
        - constants["reward_w_tmp"] * tmp_violation**2
        - constants["reward_w_coag_cost"]
        * metrics.coagulant_mass_kg
        / constants["coagulant_mass_scale"]
        - constants["reward_w_cl2_cost"] * metrics.chlorine_mass_kg / constants["chlorine_mass_scale"]
    )


def _step_info(metrics: DrinkingWaterMetrics, done: jax.Array) -> dict[str, jax.Array]:
    return {
        "done": done,
        "raw_turbidity": metrics.raw_turbidity,
        "post_coag_tss": metrics.post_coag_tss,
        "post_coag_doc": metrics.post_coag_doc,
        "tmp": metrics.tmp,
        "sensed_tmp": metrics.sensed_tmp,
        "permeate_flow": metrics.permeate_flow,
        "permeate_tss": metrics.permeate_tss,
        "permeate_doc": metrics.permeate_doc,
        "cl2_residual": metrics.chlorine_residual,
        "sensed_cl2_residual": metrics.sensed_chlorine,
        "hours_since_backwash": metrics.backwash_age_h,
        "coagulant_dose": metrics.coagulant_dose,
        "coagulant_mass_kg": metrics.coagulant_mass_kg,
        "chlorine_dose": metrics.chlorine_dose,
        "chlorine_mass_kg": metrics.chlorine_mass_kg,
        "inflow": metrics.inflow,
        "delivered_volume_m3": metrics.delivered_volume_m3,
        "pumping_energy_kwh": metrics.pumping_energy_kwh,
    }
