from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.integration_records import AdvanceStatus
from process_control.model import BoundModel, Handle, Params, StepStatus
from process_control.scenarios.diurnal_source import DiurnalSourceState
from process_control.scenarios.diurnal_source import reset as reset_source
from process_control_benchmarks.combined_np.config import CombinedNPConfig
from process_control_benchmarks.combined_np.model import build_combined_np_model
from process_control_benchmarks.combined_np.scenario import (
    CombinedNPScenarioParams,
    advance_scenario,
    default_scenario_params,
    initial_exogenous,
)
from process_control_benchmarks.environment import EnvParams, EnvState
from process_control_benchmarks.episode import auto_reset, status_info
from process_control_benchmarks.observations import normalize_observation
from process_control_benchmarks.rollout import IntervalCarry, IntervalProposal, interval_key, scan_intervals, split_step_keys
from process_control_benchmarks.spaces import BoundedArraySpace


@jax_dataclass
class CombinedNPMetrics:
    po4_eff: jax.Array
    po4_ideal: jax.Array
    nh4_eff: jax.Array
    nh4_ideal: jax.Array
    no3_eff: jax.Array
    no3_ideal: jax.Array
    po4_anaerobic: jax.Array
    aerobic_do: jax.Array
    anoxic_do: jax.Array
    anaerobic_x_bh: jax.Array
    pha_pao_ratio: jax.Array
    flow: jax.Array
    iron_dose: jax.Array
    carbon_dose: jax.Array
    cost: jax.Array
    fines: jax.Array

    @classmethod
    def zeros(cls, dtype: jnp.dtype) -> CombinedNPMetrics:
        zero = jnp.zeros((), dtype=dtype)
        return cls(zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero)


@jax_dataclass
class CombinedNPScenarioState:
    step_count: jax.Array
    source_state: DiurnalSourceState
    initial_status: StepStatus
    last_observation: jax.Array
    last_metrics: CombinedNPMetrics


@dataclass(frozen=True, eq=False)
class CombinedNPEnvironment:
    config: CombinedNPConfig
    model: BoundModel
    observation_space: BoundedArraySpace
    action_space: BoundedArraySpace

    def default_params(self) -> EnvParams[Params, CombinedNPScenarioParams]:
        return EnvParams(
            model_params=self.model.default_params(),
            scenario_params=default_scenario_params(self.config),
            constants={
                "price_kwh": jnp.asarray(self.config.price_kwh),
                "kwh_per_kg_o2": jnp.asarray(self.config.kwh_per_kg_o2),
                "kwh_per_m3_recycle": jnp.asarray(self.config.kwh_per_m3_recycle),
                "price_fe_kg": jnp.asarray(self.config.price_fe_kg),
                "price_cod_kg": jnp.asarray(self.config.price_cod_kg),
                "fine_po4_kg": jnp.asarray(self.config.fine_po4_kg),
                "fine_nh4_kg": jnp.asarray(self.config.fine_nh4_kg),
                "fine_no3_kg": jnp.asarray(self.config.fine_no3_kg),
                "po4_limit": jnp.asarray(self.config.po4_limit),
                "nh4_limit": jnp.asarray(self.config.nh4_limit),
                "no3_limit": jnp.asarray(self.config.no3_limit),
            },
        )

    def reset(
        self, key: jax.Array, params: EnvParams[Params, CombinedNPScenarioParams]
    ) -> tuple[jax.Array, EnvState[Handle, CombinedNPScenarioState]]:
        scenario_key, model_key = split_step_keys(key)
        scenario_params = params.scenario_params
        handle, sensors, status = self.model.init(
            model_key,
            params.model_params,
            initial_exogenous(self.config, scenario_params, scenario_params.mean_flow, jnp.asarray(0.0)),
        )
        dtype = self.observation_space.dtype
        observation = _observation(sensors, jnp.asarray(0.0), self.config, dtype)
        scenario = CombinedNPScenarioState(
            step_count=jnp.asarray(0, dtype=jnp.int32),
            source_state=reset_source(scenario_key),
            initial_status=status,
            last_observation=observation,
            last_metrics=CombinedNPMetrics.zeros(dtype),
        )
        return observation, EnvState(handle, scenario, jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32))

    def step(
        self,
        key: jax.Array,
        state: EnvState[Handle, CombinedNPScenarioState],
        action: jax.Array,
        params: EnvParams[Params, CombinedNPScenarioParams],
    ) -> tuple[jax.Array, EnvState[Handle, CombinedNPScenarioState], jax.Array, jax.Array, dict[str, jax.Array]]:
        if action.shape != (4,):
            raise ValueError(f"combined N+P action must have shape (4,), got {action.shape}")
        action = jnp.asarray(
            jnp.clip(action, jnp.asarray(self.action_space.low), jnp.asarray(self.action_space.high)),
            dtype=self.observation_space.dtype,
        )
        interval_root_key, reset_key = split_step_keys(key)
        initial = IntervalCarry(
            handle=state.handle,
            scenario_state=state.scenario_state,
            reward_sum=jnp.zeros((), dtype=self.observation_space.dtype),
            active=(state.scenario_state.initial_status.integration_status == AdvanceStatus.SUCCESS)
            & ~state.scenario_state.initial_status.held_last_good,
            status=state.scenario_state.initial_status,
            observation=state.scenario_state.last_observation,
            metrics=state.scenario_state.last_metrics,
        )

        def transition(
            carry: IntervalCarry[Handle, CombinedNPScenarioState, CombinedNPMetrics], index: jax.Array
        ) -> IntervalProposal[Handle, CombinedNPScenarioState, CombinedNPMetrics]:
            advance = advance_scenario(
                self.config,
                params.scenario_params,
                carry.scenario_state.source_state,
                carry.scenario_state.step_count,
                action[3] * self.config.carbon_dose_max,
                interval_key(interval_root_key, index),
            )
            next_handle, sensors, status = self.model.step(
                carry.handle,
                {
                    "aeration": action[0] * self.config.kla_max,
                    "recycle": action[1] * self.config.q_recycle_max,
                    "iron_dose": action[2] * self.config.fe_dose_max,
                },
                advance.exogenous,
                interval_key(interval_root_key, index + 17),
                params.model_params,
            )
            metrics = _metrics(
                sensors,
                action[0] * self.config.kla_max,
                action[1] * self.config.q_recycle_max,
                action[2] * self.config.fe_dose_max,
                action[3] * self.config.carbon_dose_max,
                params.constants,
                self.config,
                self.observation_space.dtype,
            )
            observation = _observation(
                sensors, action[3] * self.config.carbon_dose_max, self.config, self.observation_space.dtype
            )
            scenario = replace(
                carry.scenario_state,
                step_count=carry.scenario_state.step_count + 1,
                source_state=advance.source_state,
                initial_status=status,
                last_observation=observation,
                last_metrics=metrics,
            )
            reward = -(metrics.cost + metrics.fines)
            return IntervalProposal(next_handle, scenario, observation, reward, status, metrics)

        final = scan_intervals(
            initial,
            jnp.arange(self.config.decision_intervals, dtype=jnp.int32),
            transition,
        )
        done = ~final.active
        next_state = EnvState(
            handle=final.handle,
            scenario_state=final.scenario_state,
            time_index=state.time_index + self.config.decision_intervals,
            episode_step=state.episode_step + 1,
        )
        info = _step_info(final.status, final.metrics, final.observation, done)
        reset_observation, reset_state = self.reset(reset_key, params)
        observation, next_state = auto_reset(done, final.observation, next_state, reset_observation, reset_state)
        return observation, next_state, final.reward_sum, done, info


def make_combined_np_environment(config: CombinedNPConfig | None = None) -> CombinedNPEnvironment:
    selected = CombinedNPConfig() if config is None else config
    model = build_combined_np_model(selected)
    observation_space = BoundedArraySpace((9,), (0.0,) * 9, (1.0,) * 9)
    action_space = BoundedArraySpace((4,), (0.0,) * 4, (1.0,) * 4)
    return CombinedNPEnvironment(selected, model, observation_space, action_space)


def _observation(
    sensors: Mapping[str, jax.Array], carbon_dose: jax.Array, config: CombinedNPConfig, dtype: jnp.dtype
) -> jax.Array:
    values = jnp.stack(
        (
            sensors["po4"],
            sensors["nh4"],
            sensors["no3"],
            sensors["anaerobic_po4"],
            sensors["aerobic_do"],
            sensors["pha_pao_ratio"],
            sensors["flow"],
            sensors["iron_dose"],
            carbon_dose,
        )
    )
    source_low = jnp.asarray((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, config.min_flow, 0.0, 0.0))
    source_high = jnp.asarray(
        (10.0, 35.0, 20.0, 30.0, config.s_o_sat, 2.0, config.max_flow, config.fe_dose_max, config.carbon_dose_max)
    )
    return jnp.clip(
        normalize_observation(values, source_low, source_high, jnp.zeros((9,)), jnp.ones((9,)), dtype), 0.0, 1.0
    )


def _metrics(
    sensors: Mapping[str, jax.Array],
    aeration_kla: jax.Array,
    recycle_flow: jax.Array,
    iron_dose: jax.Array,
    carbon_dose: jax.Array,
    constants: Mapping[str, jax.Array],
    config: CombinedNPConfig,
    dtype: jnp.dtype,
) -> CombinedNPMetrics:
    flow = sensors["flow"]
    volume_kg = flow * config.dt_h / 1000.0
    aeration_kwh = config.s_o_sat * constants["kwh_per_kg_o2"] * config.v_aerobic * aeration_kla * config.dt_h / 1000.0
    pumping_kwh = constants["kwh_per_m3_recycle"] * recycle_flow * config.dt_h
    cost = (
        constants["price_kwh"] * (aeration_kwh + pumping_kwh)
        + constants["price_fe_kg"] * iron_dose * volume_kg
        + constants["price_cod_kg"] * carbon_dose * volume_kg
    )
    fines = volume_kg * (
        constants["fine_po4_kg"] * jnp.maximum(sensors["po4_ideal"] - constants["po4_limit"], 0.0)
        + constants["fine_nh4_kg"] * jnp.maximum(sensors["nh4_ideal"] - constants["nh4_limit"], 0.0)
        + constants["fine_no3_kg"] * jnp.maximum(sensors["no3_ideal"] - constants["no3_limit"], 0.0)
    )
    return CombinedNPMetrics(
        po4_eff=sensors["po4"].astype(dtype),
        po4_ideal=sensors["po4_ideal"].astype(dtype),
        nh4_eff=sensors["nh4"].astype(dtype),
        nh4_ideal=sensors["nh4_ideal"].astype(dtype),
        no3_eff=sensors["no3"].astype(dtype),
        no3_ideal=sensors["no3_ideal"].astype(dtype),
        po4_anaerobic=sensors["anaerobic_po4"].astype(dtype),
        aerobic_do=sensors["aerobic_do"].astype(dtype),
        anoxic_do=sensors["anoxic_do"].astype(dtype),
        anaerobic_x_bh=sensors["anaerobic_x_bh"].astype(dtype),
        pha_pao_ratio=sensors["pha_pao_ratio"].astype(dtype),
        flow=flow.astype(dtype),
        iron_dose=iron_dose.astype(dtype),
        carbon_dose=carbon_dose.astype(dtype),
        cost=cost.astype(dtype),
        fines=fines.astype(dtype),
    )


def _step_info(status: StepStatus, metrics: CombinedNPMetrics, observation: jax.Array, done: jax.Array) -> dict[str, jax.Array]:
    return {
        "terminal_observation": observation,
        **status_info(status, jnp.asarray(False)),
        "done": done,
        "po4_eff": metrics.po4_eff,
        "po4_eff_ideal": metrics.po4_ideal,
        "nh4_eff": metrics.nh4_eff,
        "nh4_eff_ideal": metrics.nh4_ideal,
        "no3_eff": metrics.no3_eff,
        "no3_eff_ideal": metrics.no3_ideal,
        "po4_anaerobic": metrics.po4_anaerobic,
        "do_aerobic": metrics.aerobic_do,
        "do_anoxic": metrics.anoxic_do,
        "x_bh_anaerobic": metrics.anaerobic_x_bh,
        "pha_pao_ratio": metrics.pha_pao_ratio,
        "q_in": metrics.flow,
        "fe_dose": metrics.iron_dose,
        "carbon_dose": metrics.carbon_dose,
        "cost_eur": metrics.cost,
        "fines_eur": metrics.fines,
    }
