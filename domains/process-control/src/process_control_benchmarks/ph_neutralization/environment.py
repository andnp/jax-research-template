from collections.abc import Mapping
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from process_control.chemistry.stocks import NAOH_MOLAR_MASS_G_PER_MOL
from process_control.integration_records import AdvanceStatus
from process_control.model import BoundModel, Handle, Params, StepStatus
from process_control.scenarios import pulse_train

from process_control_benchmarks.environment import EnvParams, EnvState
from process_control_benchmarks.episode import auto_reset, initial_status, status_info
from process_control_benchmarks.observations import normalize_observation
from process_control_benchmarks.ph_neutralization.config import (
    HOURS_PER_MINUTE,
    PhNeutralizationConfig,
)
from process_control_benchmarks.ph_neutralization.model import _build_model, _flow_sensor_high
from process_control_benchmarks.ph_neutralization.scenario import (
    PhMetrics,
    PhScenarioParams,
    PhScenarioState,
    _disturbance_schedule,
    _initial_exogenous,
    _scenario_step,
)
from process_control_benchmarks.rollout import (
    IntervalCarry,
    IntervalProposal,
    interval_key,
    scan_intervals,
    split_step_keys,
)
from process_control_benchmarks.spaces import BoundedArraySpace


@dataclass(frozen=True, eq=False)
class PhNeutralizationEnvironment:
    config: PhNeutralizationConfig
    model: BoundModel
    observation_space: BoundedArraySpace
    action_space: BoundedArraySpace

    def default_params(self) -> EnvParams[Params, PhScenarioParams]:
        config = self.config
        scenario_params = PhScenarioParams(
            mean_flow=jnp.asarray(config.mean_flow),
            flow_amplitude=jnp.asarray(config.flow_amplitude),
            min_flow=jnp.asarray(config.min_flow),
            max_flow=jnp.asarray(config.max_flow),
            flow_drift_scale=jnp.asarray(config.flow_drift_scale),
            flow_drift_clip=jnp.asarray(config.flow_drift_clip),
            acid_mean=jnp.asarray(config.acid_mean),
            acid_amplitude=jnp.asarray(config.acid_amplitude),
            acid_min=jnp.asarray(config.acid_min),
            acid_max=jnp.asarray(config.acid_max),
            acid_drift_scale=jnp.asarray(config.acid_drift_scale),
            acid_drift_clip=jnp.asarray(config.acid_drift_clip),
            alk_mean=jnp.asarray(config.alk_mean),
            alk_min=jnp.asarray(config.alk_min),
            alk_max=jnp.asarray(config.alk_max),
            alk_drift_scale=jnp.asarray(config.alk_drift_scale),
            alk_drift_clip=jnp.asarray(config.alk_drift_clip),
        )
        return EnvParams(
            model_params=self.model.default_params(),
            scenario_params=scenario_params,
            constants={
                "band_low": jnp.asarray(config.band_low),
                "band_high": jnp.asarray(config.band_high),
                "margin_low": jnp.asarray(config.margin_low),
                "margin_high": jnp.asarray(config.margin_high),
                "band_penalty": jnp.asarray(config.band_penalty),
            },
        )

    def reset(
        self,
        key: jax.Array,
        params: EnvParams[Params, PhScenarioParams],
    ) -> tuple[jax.Array, EnvState[Handle, PhScenarioState]]:
        scenario_key, model_key = split_step_keys(key)
        alk_key = jax.random.fold_in(scenario_key, 1)
        alk_drift = jax.random.uniform(alk_key, minval=-0.5, maxval=0.5) * params.scenario_params.alk_drift_clip
        alkalinity = jnp.clip(
            params.scenario_params.alk_mean + alk_drift,
            params.scenario_params.alk_min,
            params.scenario_params.alk_max,
        )
        influent = jnp.stack((alkalinity - params.scenario_params.acid_mean, alkalinity))
        scenario_state = PhScenarioState(
            step_count=jnp.asarray(0, dtype=jnp.int32),
            flow_drift=jnp.asarray(0.0),
            acid_drift=jnp.asarray(0.0),
            alk_drift=alk_drift,
            flow_slug=pulse_train.reset(),
            acid_slug=pulse_train.reset(),
            disturbance_schedule=_disturbance_schedule(self.config),
            initial_status=initial_status(),
            last_observation=jnp.zeros(self.observation_space.shape, dtype=self.observation_space.dtype),
            last_metrics=PhMetrics.zeros(self.observation_space.dtype),
        )
        handle, sensors, status = self.model.init(
            model_key,
            params.model_params,
            _initial_exogenous(self.config, params.scenario_params, influent, _flow_ceiling_m3h(self.model)),
        )
        observation = _observation(sensors, self.config, params.constants, self.observation_space.dtype)
        metrics = _initial_metrics(sensors, self.config, self.observation_space.dtype)
        scenario_state = replace(
            scenario_state,
            initial_status=status,
            last_observation=observation,
            last_metrics=metrics,
        )
        return observation, EnvState(
            handle=handle,
            scenario_state=scenario_state,
            time_index=jnp.asarray(0, dtype=jnp.int32),
            episode_step=jnp.asarray(0, dtype=jnp.int32),
        )

    def step(
        self,
        key: jax.Array,
        state: EnvState[Handle, PhScenarioState],
        action: jax.Array,
        params: EnvParams[Params, PhScenarioParams],
    ) -> tuple[jax.Array, EnvState[Handle, PhScenarioState], jax.Array, jax.Array, dict[str, jax.Array]]:
        if action.shape != (2,):
            raise ValueError(f"pH neutralization action must have shape (2,), got {action.shape}")
        action = jnp.clip(action, jnp.asarray((0.0, 0.0)), jnp.asarray((self.config.pump_1_max, self.config.pump_2_max)))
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
            carry: IntervalCarry[Handle, PhScenarioState, PhMetrics],
            index: jax.Array,
        ) -> IntervalProposal[Handle, PhScenarioState, PhMetrics]:
            interval_rng = interval_key(interval_root_key, index)
            next_scenario, exogenous, source_metrics = _scenario_step(
                self.config,
                params.scenario_params,
                carry.scenario_state,
                interval_key(interval_rng, 3),
                _flow_ceiling_m3h(self.model),
            )
            next_handle, sensors, status = self.model.step(
                carry.handle,
                {"pump_1": action[0], "pump_2": action[1]},
                exogenous,
                interval_key(interval_rng, 17),
                params.model_params,
            )
            observation = _observation(sensors, self.config, params.constants, self.observation_space.dtype)
            metrics = _make_metrics(
                sensors,
                source_metrics,
                self.config,
                params.constants,
                self.observation_space.dtype,
            )
            next_scenario = replace(
                next_scenario,
                initial_status=status,
                last_observation=observation,
                last_metrics=metrics,
            )
            reward = -(metrics.band_cost + metrics.naoh_cost)
            return IntervalProposal(next_handle, next_scenario, observation, reward, status, metrics)

        final = scan_intervals(initial, jnp.arange(1, dtype=jnp.int32), transition)
        done = ~final.active
        next_state = EnvState(
            handle=final.handle,
            scenario_state=final.scenario_state,
            time_index=state.time_index + 1,
            episode_step=state.episode_step + 1,
        )
        info = _step_info(final.status, final.metrics, final.observation, done)
        reset_observation, reset_state = self.reset(reset_key, params)
        observation, next_state = auto_reset(done, final.observation, next_state, reset_observation, reset_state)
        return observation, next_state, final.reward_sum, done, info


def make_ph_neutralization_environment(
    config: PhNeutralizationConfig | None = None,
) -> PhNeutralizationEnvironment:
    if config is None:
        config = PhNeutralizationConfig()
    model = _build_model(config)
    flow_high = _flow_sensor_high(config)
    observation_space = BoundedArraySpace(
        (5,),
        (0.0, 0.0, 0.0, 0.0, 0.0),
        (1.0, 1.0, flow_high / config.flow_obs_scale, 1.0, 1.0),
    )
    action_space = BoundedArraySpace(
        (2,),
        (0.0, 0.0),
        (config.pump_1_max, config.pump_2_max),
    )
    return PhNeutralizationEnvironment(config, model, observation_space, action_space)


def _observation(
    sensors: Mapping[str, jax.Array],
    config: PhNeutralizationConfig,
    constants: Mapping[str, jax.Array],
    dtype: jnp.dtype,
) -> jax.Array:
    flow_l_per_min = sensors["flow"] * 1000.0 * HOURS_PER_MINUTE
    values = jnp.stack((sensors["ph_1"], sensors["ph_2"], flow_l_per_min, sensors["pump_1"], sensors["pump_2"]))
    flow_high = _flow_sensor_high(config)
    target_high = jnp.asarray((1.0, 1.0, flow_high / config.flow_obs_scale, 1.0, 1.0))
    return normalize_observation(
        values,
        jnp.zeros((5,)),
        jnp.asarray((14.0, 14.0, flow_high, config.pump_1_max, config.pump_2_max)),
        jnp.zeros((5,)),
        target_high,
        dtype,
    )


def _initial_metrics(sensors: Mapping[str, jax.Array], config: PhNeutralizationConfig, dtype: jax.typing.DTypeLike) -> PhMetrics:
    zero = jnp.zeros((), dtype=dtype)
    return PhMetrics(
        reference_ph_1=sensors["ph_1_reference"].astype(dtype),
        reference_ph_2=sensors["ph_2_reference"].astype(dtype),
        measured_ph_1=sensors["ph_1"].astype(dtype),
        measured_ph_2=sensors["ph_2"].astype(dtype),
        flow=(sensors["flow"] * 1000.0 * HOURS_PER_MINUTE).astype(dtype),
        realized_dose=jnp.zeros((2,), dtype=dtype),
        hrt_min=jnp.asarray((config.volume_1 + config.volume_2) * 1000.0 / config.mean_flow, dtype=dtype),
        acid=zero,
        alkalinity=zero,
        flow_pulse=zero,
        acid_pulse=zero,
        event_flow=zero,
        band_violation=zero,
        margin_violation=zero,
        band_cost=zero,
        naoh_cost=zero,
    )


def _make_metrics(
    sensors: Mapping[str, jax.Array],
    source: Mapping[str, jax.Array],
    config: PhNeutralizationConfig,
    constants: Mapping[str, jax.Array],
    dtype: jax.typing.DTypeLike,
) -> PhMetrics:
    reference_ph = sensors["ph_2_reference"]
    violation = jnp.maximum(constants["band_low"] - reference_ph, 0.0) + jnp.maximum(reference_ph - constants["band_high"], 0.0)
    margin_violation = jnp.maximum(constants["margin_low"] - reference_ph, 0.0) + jnp.maximum(reference_ph - constants["margin_high"], 0.0)
    realized = jnp.stack((sensors["pump_1"], sensors["pump_2"]))
    band_cost = constants["band_penalty"] * violation**2 * config.dt
    naoh_cost = config.naoh_price_per_kg * (NAOH_MOLAR_MASS_G_PER_MOL / 1000.0) * jnp.sum(realized) * config.dt
    flow_l_per_min = sensors["flow"] * 1000.0 * HOURS_PER_MINUTE
    metrics = PhMetrics(
        reference_ph_1=sensors["ph_1_reference"],
        reference_ph_2=reference_ph,
        measured_ph_1=sensors["ph_1"],
        measured_ph_2=sensors["ph_2"],
        flow=flow_l_per_min,
        realized_dose=realized,
        hrt_min=(config.volume_1 + config.volume_2) * 1000.0 / flow_l_per_min,
        acid=source["acid"],
        alkalinity=source["alkalinity"],
        flow_pulse=source["flow_pulse"],
        acid_pulse=source["acid_pulse"],
        event_flow=source["event_flow"],
        band_violation=violation,
        margin_violation=margin_violation,
        band_cost=band_cost,
        naoh_cost=naoh_cost,
    )
    def cast_metric(value: jax.Array):
        return value.astype(dtype)

    return jax.tree.map(cast_metric, metrics)


def _step_info(status: StepStatus, metrics: PhMetrics, terminal_observation: jax.Array, truncated: jax.Array):
    return {
        "terminal_observation": terminal_observation,
        **status_info(status, jnp.asarray(False)),
        "truncated": truncated,
        "reference_ph_1": metrics.reference_ph_1,
        "reference_ph_2": metrics.reference_ph_2,
        "measured_ph_1": metrics.measured_ph_1,
        "measured_ph_2": metrics.measured_ph_2,
        "flow": metrics.flow,
        "hrt_min": metrics.hrt_min,
        "acid": metrics.acid,
        "alkalinity": metrics.alkalinity,
        "flow_pulse": metrics.flow_pulse,
        "acid_pulse": metrics.acid_pulse,
        "event_flow": metrics.event_flow,
        "realized_dose": metrics.realized_dose,
        "band_violation": metrics.band_violation,
        "margin_violation": metrics.margin_violation,
        "band_cost": metrics.band_cost,
        "naoh_cost": metrics.naoh_cost,
}


def _flow_ceiling_m3h(model: BoundModel) -> jax.Array:
    influent = next(spec for spec in model.specs.exogenous if spec.name == "influent")
    if influent.fields is None:
        raise TypeError("influent must declare stream fields")
    return jnp.asarray(influent.fields["flow"].high)
