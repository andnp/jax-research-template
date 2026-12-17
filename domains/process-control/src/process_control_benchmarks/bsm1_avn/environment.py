from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import timedelta
from functools import lru_cache
from importlib.resources import files

import jax
import jax.numpy as jnp
import numpy as np
from process_control._jax_dataclass import jax_dataclass
from process_control.actuators.duty_cycle import is_on
from process_control.economics.de_abwag import assessed_annual_levy_eur
from process_control.economics.eu_ets_2025 import ALLOWANCE_EUR_PER_KG_CO2E
from process_control.economics.eurostat_electricity_2026s1 import ELECTRICITY_EUR_PER_KWH
from process_control.economics.gwp_ipcc_ar6 import N2O_GWP_100
from process_control.economics.methanex_methanol_2026q4 import METHANOL_EUR_PER_KG_COD
from process_control.feeds.bsm1_external_carbon import EXTERNAL_CARBON_COD_G_M3
from process_control.feeds.bsm1_external_carbon import stream as external_carbon_stream
from process_control.feeds.bsm1_profiles import bsm1_influent, bsm1_influent_profiles
from process_control.integration_records import AdvanceStatus
from process_control.kinetics import ZERO_CELSIUS
from process_control.model import BoundModel, Handle, Params, StepStatus
from process_control.permits.de_abwv_annex1 import ABWV_CLASS_4
from process_control.plants.activated_sludge import settled_state
from process_control.scenarios import tabular_influent
from process_control.scenarios.tabular_influent import NO_RANDOMIZATION, TabularInfluentParams, TabularInfluentState
from process_control.streams import Stream
from process_control.units.asmg1.composition import asmg1_composition
from process_control.units.asmg1.parameters import ASMG1Params
from process_control.units.asmg1.schema import ASMG1_SCHEMA
from process_control.units.bsm1_oxygen import BSM1_PRESSURE_PA

from process_control_benchmarks.bsm1.config import Fixed, InfluentTemperature, Open, RecordedTemperature, SeasonalTemperature
from process_control_benchmarks.bsm1.model import HANDLE_LIMITS, OPEN_LOOP_LAYER_TSS
from process_control_benchmarks.bsm1_avn.compliance import AvNComplianceState
from process_control_benchmarks.bsm1_avn.compliance import advance as advance_compliance
from process_control_benchmarks.bsm1_avn.compliance import reset as reset_compliance
from process_control_benchmarks.bsm1_avn.config import AVN_OBSERVATION_SCALES, AVN_OBSERVATIONS, BSM1AvNConfig
from process_control_benchmarks.bsm1_avn.initial_state import BSM1AvNInitialState, avn_layout_with_carbon, seeded_reactors
from process_control_benchmarks.bsm1_avn.model import KLAParams, build_bsm1_avn_model
from process_control_benchmarks.environment import EnvParams, EnvState
from process_control_benchmarks.episode import status_info
from process_control_benchmarks.rollout import IntervalCarry, IntervalProposal, interval_key, scan_intervals, split_step_keys
from process_control_benchmarks.spaces import BoundedArraySpace

REWARD_SCALE = 0.03
_CARBON_COD_KG_M3 = EXTERNAL_CARBON_COD_G_M3 / 1000.0
_DAY_H = 24.0
_INTERVAL_H = 1.0 / 60.0
_INTERVALS_PER_DECISION = 60
@jax_dataclass
class AvNScenarioState:
    influent: TabularInfluentState
    temperature_phase: jax.Array
    time_h: jax.Array
    step_count: jax.Array
    initial_status: StepStatus
    last_sensors: dict[str, jax.Array]
    compliance: AvNComplianceState


@dataclass(frozen=True, eq=False)
class BSM1AvNEnvironment:
    config: BSM1AvNConfig
    model: BoundModel
    influent_params: TabularInfluentParams
    observation_space: BoundedArraySpace
    action_space: BoundedArraySpace
    record_years: jax.Array
    annual_influent_flow_m3: float

    def default_params(self) -> EnvParams[Params, None]:
        return EnvParams(self.model.default_params(), None, {})

    def reset(self, key: jax.Array, params: EnvParams[Params, None]) -> tuple[jax.Array, EnvState[Handle, AvNScenarioState]]:
        scenario_key, model_key = jax.random.split(key)
        influent_key, phase_key = jax.random.split(scenario_key)
        influent = tabular_influent.reset(self.influent_params, influent_key)
        phase = _initial_temperature_phase(self.config, phase_key)
        actions = _default_action_values(self.config)
        exogenous = _exogenous(self.config, self.influent_params, influent, phase, jnp.asarray(0.0), actions)
        handle, sensors, status = self.model.init(model_key, params.model_params, exogenous)
        compliance = reset_compliance()
        observation = _observation(sensors, compliance, jnp.asarray(0.0), actions, self.config, self.action_space)
        scenario = AvNScenarioState(influent, phase, jnp.asarray(0.0), jnp.asarray(0, jnp.int32), status, sensors, compliance)
        return observation, EnvState(handle, scenario, jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32))

    def step(
        self,
        key: jax.Array,
        state: EnvState[Handle, AvNScenarioState],
        action: jax.Array,
        params: EnvParams[Params, None],
    ) -> tuple[jax.Array, EnvState[Handle, AvNScenarioState], jax.Array, jax.Array, dict[str, jax.Array]]:
        if action.shape != self.action_space.shape:
            raise ValueError(f"AvN action must have shape {self.action_space.shape}, got {action.shape}")
        action = jnp.clip(jnp.asarray(action, jnp.float32), self.action_space.low, self.action_space.high)
        do_setpoint, aerated_fraction, carbon_flow = action[:3]
        wastage = action[3] if self.action_space.shape[0] == 4 else jnp.asarray(
            self.config.wastage.value if isinstance(self.config.wastage, Fixed) else 385.0 / 24.0
        )
        key_root, reset_key = split_step_keys(key)
        action_values = {
            "do_setpoint": do_setpoint.astype(jnp.float64),
            "aerated_fraction": aerated_fraction.astype(jnp.float64),
            "carbon_flow": carbon_flow.astype(jnp.float64),
            "q_w": wastage.astype(jnp.float64),
        }
        scenario_state = state.scenario_state
        initial_observation = _observation(
            scenario_state.last_sensors,
            scenario_state.compliance,
            scenario_state.time_h,
            action_values,
            self.config,
            self.action_space,
        )
        initial = IntervalCarry(
            state.handle,
            scenario_state,
            jnp.asarray(0.0),
            jnp.asarray(True),
            scenario_state.initial_status,
            initial_observation,
            jnp.asarray(0.0),
        )

        def transition(
            carry: IntervalCarry[Handle, AvNScenarioState, jax.Array], index: jax.Array
        ) -> IntervalProposal[Handle, AvNScenarioState, jax.Array]:
            current = carry.scenario_state
            key = interval_key(key_root, index)
            exogenous = _exogenous(
                self.config,
                self.influent_params,
                current.influent,
                current.temperature_phase,
                current.time_h,
                action_values,
            )
            active_mode = is_on(current.time_h, action_values["aerated_fraction"], 24.0 / 60.0)
            interval_params = _interval_params(params.model_params, active_mode)
            model_action = {
                f"do_setpoint_{index}": action_values["do_setpoint"] for index in (3, 4, 5)
            } | {"carbon_flow": action_values["carbon_flow"]}
            if self.action_space.shape[0] == 4:
                model_action["q_w"] = action_values["q_w"]
            handle, sensors, status = self.model.step(
                carry.handle, model_action, exogenous, key, interval_params
            )
            time_h = current.time_h + _INTERVAL_H
            compliance = _advance_interval_compliance(
                current.compliance,
                current.last_sensors,
                sensors,
                self.config,
                self.record_years,
                current.temperature_phase,
                time_h,
                action_values,
            )
            scenario = AvNScenarioState(
                tabular_influent.advance(
                    current.influent,
                    self.influent_params,
                    jnp.asarray(_INTERVAL_H),
                    jax.random.fold_in(key, 1),
                ),
                current.temperature_phase,
                time_h,
                current.step_count + 1,
                status,
                sensors,
                compliance,
            )
            observation = _observation(
                current.last_sensors,
                compliance,
                current.time_h,
                action_values,
                self.config,
                self.action_space,
            )
            return IntervalProposal(
                handle,
                scenario,
                observation,
                jnp.asarray(0.0),
                status,
                jnp.asarray(0.0),
            )

        final = scan_intervals(initial, jnp.arange(_INTERVALS_PER_DECISION, dtype=jnp.int32), transition)
        handle, scenario = final.handle, final.scenario_state
        observation = final.observation
        status = final.status
        done = status.integration_status != AdvanceStatus.SUCCESS
        scenario = AvNScenarioState(
            scenario.influent,
            scenario.temperature_phase,
            scenario.time_h,
            state.scenario_state.step_count + 1,
            status,
            scenario.last_sensors,
            scenario.compliance,
        )
        next_state = EnvState(handle, scenario, state.time_index + _INTERVALS_PER_DECISION, state.episode_step + 1)
        info = _score_decision(
            state.scenario_state.last_sensors,
            scenario.last_sensors,
            state.scenario_state.compliance,
            scenario.compliance,
            self.annual_influent_flow_m3,
            self.config,
            action_values,
        )
        info.update(status_info(status, jnp.asarray(False)))
        info["terminal_observation"] = observation
        return observation, next_state, info["reward"].astype(jnp.float32), done, info


def make_bsm1_avn_environment(config: BSM1AvNConfig | None = None) -> BSM1AvNEnvironment:
    if not jax.config.jax_enable_x64:
        raise RuntimeError("BSM1-AvN requires float64 plant integration")
    selected = BSM1AvNConfig() if config is None else config
    if selected.initial_state is None:
        selected = replace(
            selected,
            initial_state=_initial_state_for(selected.biology_params, selected.composite_window_hours),
        )
    layout = avn_layout_with_carbon(selected.biology_params)
    model = build_bsm1_avn_model(selected, selected.initial_state)
    influent_params = bsm1_influent(layout.biology, selected.influent)
    action_low = [0.3, 0.3, 0.0]
    action_high = [3.0, 1.0, 5.0 / 24.0]
    if isinstance(selected.wastage, Open):
        action_low.append(0.0 if selected.wastage.low is None else selected.wastage.low)
        action_high.append(HANDLE_LIMITS["q_w"][1] if selected.wastage.high is None else selected.wastage.high)
    action_space = BoundedArraySpace((len(action_low),), tuple(action_low), tuple(action_high))
    observation_count = len(AVN_OBSERVATIONS) + (1 if isinstance(selected.wastage, Open) else 0)
    observation_space = BoundedArraySpace((observation_count,), 0.0, 1.0)
    record_years = _record_years(selected)
    annual_flow = float(np.mean(bsm1_influent_profiles()["dry"].flow) * 24.0 * 365.0)
    return BSM1AvNEnvironment(selected, model, influent_params, observation_space, action_space, record_years, annual_flow)


def _calculate_initial_state(config: BSM1AvNConfig, days: int = 30) -> BSM1AvNInitialState:
    if days < 30:
        raise ValueError("the ASMG1 pre-run must cover at least 30 days")
    layout = avn_layout_with_carbon(config.biology_params)
    reactors = jnp.asarray(seeded_reactors(config.biology_params), jnp.float64)
    layer_tss = jnp.asarray(OPEN_LOOP_LAYER_TSS, jnp.float64)
    seed_state = BSM1AvNInitialState(
        np.asarray(reactors),
        np.asarray(layer_tss),
        np.asarray(settled_state(layout, reactors, layer_tss)["settler"]),
        np.asarray(0.0),
    )
    dry_influent = replace(NO_RANDOMIZATION, profile_weights=(0.0, 1.0, 0.0, 0.0))
    pre_run_config = BSM1AvNConfig(
        initial_state=seed_state,
        composite_window_hours=config.composite_window_hours,
        influent=dry_influent,
        temperature=InfluentTemperature(),
        biology_params=config.biology_params,
        integrator="rk4",
        substeps=64,
        wastage=Fixed(385.0 / 24.0),
        sensor_noise=False,
    )
    environment = make_bsm1_avn_environment(pre_run_config)
    params = environment.default_params()
    action = jnp.asarray((2.0, 1.0, 0.0), jnp.float32)

    def advance(state: EnvState[Handle, AvNScenarioState], key: jax.Array):
        _, next_state, _, done, info = environment.step(key, state, action, params)
        return next_state, (done, info["effluent_nh4_mg_l"])

    _, initial = environment.reset(jax.random.key(0), params)
    keys = jax.random.split(jax.random.key(1), days * 24)

    def run(state: EnvState[Handle, AvNScenarioState], rng: jax.Array):
        return jax.lax.scan(advance, state, rng)

    final, (done, effluent_ammonium) = jax.jit(run)(initial, keys)
    if bool(jnp.any(done)):
        raise RuntimeError("ASMG1 initial-state pre-run did not complete successfully")
    plant = final.handle._state.plant
    final_reactors = jnp.stack([plant[name] for name in layout.reactors])
    final_layer_tss = ASMG1_SCHEMA.tss(plant["settler"])
    return BSM1AvNInitialState(
        np.asarray(jax.device_get(final_reactors)).copy(),
        np.asarray(jax.device_get(final_layer_tss)).copy(),
        np.asarray(jax.device_get(plant["settler"])).copy(),
        np.asarray(jax.device_get(effluent_ammonium[-1])).copy(),
    )


@lru_cache(maxsize=4)
def _initial_state_for(biology_params: ASMG1Params, composite_window_hours: float) -> BSM1AvNInitialState:
    if biology_params == ASMG1Params() and composite_window_hours == BSM1AvNConfig().composite_window_hours:
        resource = files("process_control_benchmarks.bsm1_avn").joinpath("default_initial_state.npz")
        with resource.open("rb") as data, np.load(data) as saved:
            return BSM1AvNInitialState(
                saved["reactors"].copy(),
                saved["layer_tss"].copy(),
                saved["settler_components"].copy(),
                saved["effluent_ammonium"].copy(),
            )
    config = BSM1AvNConfig(biology_params=biology_params, composite_window_hours=composite_window_hours)
    return _calculate_initial_state(config)


def _initial_temperature_phase(config: BSM1AvNConfig, key: jax.Array) -> jax.Array:
    if isinstance(config.temperature, SeasonalTemperature) and config.temperature.phase is None:
        return jax.random.uniform(key)
    if isinstance(config.temperature, RecordedTemperature):
        day = config.temperature.start_day
        if day is None:
            day = jax.random.randint(key, (), 0, config.temperature.series.shape[0] // 24)
        return jnp.asarray(day * 24.0, jnp.float64)
    return jnp.asarray(0.0, jnp.float64)


def _temperature(config: BSM1AvNConfig, profile: jax.Array, phase: jax.Array, time_h: jax.Array) -> jax.Array:
    match config.temperature:
        case InfluentTemperature():
            return profile
        case SeasonalTemperature(mean=mean, amplitude=amplitude, period_h=period, phase=configured_phase):
            start = phase if configured_phase is None else jnp.asarray(configured_phase)
            return mean + amplitude * jnp.sin(2.0 * jnp.pi * (time_h / period + start))
        case RecordedTemperature(series=series):
            position = jnp.mod(time_h + phase, series.size)
            lower = jnp.floor(position).astype(jnp.int32)
            fraction = position - lower
            upper = (lower + 1) % series.size
            return series[lower] * (1.0 - fraction) + series[upper] * fraction


def _exogenous(
    config: BSM1AvNConfig,
    params: TabularInfluentParams,
    state: TabularInfluentState,
    phase: jax.Array,
    time_h: jax.Array,
    actions: Mapping[str, jax.Array],
) -> dict[str, object]:
    profile, profile_temperature = tabular_influent.influent(state, params)
    temperature = _temperature(config, profile_temperature, phase, time_h)
    influent = replace(profile, temperature_k=temperature + ZERO_CELSIUS)
    quality = influent.components @ asmg1_composition(config.biology_params)[:, 2]
    q_r = jnp.asarray(18446.0 / 24.0, jnp.float64)
    q_w = actions["q_w"]
    return {
        "influent": _stream_fields(influent),
        "external_carbon": _stream_fields(
            external_carbon_stream(actions["carbon_flow"], ASMG1_SCHEMA, jnp.asarray(288.15), jnp.asarray(BSM1_PRESSURE_PA))
        ),
        "drive_kla_1": jnp.asarray(0.0),
        "drive_kla_2": jnp.asarray(0.0),
        "drive_q_r": q_r,
        **({} if isinstance(config.wastage, Open) else {"drive_q_w": q_w}),
        "q_underflow": q_r + q_w,
        "temperature": temperature,
        "temperature_k": temperature + ZERO_CELSIUS,
        "influent_flow": influent.flow,
        "influent_n_rate": influent.flow * quality / 1000.0,
    }


def _stream_fields(stream: Stream) -> dict[str, jax.Array]:
    return {"flow": stream.flow, "components": stream.components, "temperature_k": stream.temperature_k, "pressure_pa": stream.pressure_pa}


def _default_action_values(config: BSM1AvNConfig) -> dict[str, jax.Array]:
    return {
        "do_setpoint": jnp.asarray(1.65, jnp.float64),
        "aerated_fraction": jnp.asarray(1.0, jnp.float64),
        "carbon_flow": jnp.asarray(0.0, jnp.float64),
        "q_w": jnp.asarray(config.wastage.value if isinstance(config.wastage, Fixed) else 385.0 / 24.0, jnp.float64),
    }


def _record_years(config: BSM1AvNConfig) -> jax.Array:
    if not isinstance(config.temperature, RecordedTemperature) or config.temperature.record_start_date is None:
        return jnp.zeros((1,), jnp.int32)
    start = config.temperature.record_start_date
    years = tuple((start + timedelta(days=day)).year for day in range(config.temperature.series.size // 24))
    return jnp.asarray(years, jnp.int32)


def _calendar_year(config: BSM1AvNConfig, years: jax.Array, phase: jax.Array, time_h: jax.Array) -> jax.Array:
    if not isinstance(config.temperature, RecordedTemperature) or config.temperature.record_start_date is None:
        return jnp.asarray(0, jnp.int32)
    day = jnp.floor(jnp.mod(phase + time_h + 1e-6, config.temperature.series.size) / 24.0).astype(jnp.int32)
    return years[day]


def _interval_params(params: Params, active: jax.Array) -> Params:
    from process_control.controllers.pid_instrument import PIDLoopParams

    instruments = dict(params.instruments)
    for name in ("kla_3_actuator", "kla_4_actuator", "kla_5_actuator"):
        actuator_params = instruments[name]
        if not isinstance(actuator_params, KLAParams):
            raise TypeError(f"{name} has an unexpected actuator parameter type")
        instruments[name] = replace(actuator_params, active=active)
    for name in ("kla_3_loop", "kla_4_loop", "kla_5_loop"):
        loop_params = instruments[name]
        if not isinstance(loop_params, PIDLoopParams):
            raise TypeError(f"{name} has an unexpected controller parameter type")
        instruments[name] = replace(loop_params, mode=jnp.where(active, 1, 2).astype(jnp.int32))
    return replace(params, instruments=instruments)


def _advance_interval_compliance(
    state: AvNComplianceState,
    start: Mapping[str, jax.Array],
    end: Mapping[str, jax.Array],
    config: BSM1AvNConfig,
    years: jax.Array,
    phase: jax.Array,
    time_h: jax.Array,
    actions: Mapping[str, jax.Array],
) -> AvNComplianceState:
    volume = end["effluent_flow_m3"] - start["effluent_flow_m3"]
    component_load = end["effluent_load_g"] - start["effluent_load_g"]
    nh4 = component_load[ASMG1_SCHEMA.index("s_nh4")]
    nges = nh4 + component_load[ASMG1_SCHEMA.index("s_no2")] + component_load[ASMG1_SCHEMA.index("s_no3")]
    temperature_hours = end["temperature_h"] - start["temperature_h"]
    year = _calendar_year(config, years, phase, time_h)
    return advance_compliance(
        state,
        volume,
        nh4,
        nges,
        temperature_hours,
        year,
        actions["aerated_fraction"],
        actions["carbon_flow"],
        jnp.asarray(_INTERVAL_H),
        config.composite_window_hours,
    )


def _observation(
    sensors: Mapping[str, jax.Array],
    compliance: AvNComplianceState,
    time_h: jax.Array,
    actions: Mapping[str, jax.Array],
    config: BSM1AvNConfig,
    action_space: BoundedArraySpace,
) -> jax.Array:
    values = [
        sensors["s_nh4_5"],
        sensors["s_no2_5"],
        sensors["s_no3_5"],
        sensors["oxygen_5"],
        sensors["s_no3_2"],
        sensors["influent_flow"],
        sensors["influent_s_nh4"],
        compliance.rolling_nh4,
        compliance.rolling_nges,
        jnp.sin(2.0 * jnp.pi * jnp.mod(time_h, 24.0) / 24.0),
        jnp.cos(2.0 * jnp.pi * jnp.mod(time_h, 24.0) / 24.0),
        sensors["temperature"],
        actions["do_setpoint"],
        compliance.last_action_aerated_fraction,
        compliance.last_action_carbon_flow,
    ]
    if action_space.shape[0] == 4:
        values.append(sensors["q_w"])
        scales = (*AVN_OBSERVATION_SCALES, HANDLE_LIMITS["q_w"][1])
    else:
        scales = AVN_OBSERVATION_SCALES
    del config
    return (jnp.stack(values) / jnp.asarray(scales)).astype(jnp.float32)


def _score_decision(
    start: Mapping[str, jax.Array],
    end: Mapping[str, jax.Array],
    start_compliance: AvNComplianceState,
    end_compliance: AvNComplianceState,
    annual_flow_m3: float,
    config: BSM1AvNConfig,
    actions: Mapping[str, jax.Array],
) -> dict[str, jax.Array]:
    delta = {name: end[name] - start[name] for name in end if name in start}
    aeration_eur = delta["aeration_kwh"] * ELECTRICITY_EUR_PER_KWH
    pumping_eur = delta["pumping_kwh"] * ELECTRICITY_EUR_PER_KWH
    mixing_eur = delta["mixing_kwh"] * ELECTRICITY_EUR_PER_KWH
    carbon_eur = delta["carbon_volume_m3"] * _CARBON_COD_KG_M3 * METHANOL_EUR_PER_KG_COD
    n2o_n_kg = delta["stripped_n2o_n_kg"]
    n2o_eur = n2o_n_kg * (44.0 / 28.0) * N2O_GWP_100 * ALLOWANCE_EUR_PER_KG_CO2E
    starting_levy = _assessed_levy(start_compliance, annual_flow_m3)
    base_levy = assessed_annual_levy_eur(ABWV_CLASS_4.total_n_mg_l, annual_flow_m3, 0.0, 0)
    starting_levy = jnp.where(
        start_compliance.levy_assessment_year != end_compliance.levy_assessment_year,
        base_levy,
        starting_levy,
    )
    permit_increment = _assessed_levy(end_compliance, annual_flow_m3) - starting_levy
    total = aeration_eur + pumping_eur + mixing_eur + carbon_eur + n2o_eur + permit_increment
    flow = jnp.maximum(delta["effluent_flow_m3"], jnp.finfo(delta["effluent_flow_m3"].dtype).tiny)
    effluent = delta["effluent_load_g"] / flow
    quality = effluent @ asmg1_composition(config.biology_params)
    no2 = effluent[ASMG1_SCHEMA.index("s_no2")]
    no3 = effluent[ASMG1_SCHEMA.index("s_no3")]
    influent_n = delta["influent_n_kg"]
    return {
        "reward": -REWARD_SCALE * total,
        "aeration_eur": aeration_eur,
        "pumping_eur": pumping_eur,
        "mixing_eur": mixing_eur,
        "energy_eur": aeration_eur + pumping_eur + mixing_eur,
        "carbon_proxy_eur": carbon_eur,
        "n2o_eur": n2o_eur,
        "permit_levy_increment_eur": permit_increment,
        "constraint_cost": (
            end_compliance.nh4_violation_count - start_compliance.nh4_violation_count
            + end_compliance.nges_violation_count - start_compliance.nges_violation_count
        ),
        "total_cost_eur": total,
        "n2o_n_kg": n2o_n_kg,
        "influent_n_kg": influent_n,
        "n2o_emission_factor": n2o_n_kg / jnp.maximum(influent_n, jnp.finfo(influent_n.dtype).tiny),
        "effluent_nh4_mg_l": effluent[ASMG1_SCHEMA.index("s_nh4")],
        "effluent_no2_mg_l": no2,
        "effluent_no3_mg_l": no3,
        "effluent_tn_mg_l": quality[2],
        "effluent_n_ges_mg_l": effluent[ASMG1_SCHEMA.index("s_nh4")] + no2 + no3,
        "rolling_24h_effluent_nh4_mg_l": end_compliance.rolling_nh4,
        "rolling_24h_effluent_n_ges_mg_l": end_compliance.rolling_nges,
        "composite_nh4_mg_l": end_compliance.last_composite_nh4,
        "composite_n_ges_mg_l": end_compliance.last_composite_nges,
        "composite_assessed": end_compliance.last_composite_assessed,
        "composite_count": end_compliance.composite_count,
        "assessed_composite_count": end_compliance.assessed_composite_count,
        "nh4_violation_count": end_compliance.nh4_violation_count,
        "n_ges_violation_count": end_compliance.nges_violation_count,
        "maximum_n_ges_exceedance_percent": end_compliance.maximum_nges_exceedance_percent,
        "nitrite_share_oxidized_n": no2 / jnp.maximum(no2 + no3, jnp.finfo(no2.dtype).tiny),
        "do_setpoint": actions["do_setpoint"],
        "aerated_fraction": actions["aerated_fraction"],
        "carbon_flow_m3_h": actions["carbon_flow"],
    }


def _assessed_levy(compliance: AvNComplianceState, annual_flow_m3: float) -> jax.Array:
    return assessed_annual_levy_eur(
        ABWV_CLASS_4.total_n_mg_l,
        annual_flow_m3,
        compliance.annual_maximum_nges_exceedance_percent,
        compliance.annual_nges_violation_count,
    )
