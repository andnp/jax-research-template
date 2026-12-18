from collections.abc import Mapping
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.conservation.transfers import liquid_transfer_ledger
from process_control.disturbances.generator import (
    DisturbanceSpec,
    DisturbanceState,
    advance_disturbances,
    apply_disturbances,
    required_disturbance_slots,
)
from process_control.fields import PrescribedContext
from process_control.flowsheet import FlowsheetReport, Node, Port, build_flowsheet
from process_control.instrumentation import (
    ActuatorBinding,
    InputSignalSpec,
    Instrumentation,
    IntervalIntegral,
    LevelSensor,
    LevelSensorParams,
    PassthroughInstrument,
    RampLimitedPump,
    RampPumpParams,
    SensorBinding,
    draw_shortfall_read,
)
from process_control.inventory import HoldupState, IdentityChart
from process_control.ledger import LedgerSpec
from process_control.model import (
    ActionSpec,
    BoundModel,
    ExogenousSpec,
    FieldSpec,
    Handle,
    Interface,
    Params,
    SensorSpec,
    StepStatus,
    bind,
)
from process_control.scenarios.diurnal_source import DiurnalFlowParams
from process_control.streams import Stream
from process_control.units.holdup import DRAW_INTERLOCK, HoldupParams, OverflowLaw, VariableHoldup, holdup_policy

from process_control_benchmarks.chlorine.composition import (
    CHLORINE_DISTURBANCE_EFFECTS,
    ChlorineInfluentState,
    DemandCompositionParams,
    influent_step,
    reset_influent,
)
from process_control_benchmarks.environment import EnvParams, EnvState
from process_control_benchmarks.observations import normalize_observation
from process_control_benchmarks.rollout import (
    IntervalCarry,
    IntervalProposal,
    interval_key,
    scan_intervals,
    split_step_keys,
)
from process_control_benchmarks.spaces import BoundedArraySpace
from process_control_benchmarks.status import initial_status, status_info


@dataclass(frozen=True)
class EqualizationTankConfig:
    dt: float = 0.25
    decision_intervals: int = 1
    tank_max_level: float = 5.0
    tank_min_level: float = 0.0
    tank_area: float = 60.0
    pump_max_flow: float = 150.0
    pump_min_flow: float = 0.0
    pump_max_ramp_rate: float = 100.0
    target_level_fraction: float = 0.5
    level_noise_std: float = 0.02
    level_t90: float = 0.25
    mean_flow: float = 75.0
    diurnal_amplitude: float = 20.0
    min_flow: float = 50.0
    max_flow: float = 100.0
    demand_offset: float = 0.0
    flow_demand_coefficient: float = 0.005
    demand_noise_std: float = 0.01
    drift_scale: float = 0.2
    steps_per_day: int = 96
    parameter_draw_scale: float = 0.0
    parameter_drift_scale: float = 0.0
    parameter_drift_persistence: float = 0.99
    flow_rate_weight: float = 1.0
    flow_deviation_weight: float = 1.0
    level_band_weight: float = 20.0
    level_band_low: float = 0.15
    level_band_high: float = 0.85
    overflow_penalty: float = 10.0
    unmet_outlet_penalty: float = 10.0
    disturbance_specs: tuple[DisturbanceSpec, ...] = ()

    @property
    def disturbance_slot_count(self) -> int:
        return required_disturbance_slots(
            self.disturbance_specs,
            max_arrival_weight=max(self.max_flow / self.mean_flow, 1e-6),
        )

    @property
    def wet_volume_m3(self) -> float:
        """The tank's minimum wet volume: its configured floor, or one interval of full pump suction if larger.

        Near empty the dilution rate q / V outruns any explicit integrator step, so the wet boundary must hold
        a reserve the pump cannot drain within one control interval.
        """
        return max(self.tank_area * self.tank_min_level, self.pump_max_flow * self.dt)

    def __post_init__(self) -> None:
        if self.dt <= 0.0 or self.decision_intervals <= 0:
            raise ValueError("dt and decision intervals must be positive")
        if self.tank_area <= 0.0 or self.tank_max_level <= self.tank_min_level:
            raise ValueError("tank dimensions must define a positive volume range")
        if not self.tank_min_level >= 0.0 or not self.tank_max_level > 0.0:
            raise ValueError("tank levels must satisfy minimum >= 0 and maximum > 0")
        if not 0.0 <= self.target_level_fraction <= 1.0:
            raise ValueError("target level fraction must be in [0, 1]")
        if self.min_flow < 0.0 or self.max_flow < self.min_flow:
            raise ValueError("inlet flow bounds must satisfy 0 <= minimum <= maximum")
        if self.pump_min_flow < 0.0 or self.pump_max_flow <= self.pump_min_flow:
            raise ValueError("pump bounds must satisfy 0 <= minimum < maximum")
        if self.pump_max_ramp_rate <= 0.0 or self.mean_flow <= 0.0:
            raise ValueError("pump ramp rate and mean flow must be positive")
        if not self.level_noise_std >= 0.0 or not self.level_t90 >= 0.0:
            raise ValueError("level sensor noise and response time must be non-negative")
        if not self.steps_per_day > 0:
            raise ValueError("steps per day must be positive")
        if not 0.0 <= self.level_band_low < self.level_band_high <= 1.0:
            raise ValueError("level band must satisfy 0 <= low < high <= 1")
        if not 0.0 <= self.parameter_draw_scale < 1.0 or self.parameter_drift_scale < 0.0:
            raise ValueError("parameter randomization must keep pump ramp rate positive")
        if not 0.0 <= self.parameter_drift_persistence < 1.0:
            raise ValueError("parameter drift persistence must be in [0, 1)")
        weights = (
            self.flow_rate_weight,
            self.flow_deviation_weight,
            self.level_band_weight,
            self.overflow_penalty,
            self.unmet_outlet_penalty,
        )
        if min(weights) < 0.0:
            raise ValueError("reward weights must be non-negative")


@jax_dataclass
class EqualizationScenarioParams:
    mean_flow: jax.Array
    diurnal_amplitude: jax.Array
    min_flow: jax.Array
    max_flow: jax.Array
    demand_offset: jax.Array
    flow_demand_coefficient: jax.Array
    demand_noise_std: jax.Array
    drift_scale: jax.Array
    parameter_draw_scale: jax.Array
    parameter_drift_scale: jax.Array
    parameter_drift_persistence: jax.Array


@jax_dataclass
class EqualizationMetrics:
    measured_level: jax.Array
    inlet_flow: jax.Array
    realized_outlet: jax.Array
    true_level: jax.Array
    requested_outlet: jax.Array
    inlet_volume: jax.Array
    outlet_volume: jax.Array
    overflow_volume: jax.Array
    overflow_flow: jax.Array
    unmet_outlet_flow: jax.Array
    unmet_outlet_volume: jax.Array
    flow_rate_penalty: jax.Array
    flow_deviation_penalty: jax.Array
    level_band_penalty: jax.Array
    overflow_penalty: jax.Array
    unmet_outlet_penalty: jax.Array

    @classmethod
    def zeros(cls, dtype: jnp.dtype):
        zero = jnp.zeros((), dtype=dtype)
        return cls(
            measured_level=zero,
            inlet_flow=zero,
            realized_outlet=zero,
            true_level=zero,
            requested_outlet=zero,
            inlet_volume=zero,
            outlet_volume=zero,
            overflow_volume=zero,
            overflow_flow=zero,
            unmet_outlet_flow=zero,
            unmet_outlet_volume=zero,
            flow_rate_penalty=zero,
            flow_deviation_penalty=zero,
            level_band_penalty=zero,
            overflow_penalty=zero,
            unmet_outlet_penalty=zero,
        )


@jax_dataclass
class EqualizationScenarioState:
    source: ChlorineInfluentState
    disturbance_state: DisturbanceState
    parameter_draw: jax.Array
    parameter_drift: jax.Array
    previous_outlet_flow: jax.Array
    initial_status: StepStatus
    last_observation: jax.Array
    last_metrics: EqualizationMetrics


@dataclass(frozen=True, eq=False)
class EqualizationTankEnvironment:
    config: EqualizationTankConfig
    model: BoundModel
    observation_space: BoundedArraySpace
    action_space: BoundedArraySpace

    def default_params(self) -> EnvParams[Params, EqualizationScenarioParams]:
        return EnvParams(
            model_params=self.model.default_params(),
            scenario_params=EqualizationScenarioParams(
                mean_flow=jnp.asarray(self.config.mean_flow),
                diurnal_amplitude=jnp.asarray(self.config.diurnal_amplitude),
                min_flow=jnp.asarray(self.config.min_flow),
                max_flow=jnp.asarray(self.config.max_flow),
                demand_offset=jnp.asarray(self.config.demand_offset),
                flow_demand_coefficient=jnp.asarray(self.config.flow_demand_coefficient),
                demand_noise_std=jnp.asarray(self.config.demand_noise_std),
                drift_scale=jnp.asarray(self.config.drift_scale),
                parameter_draw_scale=jnp.asarray(self.config.parameter_draw_scale),
                parameter_drift_scale=jnp.asarray(self.config.parameter_drift_scale),
                parameter_drift_persistence=jnp.asarray(self.config.parameter_drift_persistence),
            ),
            constants={
                "target_level": jnp.asarray(self.config.target_level_fraction * self.config.tank_max_level),
                "mean_flow": jnp.asarray(self.config.mean_flow),
                "flow_rate_weight": jnp.asarray(self.config.flow_rate_weight),
                "flow_deviation_weight": jnp.asarray(self.config.flow_deviation_weight),
                "level_band_weight": jnp.asarray(self.config.level_band_weight),
                "level_band_low": jnp.asarray(self.config.level_band_low),
                "level_band_high": jnp.asarray(self.config.level_band_high),
                "overflow_penalty": jnp.asarray(self.config.overflow_penalty),
                "unmet_outlet_penalty": jnp.asarray(self.config.unmet_outlet_penalty),
            },
        )

    def reset(
        self,
        key: jax.Array,
        params: EnvParams[Params, EqualizationScenarioParams],
    ) -> tuple[jax.Array, EnvState[Handle, EqualizationScenarioState]]:
        draw_key, init_key = split_step_keys(key)
        parameter_draw = jax.random.normal(draw_key)
        parameter_drift = jnp.asarray(0.0)
        scenario_state = EqualizationScenarioState(
            source=reset_influent(jax.random.fold_in(key, 2)),
            disturbance_state=DisturbanceState.create(
                self.config.disturbance_specs,
                jax.random.fold_in(key, 3),
                self.config.disturbance_slot_count,
            ),
            parameter_draw=parameter_draw,
            parameter_drift=parameter_drift,
            previous_outlet_flow=jnp.asarray(0.0),
            initial_status=initial_status(),
            last_observation=jnp.zeros((4,), dtype=self.observation_space.dtype),
            last_metrics=EqualizationMetrics.zeros(self.observation_space.dtype),
        )
        effective_params = _effective_model_params(params.model_params, scenario_state, params.scenario_params)
        handle, sensors, status = self.model.init(init_key, effective_params, _initial_exogenous(self.config, params))
        observation = _observation(sensors, self.config, params.constants, self.observation_space.dtype)
        inspected_tank = self.model.inspect(handle)["plant.tank"].value
        if not isinstance(inspected_tank, HoldupState):
            raise TypeError("equalization tank inspection must return HoldupState")
        initial_true_level = inspected_tank.volume_m3 / self.config.tank_area
        initial_unmet_outlet = jnp.maximum(sensors["outlet_command"] - sensors["outlet_flow"], 0.0)
        zero_penalty = jnp.zeros((), dtype=self.observation_space.dtype)
        initial_metrics = _make_metrics(
            sensors,
            initial_true_level,
            EqualizationMetrics.zeros(self.observation_space.dtype),
            0.0,
            initial_unmet_outlet,
            zero_penalty,
            zero_penalty,
            zero_penalty,
            zero_penalty,
            zero_penalty,
            self.observation_space.dtype,
        )
        scenario_state = replace(
            scenario_state,
            initial_status=status,
            previous_outlet_flow=sensors["outlet_flow"],
            last_observation=observation,
            last_metrics=initial_metrics,
        )
        state = EnvState(
            handle=handle,
            scenario_state=scenario_state,
            time_index=jnp.asarray(0, dtype=jnp.int32),
        )
        return observation, state

    def step(
        self,
        key: jax.Array,
        state: EnvState[Handle, EqualizationScenarioState],
        action: jax.Array,
        params: EnvParams[Params, EqualizationScenarioParams],
    ) -> tuple[
        jax.Array,
        EnvState[Handle, EqualizationScenarioState],
        jax.Array,
        jax.Array,
        dict[str, jax.Array],
    ]:
        if action.shape != (1,):
            raise ValueError(f"equalization action must have shape (1,), got {action.shape}")
        latched_action = jnp.clip(action[0], self.config.pump_min_flow, self.config.pump_max_flow)
        interval_root_key, _ = split_step_keys(key)
        initial = IntervalCarry(
            handle=state.handle,
            scenario_state=state.scenario_state,
            reward_sum=jnp.zeros((), dtype=params.constants["target_level"].dtype),
            active=jnp.asarray(True),
            status=state.scenario_state.initial_status,
            observation=state.scenario_state.last_observation,
            # Volumes sum accepted intervals within this decision, including partial progress.
            metrics=replace(
                state.scenario_state.last_metrics,
                inlet_volume=jnp.zeros_like(state.scenario_state.last_metrics.inlet_volume),
                outlet_volume=jnp.zeros_like(state.scenario_state.last_metrics.outlet_volume),
                overflow_volume=jnp.zeros_like(state.scenario_state.last_metrics.overflow_volume),
            ),
        )

        def transition(
            carry: IntervalCarry[Handle, EqualizationScenarioState, EqualizationMetrics],
            interval_index: jax.Array,
        ) -> IntervalProposal[Handle, EqualizationScenarioState, EqualizationMetrics]:
            current_scenario = carry.scenario_state
            current_interval_key = interval_key(interval_root_key, interval_index)
            next_scenario, exogenous = _scenario_step(
                self.config,
                params.scenario_params,
                current_scenario,
                state.time_index + interval_index,
                current_interval_key,
            )
            drift_key = interval_key(current_interval_key, 11)
            next_parameter_drift = _drift_step(
                current_scenario.parameter_drift,
                params.scenario_params,
                drift_key,
            )
            effective_params = _effective_model_params(
                params.model_params,
                replace(current_scenario, parameter_drift=next_parameter_drift),
                params.scenario_params,
            )
            next_scenario = replace(next_scenario, parameter_drift=next_parameter_drift)
            next_handle, sensors, model_status = self.model.step(
                carry.handle,
                {"outlet": latched_action},
                exogenous,
                interval_key(current_interval_key, 17),
                effective_params,
            )
            observation = _observation(sensors, self.config, params.constants, self.observation_space.dtype)
            inspected_tank = self.model.inspect(next_handle)["plant.tank"].value
            if not isinstance(inspected_tank, HoldupState):
                raise TypeError("equalization tank inspection must return HoldupState")
            true_level = inspected_tank.volume_m3 / self.config.tank_area
            outlet_flow = sensors["outlet_flow"]
            requested_outlet = sensors["outlet_command"]
            unmet_outlet_flow = jnp.maximum(requested_outlet - outlet_flow, 0.0)
            level_fraction = (sensors["level"] - self.config.tank_min_level) / (
                self.config.tank_max_level - self.config.tank_min_level
            )
            level_band_excursion = jnp.maximum(params.constants["level_band_low"] - level_fraction, 0.0) + jnp.maximum(
                level_fraction - params.constants["level_band_high"], 0.0
            )
            flow_rate_penalty = params.constants["flow_rate_weight"] * (
                (outlet_flow - current_scenario.previous_outlet_flow)
                / (self.config.pump_max_ramp_rate * self.config.dt)
            ) ** 2
            flow_deviation_penalty = params.constants["flow_deviation_weight"] * (
                (outlet_flow - params.constants["mean_flow"]) / params.constants["mean_flow"]
            ) ** 2
            level_band_penalty = params.constants["level_band_weight"] * level_band_excursion**2
            overflow_penalty = params.constants["overflow_penalty"] * (
                sensors["overflow_flow"] / self.config.pump_max_flow
            ) ** 2
            unmet_outlet_penalty = params.constants["unmet_outlet_penalty"] * (
                unmet_outlet_flow / self.config.pump_max_flow
            ) ** 2
            reward = -(
                flow_rate_penalty
                + flow_deviation_penalty
                + level_band_penalty
                + overflow_penalty
                + unmet_outlet_penalty
            )
            metrics = _make_metrics(
                sensors,
                true_level,
                carry.metrics,
                self.config.dt,
                unmet_outlet_flow,
                flow_rate_penalty,
                flow_deviation_penalty,
                level_band_penalty,
                overflow_penalty,
                unmet_outlet_penalty,
                self.observation_space.dtype,
            )
            committed_scenario = replace(
                next_scenario,
                previous_outlet_flow=sensors["outlet_flow"],
                last_observation=observation,
                last_metrics=metrics,
            )
            return IntervalProposal(next_handle, committed_scenario, observation, reward, model_status, metrics)

        final = scan_intervals(initial, jnp.arange(self.config.decision_intervals, dtype=jnp.int32), transition)
        handle, scenario_state, reward, _, model_status, observation, metrics = final
        next_time = state.time_index + self.config.decision_intervals
        done = jnp.asarray(False)
        next_state = EnvState(
            handle=handle,
            scenario_state=scenario_state,
            time_index=next_time,
        )
        info = _step_info(model_status, metrics)
        return observation, next_state, reward, done, info


def make_equalization_environment(
    config: EqualizationTankConfig | None = None,
) -> EqualizationTankEnvironment:
    if config is None:
        config = EqualizationTankConfig()
    model = _build_model(config)
    inlet_flow_high = _inlet_flow_high(config)
    observation_space = BoundedArraySpace(
        (4,),
        (config.tank_min_level / config.tank_max_level, 0.0, 0.0, -1.0),
        (1.0, 1.0, inlet_flow_high / config.pump_max_flow, 1.0),
    )
    action_space = BoundedArraySpace((1,), (config.pump_min_flow,), (config.pump_max_flow,))
    return EqualizationTankEnvironment(config, model, observation_space, action_space)


def _build_model(config: EqualizationTankConfig) -> BoundModel:
    inlet_flow_high = _inlet_flow_high(config)
    schema = ComponentSchema(
        names=("inert",),
        particulate=(False,),
        tss_factor=(0.0,),
        bases=(ComponentBasis("kg/m3", Quantity.PROXY, "inert"),),
    )
    unit = VariableHoldup(
        schema,
        inlets=("inlet",),
        draws=("outlet",),
        overflow="overflow",
        chart=IdentityChart(),
        overflow_law=OverflowLaw.CAPACITY,
        context=PrescribedContext(pressure_pa=101_325.0),
    )
    flowsheet = build_flowsheet(
        {
            "tank": Node(
                unit,
                HoldupParams(
                    v_min_m3=jnp.asarray(config.wet_volume_m3),
                    capacity_m3=jnp.asarray(config.tank_area * config.tank_max_level),
                ),
                inputs={"temperature_k": "temperature"},
                policy=holdup_policy(unit),
            )
        },
        [],
        {"inlet": Port("tank", "inlet")},
        {"outlet": Port("tank", "outlet"), "overflow": Port("tank", "overflow")},
        ledgers=(
            LedgerSpec("draw_shortfall", {"shortfall": "m3/h"}, draw_shortfall_read("tank", "outlet", "tank.q_outlet")),
            liquid_transfer_ledger("outlet", Port("tank", "outlet"), schema),
            liquid_transfer_ledger("overflow", Port("tank", "overflow"), schema),
        ),
    )

    def level(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del inlets, inputs, report
        tank_state = plant["tank"]
        if not isinstance(tank_state, HoldupState):
            raise TypeError("tank state must be a HoldupState")
        return tank_state.volume_m3 / config.tank_area

    def inlet_flow(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del plant, inputs, report
        stream = inlets["inlet"]
        if not isinstance(stream, Stream):
            raise TypeError("inlet must be a Stream")
        return stream.flow

    def outlet_flow(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del plant, inlets, inputs
        return report.outlets["outlet"].flow

    def overflow_flow(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del plant, inlets, inputs
        return report.outlets["overflow"].flow

    def outlet_feedback(report: object) -> jax.Array:
        if not isinstance(report, FlowsheetReport):
            raise TypeError("flowsheet report is required")
        return report.outlets["outlet"].flow

    def outlet_command(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del plant, inlets, report
        return inputs["tank.q_outlet"]

    sensor_defaults = LevelSensorParams(
        jnp.asarray(config.level_t90),
        jnp.asarray(config.tank_min_level),
        jnp.asarray(config.tank_max_level),
        jnp.asarray(config.level_noise_std),
    )
    flow_defaults = LevelSensorParams(
        jnp.asarray(0.0),
        jnp.asarray(0.0),
        jnp.asarray(config.pump_max_flow),
        jnp.asarray(0.0),
    )
    inlet_flow_defaults = LevelSensorParams(
        jnp.asarray(0.0),
        jnp.asarray(0.0),
        jnp.asarray(inlet_flow_high),
        jnp.asarray(0.0),
    )
    outlet_pump = RampLimitedPump()
    instrumentation = Instrumentation(
        sensors={
            "level": SensorBinding(LevelSensor(config.dt), "tank.level", "level", (), "m", level),
            "inlet_flow": SensorBinding(LevelSensor(config.dt), "inlet.flow", "inlet_sensor", (), "m3/h", inlet_flow),
            "outlet_flow": SensorBinding(LevelSensor(config.dt), "tank.q_outlet", "outlet_sensor", (), "m3/h", outlet_flow),
            "outlet_command": SensorBinding(LevelSensor(config.dt), "tank.q_outlet", "outlet_command_sensor", (), "m3/h", outlet_command),
            "overflow_flow": SensorBinding(LevelSensor(config.dt), "overflow.flow", "overflow_sensor", (), "m3/h", overflow_flow),
            "outlet_volume": SensorBinding(
                PassthroughInstrument(), "ledger.outlet.volume", "outlet_volume", (), "m3", IntervalIntegral("outlet", "volume")
            ),
            "overflow_volume": SensorBinding(
                PassthroughInstrument(), "ledger.overflow.volume", "overflow_volume", (), "m3", IntervalIntegral("overflow", "volume")
            ),
            "unmet_outlet_volume": SensorBinding(
                PassthroughInstrument(), "ledger.draw_shortfall.shortfall", "unmet_outlet_volume", (), "m3", IntervalIntegral("draw_shortfall", "shortfall")
            ),
        },
        actuators={
            "outlet": ActuatorBinding(
                outlet_pump,
                "tank.q_outlet",
                "pump",
                (),
                "m3/h",
                outlet_feedback,
                continuous=outlet_pump.continuous_input,
            )
        },
        loops={},
        signals={
            "tank.q_outlet": InputSignalSpec((), "m3/h"),
            "temperature": InputSignalSpec((), "K"),
        },
        default_params={
            "level": sensor_defaults,
            "inlet_sensor": inlet_flow_defaults,
            "outlet_sensor": flow_defaults,
            "outlet_command_sensor": flow_defaults,
            "overflow_sensor": inlet_flow_defaults,
            "outlet_volume": None,
            "overflow_volume": None,
            "unmet_outlet_volume": None,
            "pump": RampPumpParams(
                jnp.asarray(config.pump_min_flow),
                jnp.asarray(config.pump_max_flow),
                jnp.asarray(config.pump_max_ramp_rate),
            ),
        },
    )
    stream_fields = {
        "flow": FieldSpec((), "m3/h", 0.0, inlet_flow_high),
        "components": FieldSpec((1,), ("kg/m3",), (0.0,), (10.0,)),
        "temperature_k": FieldSpec((), "K", 273.0, 330.0),
        "pressure_pa": FieldSpec((), "Pa", 80_000.0, 120_000.0),
    }
    specs = Interface(
        actions=(ActionSpec("outlet", (), "m3/h", config.pump_min_flow, config.pump_max_flow, "actuator.outlet"),),
        exogenous=(
            ExogenousSpec("inlet", "inlet", fields=stream_fields),
            ExogenousSpec("temperature", "temperature", (), "K", 273.0, 330.0),
        ),
        sensors=(
            SensorSpec("level", (), "m", config.tank_min_level, config.tank_max_level, "level"),
            SensorSpec("inlet_flow", (), "m3/h", 0.0, inlet_flow_high, "inlet_flow"),
            SensorSpec("outlet_flow", (), "m3/h", config.pump_min_flow, config.pump_max_flow, "outlet_flow"),
            SensorSpec("outlet_command", (), "m3/h", config.pump_min_flow, config.pump_max_flow, "outlet_command"),
            SensorSpec("overflow_flow", (), "m3/h", 0.0, inlet_flow_high, "overflow_flow"),
            SensorSpec("outlet_volume", (), "m3", 0.0, config.pump_max_flow * config.dt, "outlet_volume"),
            SensorSpec("overflow_volume", (), "m3", 0.0, inlet_flow_high * config.dt, "overflow_volume"),
            SensorSpec("unmet_outlet_volume", (), "m3", 0.0, config.pump_max_flow * config.dt, "unmet_outlet_volume"),
        ),
    )

    def initial_state(params: Params, inlets: Mapping[str, Stream]) -> Mapping[str, object]:
        del params, inlets
        initial_volume = config.tank_area * (config.tank_min_level + config.tank_max_level) / 2.0
        return {"tank": unit.initial_state(initial_volume, jnp.asarray([initial_volume]))}

    initial_modes = {"tank.capacity_active": 0, f"tank.{DRAW_INTERLOCK}": 0}
    return bind(
        flowsheet,
        instrumentation,
        specs,
        control_period=config.dt,
        substeps=1,
        integrator="rk4",
        initial_state=initial_state,
        initial_modes=initial_modes,
    )


def _initial_exogenous(config: EqualizationTankConfig, params: EnvParams[Params, EqualizationScenarioParams]) -> dict[str, object]:
    mean_flow = params.scenario_params.mean_flow
    return {
        "inlet": {
            "flow": jnp.clip(mean_flow, config.min_flow, config.max_flow),
            "components": jnp.asarray((1.0,)),
            "temperature_k": jnp.asarray(293.15),
            "pressure_pa": jnp.asarray(101_325.0),
        },
        "temperature": jnp.asarray(293.15),
    }


def _scenario_step(
    config: EqualizationTankConfig,
    params: EqualizationScenarioParams,
    state: EqualizationScenarioState,
    time_index: jax.Array,
    key: jax.Array,
) -> tuple[EqualizationScenarioState, Mapping[str, object]]:
    flow_params = DiurnalFlowParams(
        mean_flow=params.mean_flow,
        diurnal_amplitude=params.diurnal_amplitude,
        min_flow=params.min_flow,
        max_flow=params.max_flow,
        drift_scale=params.drift_scale,
        steps_per_day=config.steps_per_day,
    )
    composition = DemandCompositionParams(
        demand_offset=params.demand_offset,
        flow_demand_coefficient=params.flow_demand_coefficient,
        demand_noise_std=params.demand_noise_std,
    )
    next_source, stream = influent_step(
        state.source, time_index, flow_params, composition, jax.random.fold_in(key, 3)
    )
    disturbance_state = state.disturbance_state
    if config.disturbance_specs:
        disturbance_state, _ = advance_disturbances(
            disturbance_state,
            config.disturbance_specs,
            jax.random.fold_in(key, 4),
            arrival_weight=stream.flow / params.mean_flow,
            max_arrival_weight=max(config.max_flow / config.mean_flow, 1e-6),
        )
        stream = apply_disturbances(disturbance_state, stream, CHLORINE_DISTURBANCE_EFFECTS)
    inlet = {
        "inlet": {
            "flow": stream.flow,
            "components": jnp.asarray((1.0,)),
            "temperature_k": jnp.asarray(293.15),
            "pressure_pa": jnp.asarray(101_325.0),
        },
        "temperature": jnp.asarray(293.15),
    }
    return replace(state, source=next_source, disturbance_state=disturbance_state), inlet


def _drift_step(drift: jax.Array, params: EqualizationScenarioParams, key: jax.Array) -> jax.Array:
    persistence = params.parameter_drift_persistence
    innovation = jnp.sqrt(1.0 - persistence**2) * jax.random.normal(key)
    return persistence * drift + params.parameter_drift_scale * innovation


def _effective_model_params(
    model_params: Params,
    scenario: EqualizationScenarioState,
    scenario_params: EqualizationScenarioParams,
) -> Params:
    pump = model_params.instruments["pump"]
    if not isinstance(pump, RampPumpParams):
        raise TypeError("equalization pump parameters must be RampPumpParams")
    scale = scenario_params.parameter_draw_scale
    factor = jnp.maximum(1.0 - scale, 0.01) + scale * (1.0 + jnp.tanh(scenario.parameter_draw + scenario.parameter_drift))
    randomized_pump = replace(pump, ramp_rate=pump.ramp_rate * factor)
    instruments = dict(model_params.instruments)
    instruments["pump"] = randomized_pump
    return replace(model_params, instruments=instruments)


def _observation(
    sensors: Mapping[str, jax.Array],
    config: EqualizationTankConfig,
    constants: Mapping[str, jax.Array],
    dtype: jnp.dtype,
) -> jax.Array:
    level = sensors["level"]
    values = jnp.stack((level, sensors["outlet_flow"], sensors["inlet_flow"], constants["target_level"] - level))
    return normalize_observation(
        values,
        jnp.asarray((0.0, 0.0, 0.0, -config.tank_max_level)),
        jnp.asarray((config.tank_max_level, config.pump_max_flow, _inlet_flow_high(config), config.tank_max_level)),
        jnp.asarray((0.0, 0.0, 0.0, -1.0)),
        jnp.asarray((1.0, 1.0, _inlet_flow_high(config) / config.pump_max_flow, 1.0)),
        dtype,
    )


def _inlet_flow_high(config: EqualizationTankConfig) -> float:
    return max(2.0 * config.max_flow, config.pump_max_flow)


def _make_metrics(
    sensors: Mapping[str, jax.Array],
    true_level: jax.Array,
    previous: EqualizationMetrics,
    dt: float,
    unmet_outlet_flow: jax.Array,
    flow_rate_penalty: jax.Array,
    flow_deviation_penalty: jax.Array,
    level_band_penalty: jax.Array,
    overflow_penalty: jax.Array,
    unmet_outlet_penalty: jax.Array,
    dtype: jnp.dtype,
) -> EqualizationMetrics:
    return EqualizationMetrics(
        measured_level=sensors["level"].astype(dtype),
        inlet_flow=sensors["inlet_flow"].astype(dtype),
        realized_outlet=sensors["outlet_flow"].astype(dtype),
        true_level=true_level.astype(dtype),
        requested_outlet=sensors["outlet_command"].astype(dtype),
        inlet_volume=previous.inlet_volume + (sensors["inlet_flow"] * dt).astype(dtype),
        outlet_volume=previous.outlet_volume + sensors["outlet_volume"].astype(dtype),
        overflow_volume=previous.overflow_volume + sensors["overflow_volume"].astype(dtype),
        overflow_flow=sensors["overflow_flow"].astype(dtype),
        unmet_outlet_flow=unmet_outlet_flow.astype(dtype),
        unmet_outlet_volume=sensors["unmet_outlet_volume"].astype(dtype),
        flow_rate_penalty=flow_rate_penalty.astype(dtype),
        flow_deviation_penalty=flow_deviation_penalty.astype(dtype),
        level_band_penalty=level_band_penalty.astype(dtype),
        overflow_penalty=overflow_penalty.astype(dtype),
        unmet_outlet_penalty=unmet_outlet_penalty.astype(dtype),
    )


def _step_info(
    status: StepStatus,
    metrics: EqualizationMetrics,
) -> dict[str, jax.Array]:
    return {
        **status_info(status),
        "measured_level": metrics.measured_level,
        "inlet_flow": metrics.inlet_flow,
        "true_level": metrics.true_level,
        "requested_outlet": metrics.requested_outlet,
        "realized_outlet": metrics.realized_outlet,
        "inlet_volume": metrics.inlet_volume,
        "outlet_volume": metrics.outlet_volume,
        "overflow_volume": metrics.overflow_volume,
        "overflow_flow": metrics.overflow_flow,
        "unmet_outlet_flow": metrics.unmet_outlet_flow,
        "unmet_outlet_volume": metrics.unmet_outlet_volume,
        "flow_rate_penalty": metrics.flow_rate_penalty,
        "flow_deviation_penalty": metrics.flow_deviation_penalty,
        "level_band_penalty": metrics.level_band_penalty,
        "overflow_penalty": metrics.overflow_penalty,
        "unmet_outlet_penalty": metrics.unmet_outlet_penalty,
        "constraint_penalty": metrics.overflow_penalty + metrics.unmet_outlet_penalty,
    }
