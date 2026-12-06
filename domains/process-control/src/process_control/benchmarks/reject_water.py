"""Reject water management benchmark.

Controls the timing and rate of high-ammonia return flow from sludge
dewatering back to the headworks of the main treatment plant. Poorly
timed reject water return causes NH₄ spikes that overload nitrification.

The agent must learn to spread reject water return over low-load periods.

Action (1D): [Q_reject / Q_max]
  - Q_reject controls the instantaneous return rate.

Observation (6D):
  main_plant_nh4 / 10
  tank_level / reject_tank_max
  time_of_day (0-1)
  main_flow / mean_flow
  reject_flow / q_reject_max
  dQ_main/dt
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.control_slots.action_space import ActionSpace
from process_control.control_slots.evaluation import ControlSlotsState, Drive, initial_state, latch_open_actions, step_controls
from process_control.control_slots.sources import Open
from process_control.rate_laws.monod import monod
from process_control.scenarios.diurnal_phase import diurnal_phase
from process_control.scenarios.diurnal_source import DiurnalSourceParams, DiurnalSourceState
from process_control.scenarios.diurnal_source import reset as source_reset
from process_control.scenarios.diurnal_source import step as source_step
from process_control.sensors.response_time import SensorClass, SensorParams, SensorState
from process_control.sensors.response_time import reset as analyzer_reset
from process_control.sensors.response_time import step as analyzer_step
from process_control.units.cstr import CSTRParams, CSTRState
from process_control.units.cstr import step as cstr_step
from process_control.units.tank import TankParams, TankState, step_with_result


@jax_dataclass
class RejectWaterBenchState:
    step_count: jax.Array
    source_state: DiurnalSourceState
    main_nh4: jax.Array  # main plant NH₄ (simplified model)
    reject_tank_volume: jax.Array  # reject water stored (m³)
    main_nh4_sensor: SensorState
    last_q_main: jax.Array
    controls: ControlSlotsState


@dataclass(frozen=True)
class RejectWaterConfig:
    dt: float = 0.02
    steps_per_day: int = 1200

    # Main plant flow. Assumed benchmark regime, not a sourced series: a wide
    # swing makes return timing matter at peak load.
    mean_flow: float = 769.0
    diurnal_amplitude: float = 400.0
    min_flow: float = 400.0
    max_flow: float = 1200.0
    drift_scale: float = 0.05

    # Reject water characteristics. Digester centrate ammonia is typically
    # 500-1500 mg-N/L (Fux & Siegrist 2004, Water Sci. Technol. 50(10):19-26;
    # https://pubmed.ncbi.nlm.nih.gov/15656291/); 400 was below that range.
    # Nitrifying it also consumes alkalinity (7.14 g CaCO3/g N oxidised,
    # ASM1 stoichiometry) — not tracked by this reduced-order model.
    reject_nh4: float = 800.0  # mg-N/L
    reject_production: float = 8.0  # m³/h continuous production from dewatering
    reject_tank_max: float = 200.0  # m³ buffer tank
    q_reject_max: float = 30.0  # m³/h max return rate
    reject_flow: Drive | None = None

    # Reduced CSTR for the nitrifying zone. Volume is the BSM1 aerobic volume
    # (three 1333 m³ reactors; Alex et al. 2008, BSM1 technical report).
    plant_volume: float = 4000.0  # m³
    influent_nh4: float = 31.56  # mg-N/L (BSM1 dry-weather mean)
    # Assumed, calibrated for this benchmark (not a BSM1 kinetic rate). Chosen
    # so the full balance, dilution included, settles near 1.6 mg-N/L with no
    # return and near 3 mg-N/L at mean flow with pass-through return.
    # Policy ranking (shut < pass-through < headroom, no overflow) holds for r_max
    # from 7.5 to 10.0 at 3- and 7-day horizons; it fails at 7.0 and at 10.5, where
    # pass-through already meets the limit and the reward ceiling ties it with headroom.
    nitrification_rate: float = 9.5  # mg-N/L/h max rate (r_max)
    k_nh: float = 1.0  # mg-N/L half-saturation (ASM1 K_NH, Henze et al. 1987)
    nh4_baseline: float = 2.0  # mg-N/L initial main-plant NH₄

    # Sensors
    nh4_noise_std: float = 0.5
    nh4_t90: float = 0.7746835482975458  # old a=0.7 every 6 steps of 0.02 h: T90 = -ln10*0.12h/ln(0.7)
    nh4_sample_interval: float = 0.12  # old sample period 5 at 0.02 h/step: (5+1)*0.02 h

    # Reward
    reward_w_nh4: float = 1.0  # penalty for main plant NH₄ spike
    # Overflow is priced per production step lost, so a dropped step costs the
    # same whatever the tank size.
    reward_w_overflow: float = 1.0
    nh4_limit: float = 4.0  # mg-N/L effluent limit (BSM1 S_NH,e = 4 g N/m³)

    def __post_init__(self) -> None:
        if self.reject_flow is None:
            object.__setattr__(self, "reject_flow", Open("reject_fraction", 0.0, 1.0))


def reject_water_action_space(config: RejectWaterConfig) -> ActionSpace:
    if config.reject_flow is None:
        raise ValueError("reject-water flow drive must be configured")
    return ActionSpace.collect((config.reject_flow,), default_period=1)


def make_reject_water_benchmark(config: RejectWaterConfig):
    reject_drive = config.reject_flow
    if reject_drive is None:
        raise ValueError("reject-water flow drive must be configured")
    drives = {"reject_fraction": reject_drive}
    action_space = reject_water_action_space(config)
    handle_bounds = {"reject_fraction": (0.0, 1.0)}
    source_params = DiurnalSourceParams(
        mean_flow=config.mean_flow,
        diurnal_amplitude=config.diurnal_amplitude,
        min_flow=config.min_flow,
        max_flow=config.max_flow,
        demand_offset=0.0,
        flow_demand_coefficient=0.0,
        demand_noise_std=0.0,
        drift_scale=config.drift_scale,
        steps_per_day=config.steps_per_day,
    )
    nh4_analyzer = SensorParams(
        sensor_class=SensorClass(t90=config.nh4_t90, order=1, sample_interval=config.nh4_sample_interval),
        low=-jnp.inf,
        high=jnp.inf,
        noise_std=config.nh4_noise_std,
        noise_period=config.dt,
    )

    mean_flow = jnp.array(config.mean_flow)
    q_reject_max = jnp.array(config.q_reject_max)
    tank_max = jnp.array(config.reject_tank_max)
    tank_params = TankParams(max_level=config.reject_tank_max, min_level=0.0, cross_section_area=1.0)
    nh4_limit = jnp.array(config.nh4_limit)

    def reset(rng_key: jax.Array):
        k1, k2 = jax.random.split(rng_key, 2)
        src = source_reset(k1)
        initial_main_nh4 = jnp.array(config.nh4_baseline)
        state = RejectWaterBenchState(
            step_count=jnp.array(0, dtype=jnp.int32),
            source_state=src,
            main_nh4=initial_main_nh4,
            reject_tank_volume=jnp.array(config.reject_tank_max * 0.5),
            main_nh4_sensor=analyzer_reset(initial_main_nh4, nh4_analyzer, k2),
            last_q_main=jnp.array(config.mean_flow),
            controls=initial_state(drives, action_space, k2),
        )
        obs = jnp.array(
            [
                config.nh4_baseline / 10.0,
                0.5,  # tank level: the reset is half full
                0.0,  # time of day
                1.0,  # flow ratio
                0.0,  # reject flow
                0.0,  # dQ/dt
            ]
        )
        return state, obs

    def step(state: RejectWaterBenchState, action: jax.Array, rng_key: jax.Array):
        k1 = jax.random.split(rng_key, 2)[0]

        # 1. Main plant flow
        new_source, _transport, q_main, _demand = source_step(
            state.source_state,
            state.step_count,
            source_params,
            k1,
        )

        controls = latch_open_actions(action_space, state.controls, action_space.decode(action))
        control_output = step_controls(drives, (), handle_bounds, controls, state.step_count * config.dt, None, {}, jnp.array(config.dt))
        q_reject = control_output.commands["reject_fraction"] * q_reject_max
        q_reject = jnp.minimum(q_reject, state.reject_tank_volume / config.dt)

        # 3. Reject tank mass balance
        tank_result = step_with_result(
            TankState(level=state.reject_tank_volume),
            jnp.array(config.reject_production),
            q_reject,
            tank_params,
            jnp.array(config.dt),
        )
        new_tank = tank_result.state.level
        overflow = tank_result.overflow_flow * config.dt

        # 4. Main plant NH₄: CSTR balance with Monod nitrification
        main_inlet_flow = q_main + q_reject
        main_inlet_nh4 = (q_main * config.influent_nh4 + q_reject * config.reject_nh4) / main_inlet_flow
        nitrification_sink = -config.nitrification_rate * monod(state.main_nh4, config.k_nh) * config.plant_volume
        new_main_nh4 = cstr_step(
            CSTRState(state.main_nh4),
            main_inlet_flow,
            main_inlet_nh4,
            nitrification_sink,
            CSTRParams(config.plant_volume),
            jnp.array(config.dt),
        ).concentration
        new_main_nh4 = jnp.maximum(new_main_nh4, 0.0)

        # 5. Sensors
        new_main_sensor, sensed_main_nh4 = analyzer_step(
            state.main_nh4_sensor,
            new_main_nh4,
            nh4_analyzer,
            jnp.array(config.dt),
        )

        # 6. Time of day
        time_of_day = diurnal_phase(state.step_count, config.steps_per_day, config.steps_per_day)

        # 7. Observation
        dq = (q_main - state.last_q_main) / mean_flow
        obs = jnp.array(
            [
                sensed_main_nh4 / 10.0,
                new_tank / tank_max,
                time_of_day,
                q_main / mean_flow,
                q_reject / q_reject_max,
                dq,
            ]
        )

        # 8. Reward on true NH₄, so sensor noise does not enter the objective
        nh4_violation = jnp.maximum(new_main_nh4 - nh4_limit, 0.0)
        reward = -(
            config.reward_w_nh4 * (nh4_violation / nh4_limit) ** 2
            + config.reward_w_overflow * overflow / (config.reject_production * config.dt)
        )

        new_state = RejectWaterBenchState(
            step_count=state.step_count + 1,
            source_state=new_source,
            main_nh4=new_main_nh4,
            reject_tank_volume=new_tank,
            main_nh4_sensor=new_main_sensor,
            last_q_main=q_main,
            controls=control_output.state,
        )
        info: dict[str, jax.Array] = {
            "main_nh4": new_main_nh4,
            "q_reject": q_reject,
            "tank_volume": new_tank,
            "overflow": overflow,
            "q_main": q_main,
        }
        done = jnp.array(False)
        return new_state, obs, reward, done, info

    return reset, step
