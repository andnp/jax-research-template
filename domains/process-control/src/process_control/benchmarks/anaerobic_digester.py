"""Anaerobic digester control benchmark.

The agent controls feed rate and temperature setpoint to optimise
biogas production while preventing digester upset (VFA accumulation,
pH drop, biomass washout). Collapse is absorbing in this model: lowering the
feed afterwards does not recover the digester, so the penalty persists.

Action (2D): [Q_feed / Q_max, T_setpoint / 45]
Observation (7D):
  biogas_flow / 2000
  ch4_fraction
  VFA / 1000
  pH / 9
  temperature / 45
  measured feed_cod / 50000 (lagged, noisy influent analyzer)
  measured alkalinity / 5000 (titration analyzer; leads VFA by weeks)
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.actuators.ramp_limited import RampLimitedActuatorParams, RampLimitedActuatorState
from process_control.actuators.ramp_limited import step as ramp_limited_step
from process_control.control_slots.action_space import ActionSpace
from process_control.control_slots.evaluation import ControlSlotsState, Drive, initial_state, latch_open_actions, step_controls
from process_control.control_slots.sources import Open
from process_control.scenarios.diurnal_phase import diurnal_phase
from process_control.scenarios.sinusoidal_channel import ChannelParams, channel_step
from process_control.sensors.response_time import SensorClass, SensorParams, SensorState
from process_control.sensors.response_time import reset as analyzer_reset
from process_control.sensors.response_time import step as analyzer_step
from process_control.units.anaerobic_digester import DigesterParams, DigesterState, inorganic_carbon_state
from process_control.units.anaerobic_digester import reset as digester_reset
from process_control.units.anaerobic_digester import step as digester_step


@jax_dataclass
class AnaerobicDigesterBenchState:
    step_count: jax.Array
    digester_state: DigesterState
    cod_drift: jax.Array
    vfa_sensor: SensorState
    ph_sensor: SensorState
    biogas_sensor: SensorState
    alk_sensor: SensorState
    cod_sensor: SensorState
    temperature: jax.Array
    controls: ControlSlotsState


@dataclass(frozen=True)
class AnaerobicDigesterConfig:
    dt: float = 0.04167  # days (~1 hour per step)
    steps_per_day: int = 24

    # Digester
    digester: DigesterParams = DigesterParams()
    feed: Drive | None = None
    temperature_setpoint: Drive | None = None

    # Feed COD variation
    feed_cod_mean: float = 30000.0  # mg/L (3% TS sludge)
    feed_cod_amplitude: float = 8000.0
    feed_cod_min: float = 15000.0
    feed_cod_max: float = 50000.0
    # ASSUMED (no source): random-walk step standing in for weekly/weather variation of sludge strength.
    feed_cod_drift_scale: float = 250.0  # mg/L per step

    # Feed flow range
    # Chosen so the buffer-depletion cliff (about 500 m3/d at 35 C, 30 g/L) is reachable at every
    # temperature in range; OLR up to about 7 kgCOD/m3/d at the nominal feed.
    q_feed_max: float = 800.0  # m³/d
    q_feed_min: float = 50.0

    # Temperature range
    t_min: float = 30.0
    t_max: float = 40.0
    t_ramp_rate: float = 2.0  # °C/d max temperature change rate

    # Sensors
    vfa_noise_std: float = 20.0
    vfa_t90: float = 20.63935333321771  # old a=0.8 every 2 steps of 0.04167 d: T90 = -ln10*2dt/ln(0.8), in h
    ph_noise_std: float = 0.05
    ph_t90: float = 43.71218734881796  # old a=0.9 every 2 steps of 0.04167 d: T90 = -ln10*2dt/ln(0.9), in h
    biogas_noise_std: float = 50.0
    biogas_t90: float = 6.644387698269908  # old a=0.5 every 2 steps of 0.04167 d: T90 = -ln10*2dt/ln(0.5), in h
    # ASSUMED analyzer settings (no source): alkalinity titration noise, and an influent COD
    # analyzer with composite-sample lag so feedforward on feed strength is not exact.
    alk_noise_std: float = 50.0  # mg/L
    cod_noise_std: float = 1000.0  # mg/L
    cod_t90: float = 43.71218734881796  # old a=0.9 every 2 steps of 0.04167 d: T90 = -ln10*2dt/ln(0.9), in h
    sensor_sample_interval: float = 2.00016  # old sample period 1 at 0.04167 d/step: (1+1)*dt*24 h

    # Reward
    reward_w_biogas: float = 1.0  # reward for biogas production
    reward_w_ch4: float = 0.5  # reward for high CH₄ content
    reward_w_vfa: float = 2.0  # penalty for VFA > threshold
    reward_w_ph: float = 3.0  # penalty for pH outside safe range
    # ASSUMED weight for a normalised sensible-heating proxy; presumes no heat recovery or CHP credit.
    reward_w_heat: float = 1.0
    feed_temperature: float = 15.0  # °C, ASSUMED sludge inlet temperature
    vfa_limit: float = 500.0  # mg-COD/L — alarm threshold
    vfa_violation_cap: float = 4.0  # ASSUMED: VFA excess is scored up to this multiple of vfa_limit
    ph_safe_low: float = 6.5
    ph_safe_high: float = 7.8

    def __post_init__(self) -> None:
        if self.feed is None:
            object.__setattr__(self, "feed", Open("feed_fraction", 0.0, 1.0))
        if self.temperature_setpoint is None:
            object.__setattr__(self, "temperature_setpoint", Open("temperature_fraction", 0.0, 1.0))


def anaerobic_digester_action_space(config: AnaerobicDigesterConfig) -> ActionSpace:
    if config.feed is None or config.temperature_setpoint is None:
        raise ValueError("both digester drives must be configured")
    return ActionSpace.collect((config.feed, config.temperature_setpoint), default_period=1)


def make_anaerobic_digester_benchmark(config: AnaerobicDigesterConfig):
    feed_drive = config.feed
    temperature_drive = config.temperature_setpoint
    if feed_drive is None or temperature_drive is None:
        raise ValueError("both digester drives must be configured")
    drives = {"feed_fraction": feed_drive, "temperature_fraction": temperature_drive}
    action_space = anaerobic_digester_action_space(config)
    handle_bounds = {"feed_fraction": (0.0, 1.0), "temperature_fraction": (0.0, 1.0)}
    cod_channel_params = ChannelParams(
        mean=config.feed_cod_mean,
        amplitude=config.feed_cod_amplitude,
        min_value=config.feed_cod_min,
        max_value=config.feed_cod_max,
        drift_scale=config.feed_cod_drift_scale,
        drift_clip=config.feed_cod_amplitude,
    )
    vfa_analyzer = SensorParams(
        sensor_class=SensorClass(t90=config.vfa_t90, order=1, sample_interval=config.sensor_sample_interval),
        low=-jnp.inf,
        high=jnp.inf,
        noise_std=config.vfa_noise_std,
        noise_period=config.dt * 24.0,
    )
    ph_analyzer = SensorParams(
        sensor_class=SensorClass(t90=config.ph_t90, order=1, sample_interval=config.sensor_sample_interval),
        low=-jnp.inf,
        high=jnp.inf,
        noise_std=config.ph_noise_std,
        noise_period=config.dt * 24.0,
    )
    alk_analyzer = SensorParams(
        sensor_class=SensorClass(t90=config.vfa_t90, order=1, sample_interval=config.sensor_sample_interval),
        low=-jnp.inf,
        high=jnp.inf,
        noise_std=config.alk_noise_std,
        noise_period=config.dt * 24.0,
    )
    cod_analyzer = SensorParams(
        sensor_class=SensorClass(t90=config.cod_t90, order=1, sample_interval=config.sensor_sample_interval),
        low=-jnp.inf,
        high=jnp.inf,
        noise_std=config.cod_noise_std,
        noise_period=config.dt * 24.0,
    )
    biogas_analyzer = SensorParams(
        sensor_class=SensorClass(t90=config.biogas_t90, order=1, sample_interval=config.sensor_sample_interval),
        low=-jnp.inf,
        high=jnp.inf,
        noise_std=config.biogas_noise_std,
        noise_period=config.dt * 24.0,
    )

    dt = jnp.array(config.dt)
    sensor_dt = dt * 24.0
    q_max = jnp.array(config.q_feed_max)
    q_min = jnp.array(config.q_feed_min)
    t_max = jnp.array(config.t_max)
    t_min = jnp.array(config.t_min)
    vfa_limit = jnp.array(config.vfa_limit)

    def reset(rng_key: jax.Array):
        k1, k2, k3, k4, k5, k6 = jax.random.split(rng_key, 6)
        dig = digester_reset(config.feed_cod_mean, config.digester, k1)
        _, ph0 = inorganic_carbon_state(dig.s_ic, dig.alkalinity, jnp.array(35.0))
        state = AnaerobicDigesterBenchState(
            step_count=jnp.array(0, dtype=jnp.int32),
            digester_state=dig,
            cod_drift=jnp.array(0.0),
            vfa_sensor=analyzer_reset(dig.s_vfa, vfa_analyzer, k2),
            ph_sensor=analyzer_reset(ph0, ph_analyzer, k3),
            biogas_sensor=analyzer_reset(dig.q_gas, biogas_analyzer, k4),
            alk_sensor=analyzer_reset(dig.alkalinity, alk_analyzer, k5),
            cod_sensor=analyzer_reset(config.feed_cod_mean, cod_analyzer, k6),
            temperature=jnp.array(35.0),
            controls=initial_state(drives, action_space, k1),
        )
        # Built from the same reset state fed to the sensors above, rather
        # than separately hardcoded literals that can drift out of sync with it.
        obs = jnp.array(
            [
                dig.q_gas / 2000.0,
                dig.gas_ch4_frac,
                dig.s_vfa / 1000.0,
                ph0 / 9.0,
                35.0 / 45.0,
                config.feed_cod_mean / 50000.0,
                dig.alkalinity / 5000.0,
            ]
        )
        return state, obs

    def step(state: AnaerobicDigesterBenchState, action: jax.Array, rng_key: jax.Array):
        k1, k2, k3, k4, k5, k6 = jax.random.split(rng_key, 6)

        # 1. Feed COD (slow variation, ~daily timescale)
        t_frac = diurnal_phase(state.step_count, config.steps_per_day, config.steps_per_day)
        cod_signal = jnp.sin(2.0 * jnp.pi * t_frac)
        new_cod_drift, feed_cod = channel_step(state.cod_drift, cod_signal, cod_channel_params, k1)

        controls = latch_open_actions(action_space, state.controls, action_space.decode(action))
        control_output = step_controls(drives, (), handle_bounds, controls, state.step_count * dt, None, {}, dt)
        q_feed = q_min + control_output.commands["feed_fraction"] * (q_max - q_min)
        t_setpoint = t_min + control_output.commands["temperature_fraction"] * (t_max - t_min)

        _, new_temp = ramp_limited_step(
            RampLimitedActuatorState(current_output=state.temperature),
            t_setpoint,
            RampLimitedActuatorParams(
                max_output=jnp.inf,
                min_output=-jnp.inf,
                max_ramp_rate=config.t_ramp_rate,
            ),
            dt,
        )

        # 3. Digester step
        new_dig, q_biogas, ch4_frac, ph = digester_step(
            state.digester_state,
            feed_cod,
            q_feed,
            new_temp,
            config.digester,
            dt,
        )

        # 4. Sensors
        new_vfa_s, sensed_vfa = analyzer_step(state.vfa_sensor, new_dig.s_vfa, vfa_analyzer, sensor_dt)
        new_ph_s, sensed_ph = analyzer_step(state.ph_sensor, ph, ph_analyzer, sensor_dt)
        new_bg_s, sensed_biogas = analyzer_step(state.biogas_sensor, q_biogas, biogas_analyzer, sensor_dt)
        new_alk_s, sensed_alk = analyzer_step(state.alk_sensor, new_dig.alkalinity, alk_analyzer, sensor_dt)
        new_cod_s, sensed_cod = analyzer_step(state.cod_sensor, feed_cod, cod_analyzer, sensor_dt)

        # 5. Observation
        obs = jnp.array(
            [
                sensed_biogas / 2000.0,
                ch4_frac,
                sensed_vfa / 1000.0,
                sensed_ph / 9.0,
                new_temp / 45.0,
                sensed_cod / 50000.0,
                sensed_alk / 5000.0,
            ]
        )

        # 6. Reward
        # Production and process-health terms use the true state; analyzer error only affects the observation.
        vfa_violation = jnp.clip(new_dig.s_vfa - vfa_limit, 0.0, config.vfa_violation_cap * vfa_limit)
        ph_low_viol = jnp.maximum(config.ph_safe_low - ph, 0.0)
        ph_high_viol = jnp.maximum(ph - config.ph_safe_high, 0.0)
        heating_cost = (q_feed / q_max) * (new_temp - config.feed_temperature) / 20.0  # ~ q*cp*dT, normalised

        reward = (
            config.reward_w_biogas * (q_biogas / 2000.0)
            + config.reward_w_ch4 * ch4_frac
            - config.reward_w_vfa * (vfa_violation / vfa_limit) ** 2
            - config.reward_w_ph * (ph_low_viol + ph_high_viol) ** 2
            - config.reward_w_heat * heating_cost
        )

        new_state = AnaerobicDigesterBenchState(
            step_count=state.step_count + 1,
            digester_state=new_dig,
            cod_drift=new_cod_drift,
            vfa_sensor=new_vfa_s,
            ph_sensor=new_ph_s,
            biogas_sensor=new_bg_s,
            alk_sensor=new_alk_s,
            cod_sensor=new_cod_s,
            temperature=new_temp,
            controls=control_output.state,
        )
        info: dict[str, jax.Array] = {
            "q_biogas": q_biogas,
            "ch4_frac": ch4_frac,
            "ph": ph,
            "vfa": new_dig.s_vfa,
            "biomass": new_dig.x_biomass,
            "alkalinity": new_dig.alkalinity,
            "feed_cod": feed_cod,
            "q_feed": q_feed,
            "temperature": new_temp,
        }
        done = jnp.array(False)
        return new_state, obs, reward, done, info

    return reset, step
