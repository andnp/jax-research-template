from dataclasses import dataclass

from process_control.disturbances.events import validate_disturbance_events
from process_control.disturbances.types import DISTURBANCE_DEMAND_SLUG, DISTURBANCE_RAIN_STORM


@dataclass(frozen=True)
class ChlorineControllerConfig:
    kp: float = 0.1
    ki: float = 0.1
    kd: float = 0.0
    feedforward: float = 3.0
    setpoint_min: float = 0.0
    setpoint_max: float = 8.0
    local_setpoint: float = 1.5
    mode: int = 1


@dataclass(frozen=True)
class ChlorineBenchmarkConfig:
    dt_h: float = 0.25
    decision_intervals: int = 1
    controller_mode: str = "direct"
    target_residual: float = 1.5
    reward_profile: str = "tracking"
    quality_floor: float = 1.0
    dose_cost_weight: float = 0.0
    dose_movement_weight: float = 0.0
    basin_volume_m3: float = 400.0
    basin_segments: int = 10
    demand_tau_h: float = 1.0
    bulk_decay_rate_per_h: float = 0.02
    pump_min_dose: float = 0.0
    pump_max_dose: float = 8.0
    pump_max_ramp_rate: float = 10.0
    residual_t90_h: float = 0.4781223223482996
    residual_noise_std: float = 0.02
    residual_drift_std_per_sqrt_h: float = 0.002
    flow_noise_std: float = 0.5
    flow_bias: float = 0.0
    flow_dropout_probability: float = 0.0
    mean_flow: float = 75.0
    diurnal_amplitude: float = 20.0
    min_flow: float = 50.0
    max_flow: float = 100.0
    demand_offset: float = 0.0
    flow_demand_coefficient: float = 0.005
    demand_noise_std: float = 0.01
    drift_scale: float = 0.2
    steps_per_day: int = 96
    max_disturbance_events: int = 16
    disturbance_events: tuple[tuple[int, int, float, int], ...] = ()
    controller: ChlorineControllerConfig = ChlorineControllerConfig()

    @property
    def residual_range_high(self) -> float:
        return max(10.0, self.pump_max_dose * 2.0)

    def __post_init__(self) -> None:
        if self.dt_h <= 0.0 or self.decision_intervals <= 0:
            raise ValueError("time step and interval counts must be positive")
        if self.controller_mode not in {"direct", "supervisory"}:
            raise ValueError("controller_mode must be direct or supervisory")
        if self.basin_volume_m3 <= 0.0 or self.basin_segments <= 0 or self.demand_tau_h <= 0.0:
            raise ValueError("basin volume, segment count, and demand time constant must be positive")
        if self.bulk_decay_rate_per_h < 0.0:
            raise ValueError("bulk decay rate must be non-negative")
        if self.pump_min_dose < 0.0 or self.pump_max_dose <= self.pump_min_dose or self.pump_max_ramp_rate <= 0.0:
            raise ValueError("dose pump limits and ramp rate must be positive")
        if self.residual_t90_h < 0.0 or self.residual_noise_std < 0.0 or self.residual_drift_std_per_sqrt_h < 0.0:
            raise ValueError("residual sensor response, noise, and drift must be non-negative")
        if self.flow_noise_std < 0.0 or not 0.0 <= self.flow_dropout_probability <= 1.0:
            raise ValueError("flow sensor noise and dropout probability are invalid")
        if self.min_flow < 0.0 or self.max_flow < self.min_flow or self.mean_flow <= 0.0:
            raise ValueError("flow bounds and mean must satisfy 0 <= min <= max and mean > 0")
        if self.flow_demand_coefficient < 0.0 or self.demand_noise_std < 0.0 or self.drift_scale < 0.0:
            raise ValueError("influent demand coefficient, noise, and drift must be non-negative")
        if self.steps_per_day <= 0:
            raise ValueError("steps_per_day must be positive")
        if self.reward_profile not in {"tracking", "supervisory-floor"}:
            raise ValueError("reward_profile must be tracking or supervisory-floor")
        if min(self.quality_floor, self.dose_cost_weight, self.dose_movement_weight) < 0.0:
            raise ValueError("reward costs and quality floor must be non-negative")
        if self.controller.setpoint_min > self.controller.setpoint_max:
            raise ValueError("controller setpoint bounds must be ordered")
        if self.controller.mode not in {0, 1, 2}:
            raise ValueError("controller mode must be local, remote, or manual")
        if self.target_residual < 0.0 or self.target_residual > self.residual_range_high:
            raise ValueError("target residual must fit the analyzer range")
        validate_disturbance_events(self.max_disturbance_events, self.disturbance_events)
        if any(
            magnitude < 0.0 and type_id in {DISTURBANCE_DEMAND_SLUG, DISTURBANCE_RAIN_STORM}
            for _, _, magnitude, type_id in self.disturbance_events
        ):
            raise ValueError("chlorine demand-slug and rain-storm magnitudes must be non-negative")
