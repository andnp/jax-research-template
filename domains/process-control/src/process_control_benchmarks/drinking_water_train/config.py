from dataclasses import dataclass, field

from process_control.units.chlorine_treatment import ChlorineDoseTreatmentParams
from process_control.units.coagulation import CoagulationUnitParams
from process_control.units.membrane import MembraneParams


@dataclass(frozen=True)
class DrinkingWaterTrainConfig:
    dt_h: float = 0.01
    decision_intervals: int = 1
    steps_per_day: int = 2400

    mean_flow: float = 200.0
    diurnal_amplitude: float = 40.0
    min_flow: float = 120.0
    max_flow: float = 300.0
    flow_drift_scale: float = 0.2

    turbidity_mean: float = 10.0
    turbidity_amplitude: float = 5.0
    turbidity_min: float = 2.0
    turbidity_max: float = 50.0
    turbidity_drift_scale: float = 0.4

    coagulation: CoagulationUnitParams = field(default_factory=CoagulationUnitParams)
    coagulant_dose_max: float = 80.0
    membrane: MembraneParams = field(
        default_factory=lambda: MembraneParams(area=5000.0, alpha_cake=5e15)
    )
    flux_max: float = 0.06
    air_scour: float = 0.5

    cl2_dose_max: float = 5.0
    cl2_decay_rate_per_h: float = 0.3
    chlorination: ChlorineDoseTreatmentParams = field(default_factory=ChlorineDoseTreatmentParams)
    contact_basin_volume_m3: float = 200.0
    cl2_demand_per_tss: float = 0.02
    cl2_demand_per_doc: float = 0.4
    raw_doc_mg_l: float = 4.0
    doc_per_ntu: float = 0.25
    doc_removal_max: float = 0.4
    doc_removal_half_dose: float = 15.0

    tmp_noise_std: float = 500.0
    tmp_t90_h: float = 1.3112607196069703
    cl2_noise_std: float = 0.05
    cl2_t90_h: float = 0.6191310695109703
    sensor_sample_interval_h: float = 0.06

    reward_w_cl2_low: float = 2.0
    reward_w_cl2_high: float = 0.5
    reward_w_tmp: float = 5.0
    reward_w_coag_cost: float = 0.05
    reward_w_cl2_cost: float = 0.1
    reward_w_throughput: float = 0.3
    cl2_target: float = 0.5
    cl2_ceiling: float = 2.0
    tmp_alarm: float = 1.5e5

    @property
    def rated_flow_m3_per_h(self) -> float:
        return self.flux_max * self.membrane.area

    @property
    def max_coagulant_kg_per_interval(self) -> float:
        return self.coagulant_dose_max * self.max_flow * self.dt_h / 1000.0

    @property
    def max_chlorine_kg_per_interval(self) -> float:
        return self.cl2_dose_max * self.rated_flow_m3_per_h * self.dt_h / 1000.0

    def __post_init__(self) -> None:
        if self.dt_h <= 0.0 or self.decision_intervals <= 0 or self.steps_per_day <= 0:
            raise ValueError("time step, decision intervals, and steps per day must be positive")
        if not 0.0 < self.min_flow <= self.mean_flow <= self.max_flow:
            raise ValueError("flow values must satisfy 0 < min <= mean <= max")
        if not 0.0 < self.turbidity_min <= self.turbidity_mean <= self.turbidity_max:
            raise ValueError("turbidity values must satisfy 0 < min <= mean <= max")
        if min(self.coagulant_dose_max, self.flux_max, self.membrane.area, self.cl2_dose_max) <= 0.0:
            raise ValueError("dose maxima, flux, and membrane area must be positive")
        if self.contact_basin_volume_m3 <= 0.0:
            raise ValueError("contact basin volume must be positive")
        if not 0.0 <= self.air_scour <= 1.0:
            raise ValueError("air scour must be between zero and one")
        if min(self.tmp_noise_std, self.cl2_noise_std, self.tmp_t90_h, self.cl2_t90_h) < 0.0:
            raise ValueError("sensor noise and response times must be non-negative")
