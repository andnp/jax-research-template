from dataclasses import dataclass

from process_control.disturbances.generator import DisturbanceSpec, required_disturbance_slots
from process_control.scenarios.pulse_train import PulseTrainParams

HOURS_PER_MINUTE = 1.0 / 60.0
LITRES_PER_CUBIC_METRE = 1000.0
PRESSURE_PA = 101_325.0


@dataclass(frozen=True)
class PhNeutralizationConfig:
    """Synthetic assumptions without field calibration are labelled ASSUMED."""

    dt: float = 1.0  # min
    steps_per_day: int = 1440
    temperature_k: float = 298.15  # ASSUMED
    # Covered, non-aerated tanks conserve carbonate; no CO2 stripping is assumed.
    volume_1: float = 0.6
    volume_2: float = 0.4

    # Assumed flow in L/min; amplitude, drift, and slugs are scenario variation.
    mean_flow: float = 50.0
    flow_amplitude: float = 8.0
    min_flow: float = 25.0
    max_flow: float = 90.0
    flow_drift_scale: float = 0.2
    flow_drift_clip: float = 10.0
    flow_slug: PulseTrainParams = PulseTrainParams(1.0 / 1440, 20.0, 15.0, 30.0)
    # Largest nominal flow plus the largest default slug; rain events can exceed 1.0 normalized.
    flow_obs_scale: float = 120.0

    # Strong mineral acid in eq/m3 (meq/L), all assumed.
    acid_mean: float = 5.0
    acid_amplitude: float = 2.0
    acid_min: float = 1.0
    acid_max: float = 12.0
    acid_drift_scale: float = 0.01
    acid_drift_clip: float = 1.5
    acid_slug: PulseTrainParams = PulseTrainParams(1.0 / 1440, 20.0, 3.0, 8.0)
    # Hidden NaHCO3 alkalinity in eq/m3 = mol/m3; 3 eq/m3 is about 150 mg/L as CaCO3.
    alk_mean: float = 3.0
    alk_min: float = 0.5
    alk_max: float = 8.0
    alk_drift_scale: float = 0.05
    alk_drift_clip: float = 2.5
    # Assumed 1.5x peak duty at 120 L/min over the stated acid/alkalinity range.
    pump_1_max: float = 2.1
    pump_2_max: float = 0.9
    # Vendor nominal 1:1000 turndown, not a verified accuracy limit: Grundfos DDA 17-7,
    # https://www.lenntech.com/grundfos/DDAFAM/97974134/DDA-17-7-WITH-ACCESS.html. A 10:1 setting is
    # the stress case because it cannot span the estimated peak duty (Neptune spec sheet).
    turndown: float = 1000.0
    dose_line_delay: float = 0.75

    # Assumed electrode plus sample-loop response/noise; flow-meter noise is in L/min.
    ph_t90_min: float = 1.0
    ph_noise_std: float = 0.05
    flow_noise_std: float = 1.0
    # Illustrative band; permit limits are site-specific. 40 CFR 403.5 prohibits pH below 5.
    band_low: float = 6.0
    band_high: float = 9.0
    margin_low: float = 6.5
    margin_high: float = 8.5
    band_penalty: float = 0.5  # ASSUMED $/(pH unit)^2/min
    naoh_price_per_kg: float = 0.8  # ASSUMED active-NaOH bid: Concord NC, June 2025
    solver_iterations: int = 20
    # Float32 solver tolerance remains far below the configured electrode noise.
    solver_tolerance: float = 1e-3
    disturbance_specs: tuple[DisturbanceSpec, ...] = ()

    @property
    def disturbance_slot_count(self) -> int:
        return required_disturbance_slots(
            self.disturbance_specs,
            max_arrival_weight=max(self.max_flow / self.mean_flow, 1e-6),
        )

    def __post_init__(self) -> None:
        if self.dt <= 0.0 or self.volume_1 <= 0.0 or self.volume_2 <= 0.0:
            raise ValueError("dt and both reactor volumes must be positive")
        if self.steps_per_day <= 0 or self.flow_obs_scale <= 0.0:
            raise ValueError("steps_per_day and flow_obs_scale must be positive")
        if self.min_flow > self.max_flow or self.acid_min > self.acid_max or self.alk_min > self.alk_max:
            raise ValueError("flow, acid, and alkalinity minima must not exceed their maxima")
        if self.pump_1_max <= 0.0 or self.pump_2_max <= 0.0 or self.turndown < 1.0:
            raise ValueError("pump capacities must be positive and turndown must be at least one")
        if self.dose_line_delay < 0.0 or self.ph_t90_min < 0.0:
            raise ValueError("dose line delay and pH sensor response time must be non-negative")
        if self.ph_noise_std < 0.0 or self.flow_noise_std < 0.0:
            raise ValueError("sensor noise standard deviations must be non-negative")
        if self.solver_iterations <= 0 or self.solver_tolerance <= 0.0:
            raise ValueError("solver iterations and tolerance must be positive")
        if not 0.0 <= self.band_low < self.band_high <= 14.0:
            raise ValueError("pH reward band must satisfy 0 <= low < high <= 14")
        if not 0.0 <= self.margin_low < self.margin_high <= 14.0:
            raise ValueError("pH margin band must satisfy 0 <= low < high <= 14")
