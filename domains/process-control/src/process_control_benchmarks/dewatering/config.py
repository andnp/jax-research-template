from dataclasses import dataclass, field

from process_control.units.dewatering import DewateringParams


@dataclass(frozen=True)
class DewateringConfig:
    dt_h: float = 0.05
    steps_per_day: int = 480
    press: DewateringParams = field(default_factory=DewateringParams)

    feed_tss_mean: float = 10_000.0
    feed_tss_amplitude: float = 3_000.0
    feed_tss_min: float = 5_000.0
    feed_tss_max: float = 18_000.0
    feed_tss_drift_scale: float = 100.0

    q_in_mean: float = 22.0
    q_in_amplitude: float = 5.0
    q_in_min: float = 3.0
    q_in_max: float = 45.0
    q_in_drift_scale: float = 0.5
    q_in_drift_clip: float = 8.0

    polymer_demand_drift_scale: float = 0.05
    polymer_demand_clip: float = 0.7

    tank_volume_max: float = 60.0
    tank_init_fraction: float = 0.5
    dose_max: float = 150.0

    filtrate_noise_std: float = 10.0
    filtrate_t90_h: float = 0.9015151103887696
    filtrate_sample_interval_h: float = 0.2
    dryness_noise_std: float = 0.005
    dryness_t90_h: float = 0.16609640474436815

    polymer_cost: float = 5.0
    disposal_cost: float = 80.0
    haul_cost: float = 15.0
    recycle_cost: float = 1.0
    cost_scale: float = 50.0
    reward_w_filtrate: float = 1.0
    filtrate_limit: float = 500.0

    @property
    def tank_min_volume(self) -> float:
        return self.press.max_throughput * self.dt_h

    @property
    def filtrate_range_high(self) -> float:
        return self.feed_tss_max

    def __post_init__(self) -> None:
        if self.dt_h <= 0.0 or self.steps_per_day <= 0:
            raise ValueError("time step and steps per day must be positive")
        if not 0.0 < self.tank_init_fraction <= 1.0 or self.tank_volume_max <= self.tank_min_volume:
            raise ValueError("tank capacity must exceed the draw reserve and initial fraction must be in (0, 1]")
        if self.press.max_throughput <= 0.0:
            raise ValueError("press maximum throughput must be positive")
        if self.tank_volume_max * self.tank_init_fraction <= self.tank_min_volume:
            raise ValueError("initial tank volume must exceed one interval's maximum press draw")
        if not 0.0 <= self.press.base_capture <= self.press.max_capture <= 1.0:
            raise ValueError("press capture values must satisfy 0 <= base <= maximum <= 1")
        if not 0.0 <= self.press.base_dryness <= self.press.max_dryness <= 1.0:
            raise ValueError("press dryness values must satisfy 0 <= base <= maximum <= 1")
        if min(self.press.k_polymer_capture, self.press.ki_polymer_capture, self.press.k_polymer_dryness) <= 0.0:
            raise ValueError("press polymer response constants must be positive")
        if min(self.press.speed_penalty, self.press.dryness_speed_penalty) < 0.0:
            raise ValueError("press speed penalties must be non-negative")
        if not 0.0 < self.feed_tss_min <= self.feed_tss_mean <= self.feed_tss_max:
            raise ValueError("feed TSS values must satisfy 0 < min <= mean <= max")
        if not 0.0 < self.q_in_min <= self.q_in_mean <= self.q_in_max:
            raise ValueError("feed flow values must satisfy 0 < min <= mean <= max")
        if min(self.feed_tss_drift_scale, self.q_in_drift_scale, self.polymer_demand_drift_scale) < 0.0:
            raise ValueError("scenario drift scales must be non-negative")
        if self.polymer_demand_clip < 0.0 or self.dose_max <= 0.0:
            raise ValueError("polymer demand clip must be non-negative and dose maximum positive")
        if min(self.filtrate_noise_std, self.dryness_noise_std, self.filtrate_t90_h, self.dryness_t90_h) < 0.0:
            raise ValueError("analyzer time constants and noise must be non-negative")
        if min(self.polymer_cost, self.disposal_cost, self.haul_cost, self.recycle_cost, self.reward_w_filtrate) < 0.0:
            raise ValueError("costs and reward weight must be non-negative")
        if self.cost_scale <= 0.0 or self.filtrate_limit <= 0.0:
            raise ValueError("cost scale and filtrate limit must be positive")
