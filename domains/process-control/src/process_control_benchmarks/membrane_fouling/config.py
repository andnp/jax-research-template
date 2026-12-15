from dataclasses import dataclass, field

from process_control.units.membrane import MembraneParams


@dataclass(frozen=True)
class MembraneFoulingConfig:
    """Synthetic operating assumptions for the membrane control task.

    The cited membrane references support the SDK equations, not these benchmark values.
    """

    dt_h: float = 0.01
    steps_per_day: int = 2400
    horizon_steps: int = 2400
    membrane: MembraneParams = field(
        default_factory=lambda: MembraneParams(
            alpha_cake=5e14,
            irr_fraction=0.1,
            bw_duration=1.0 / 60.0,
            cip_interval=1e9,
            forced_cip_duration=4.0,
        )
    )
    flux_min: float = 0.01
    flux_max: float = 0.05
    feed_flow: float = 10.0
    feed_tss_mean: float = 50.0
    feed_tss_amplitude: float = 20.0
    feed_tss_min: float = 10.0
    feed_tss_max: float = 150.0
    feed_tss_drift_scale: float = 1.0
    feed_tss_drift_clip: float = 40.0
    demand_mean: float = 0.65
    demand_amplitude: float = 0.2
    bw_age_ref_h: float = 6.0
    tmp_noise_std: float = 500.0
    tmp_t90_h: float = 1.3112607196069703
    tmp_sample_interval_h: float = 0.06
    water_value: float = 0.5
    electricity_price: float = 0.10
    pump_efficiency: float = 0.7
    scour_kw_per_m2: float = 0.02
    backwash_water_price: float = 0.5
    cip_chemical_cost: float = 5.0
    tmp_target: float = 80_000.0
    reward_w_tmp: float = 1.0

    def __post_init__(self) -> None:
        if self.dt_h <= 0.0 or self.steps_per_day <= 0 or self.horizon_steps <= 0:
            raise ValueError("time step and episode lengths must be positive")
        if not 0.0 < self.flux_min <= self.flux_max or self.feed_flow <= 0.0:
            raise ValueError("flux bounds and feed flow must be positive and ordered")
        if not 0.0 < self.feed_tss_min <= self.feed_tss_mean <= self.feed_tss_max:
            raise ValueError("feed TSS bounds must contain the mean")
        if self.feed_tss_amplitude < 0.0 or self.feed_tss_drift_scale < 0.0 or self.feed_tss_drift_clip < 0.0:
            raise ValueError("feed TSS amplitude and drift must be non-negative")
        if not 0.0 <= self.demand_mean - self.demand_amplitude <= self.demand_mean + self.demand_amplitude:
            raise ValueError("diurnal demand must stay non-negative")
        if self.tmp_noise_std < 0.0 or self.tmp_t90_h < 0.0 or self.tmp_sample_interval_h < 0.0:
            raise ValueError("TMP analyzer parameters must be non-negative")
        if min(self.water_value, self.electricity_price, self.scour_kw_per_m2, self.backwash_water_price, self.cip_chemical_cost) < 0.0:
            raise ValueError("economic coefficients must be non-negative")
        if self.pump_efficiency <= 0.0 or self.tmp_target >= self.membrane.max_tmp:
            raise ValueError("pump efficiency must be positive and TMP target below the membrane limit")
