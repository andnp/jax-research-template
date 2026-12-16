from dataclasses import dataclass, field

from process_control.units.anaerobic_digester import DigesterParams


@dataclass(frozen=True)
class AnaerobicDigesterConfig:
    dt: float = 0.04167
    steps_per_day: int = 24
    digester: DigesterParams = field(default_factory=DigesterParams)
    feed_cod_mean: float = 30_000.0
    feed_cod_amplitude: float = 8_000.0
    feed_cod_min: float = 15_000.0
    feed_cod_max: float = 50_000.0
    feed_cod_drift_scale: float = 250.0
    q_feed_max: float = 800.0
    q_feed_min: float = 50.0
    t_min: float = 30.0
    t_max: float = 40.0
    t_ramp_rate: float = 2.0
    vfa_noise_std: float = 20.0
    vfa_t90_h: float = 20.63935333321771
    ph_noise_std: float = 0.05
    ph_t90_h: float = 43.71218734881796
    biogas_noise_std: float = 50.0
    biogas_t90_h: float = 6.644387698269908
    alk_noise_std: float = 50.0
    cod_noise_std: float = 1_000.0
    cod_t90_h: float = 43.71218734881796
    sensor_sample_interval_h: float = 2.00016
    reward_w_biogas: float = 1.0
    reward_w_ch4: float = 0.5
    reward_w_vfa: float = 2.0
    reward_w_ph: float = 3.0
    reward_w_heat: float = 1.0
    feed_temperature: float = 15.0
    vfa_limit: float = 500.0
    vfa_violation_cap: float = 4.0
    ph_safe_low: float = 6.5
    ph_safe_high: float = 7.8
    # Max feed is 800 m³/d × 50 kg COD/m³; Buswell yields 10 mol gas ×
    # 22.4 L/mol ÷ 400 g COD = 0.56 m³/kg COD, giving a 22,400 m³/d ceiling.
    biogas_range_high: float = 22_400.0
    alkalinity_range_high: float = 10_000.0

    def __post_init__(self) -> None:
        if self.dt <= 0.0 or self.steps_per_day <= 0:
            raise ValueError("time step and steps per day must be positive")
        if not 0.0 < self.q_feed_min <= self.q_feed_max:
            raise ValueError("feed flow bounds must satisfy 0 < minimum <= maximum")
        if not 0.0 < self.feed_cod_min <= self.feed_cod_mean <= self.feed_cod_max:
            raise ValueError("feed COD bounds must contain the positive mean")
        if min(self.feed_cod_amplitude, self.feed_cod_drift_scale) < 0.0:
            raise ValueError("feed COD variation must be non-negative")
        if not 0.0 < self.t_min < self.t_max or self.t_ramp_rate <= 0.0:
            raise ValueError("temperature bounds and ramp rate must be positive and ordered")
        if min(self.vfa_noise_std, self.ph_noise_std, self.biogas_noise_std, self.alk_noise_std, self.cod_noise_std) < 0.0:
            raise ValueError("analyzer noise must be non-negative")
        if min(self.vfa_t90_h, self.ph_t90_h, self.biogas_t90_h, self.cod_t90_h, self.sensor_sample_interval_h) < 0.0:
            raise ValueError("analyzer response times must be non-negative")
        if min(self.reward_w_biogas, self.reward_w_ch4, self.reward_w_vfa, self.reward_w_ph, self.reward_w_heat) < 0.0:
            raise ValueError("reward weights must be non-negative")
        if self.vfa_limit <= 0.0 or self.vfa_violation_cap <= 0.0:
            raise ValueError("VFA limit and violation cap must be positive")
        if self.biogas_range_high <= 0.0 or self.alkalinity_range_high <= 0.0:
            raise ValueError("sensor ranges must be positive")
