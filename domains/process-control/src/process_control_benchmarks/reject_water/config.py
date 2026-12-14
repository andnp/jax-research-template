from dataclasses import dataclass


@dataclass(frozen=True)
class RejectWaterConfig:
    """Reject-water return timing to a nitrifying plant.

    Main-plant flow is an assumed benchmark regime, not a sourced series: a wide swing makes return timing
    matter at peak load. Digester centrate ammonia is typically 500-1500 mg-N/L (Fux & Siegrist 2004, Water
    Sci. Technol. 50(10):19-26). The nitrifying zone is the BSM1 aerobic volume (three 1333 m³ reactors; Alex
    et al. 2008, BSM1 technical report) with ASM1's ammonia half-saturation (Henze et al. 1987). The maximum
    nitrification rate is calibrated for this benchmark, not a BSM1 kinetic rate: the balance settles near
    1.6 mg-N/L with no return and near 3 mg-N/L at mean flow with pass-through return, and the policy ranking
    (shut < pass-through < headroom, no overflow) holds for rates from 7.5 to 10.0 at 3- and 7-day horizons.
    """

    dt_h: float = 0.02
    decision_intervals: int = 1
    steps_per_day: int = 1200

    mean_flow: float = 769.0
    diurnal_amplitude: float = 400.0
    min_flow: float = 400.0
    max_flow: float = 1200.0
    drift_scale: float = 0.05
    influent_nh4: float = 31.56

    reject_nh4: float = 800.0
    reject_production: float = 8.0
    reject_tank_max: float = 200.0
    reject_tank_initial_fraction: float = 0.5
    q_reject_max: float = 30.0
    # Legacy returns the commanded flow at once; a full stroke within one step keeps that behaviour.
    reject_pump_max_ramp_rate: float = 1500.0

    plant_volume: float = 4000.0
    nitrification_rate: float = 9.5
    k_nh: float = 1.0
    nh4_baseline: float = 2.0

    nh4_noise_std: float = 0.5
    # Legacy smoothing a=0.7 every 6 steps of 0.02 h: T90 = -ln(10) * 0.12 h / ln(0.7).
    nh4_t90_h: float = 0.7746835482975458
    nh4_sample_interval_h: float = 0.12

    reward_w_nh4: float = 1.0
    # Overflow is priced per unit of production lost, so a dropped step costs the same whatever the tank size.
    reward_w_overflow: float = 1.0
    nh4_limit: float = 4.0

    @property
    def reject_tank_min_m3(self) -> float:
        """Suction reserve of one control interval at full return, so a draining step cannot jump past the wet level."""
        return self.q_reject_max * self.dt_h

    @property
    def nh4_range_high(self) -> float:
        """The largest plant ammonia the inlet can produce: full return at minimum main flow, no nitrification."""
        inflow = self.min_flow + self.q_reject_max
        return (self.min_flow * self.influent_nh4 + self.q_reject_max * self.reject_nh4) / inflow

    def __post_init__(self) -> None:
        if self.dt_h <= 0.0 or self.decision_intervals <= 0 or self.steps_per_day <= 0:
            raise ValueError("time step, interval count, and steps per day must be positive")
        if self.min_flow <= 0.0 or self.max_flow < self.min_flow or self.mean_flow <= 0.0:
            raise ValueError("main flow bounds must satisfy 0 < min <= max and mean > 0")
        if min(self.influent_nh4, self.reject_nh4, self.drift_scale, self.nh4_baseline) < 0.0:
            raise ValueError("ammonia concentrations and drift must be non-negative")
        if self.reject_production <= 0.0 or self.reject_tank_max <= 0.0 or self.q_reject_max <= 0.0:
            raise ValueError("reject production, tank size, and return capacity must be positive")
        if not 0.0 < self.reject_tank_initial_fraction <= 1.0 or self.reject_pump_max_ramp_rate <= 0.0:
            raise ValueError("initial tank fraction must be in (0, 1] and the pump ramp rate positive")
        if self.reject_tank_max * self.reject_tank_initial_fraction <= self.reject_tank_min_m3:
            raise ValueError("the initial tank volume must exceed the suction reserve of one interval at full return")
        if self.plant_volume <= 0.0 or self.nitrification_rate < 0.0 or self.k_nh <= 0.0:
            raise ValueError("plant volume and half-saturation must be positive, nitrification rate non-negative")
        if self.nh4_noise_std < 0.0 or self.nh4_t90_h < 0.0 or self.nh4_sample_interval_h < 0.0:
            raise ValueError("ammonia analyzer response, noise, and sample interval must be non-negative")
        if min(self.reward_w_nh4, self.reward_w_overflow) < 0.0 or self.nh4_limit <= 0.0:
            raise ValueError("reward weights must be non-negative and the ammonia limit positive")
