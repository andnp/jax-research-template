from dataclasses import dataclass

from process_control.chemistry.precipitation import PrecipitationParams
from process_control.economics.bsm1_energy import INTERNAL_RECYCLE_KWH_PER_M3, KWH_PER_KG_OXYGEN
from process_control.units.asm2d import ASM2dParams


@dataclass(frozen=True)
class CombinedNPConfig:
    dt_h: float = 0.02
    decision_intervals: int = 1
    steps_per_day: int = 1200
    v_anaerobic: float = 500.0
    v_anoxic: float = 1000.0
    v_aerobic: float = 2000.0
    kla_max: float = 15.0
    s_o_sat: float = 8.0
    mean_flow: float = 500.0
    diurnal_amplitude: float = 100.0
    min_flow: float = 300.0
    max_flow: float = 700.0
    drift_scale: float = 0.1
    load_swing: float = 0.5
    q_recycle_max: float = 1500.0
    return_sludge_ratio: float = 1.0
    waste_sludge_ratio: float = 0.0123
    fe_dose_max: float = 20.0
    carbon_dose_max: float = 50.0
    asm2d: ASM2dParams = ASM2dParams()
    precipitation: PrecipitationParams = PrecipitationParams()
    po4_noise_std: float = 0.1
    nh4_noise_std: float = 0.3
    no3_noise_std: float = 0.3
    sensor_t90_h: float = 0.7746835482975458
    sensor_sample_interval_h: float = 0.12
    price_kwh: float = 0.15
    kwh_per_kg_o2: float = KWH_PER_KG_OXYGEN
    kwh_per_m3_recycle: float = INTERNAL_RECYCLE_KWH_PER_M3
    price_fe_kg: float = 2.0
    price_cod_kg: float = 1.0
    fine_po4_kg: float = 50.0
    fine_nh4_kg: float = 10.0
    fine_no3_kg: float = 10.0
    po4_limit: float = 1.0
    nh4_limit: float = 4.0
    no3_limit: float = 8.0

    def __post_init__(self) -> None:
        if self.dt_h <= 0.0 or self.decision_intervals <= 0 or self.steps_per_day <= 0:
            raise ValueError("interval and steps-per-day values must be positive")
        if min(self.v_anaerobic, self.v_anoxic, self.v_aerobic, self.kla_max, self.s_o_sat) <= 0.0:
            raise ValueError("reactor volumes and aeration bounds must be positive")
        if self.mean_flow <= 0.0 or self.min_flow <= 0.0 or self.max_flow < self.min_flow:
            raise ValueError("flow bounds must satisfy 0 < min <= max and mean > 0")
        if self.diurnal_amplitude <= 0.0 or self.drift_scale < 0.0 or self.load_swing < 0.0:
            raise ValueError("diurnal amplitude must be positive; drift and load swing must be non-negative")
        if min(self.q_recycle_max, self.fe_dose_max, self.carbon_dose_max) <= 0.0:
            raise ValueError("recycle and dosing bounds must be positive")
        if self.return_sludge_ratio < 0.0 or self.waste_sludge_ratio < 0.0:
            raise ValueError("sludge recycle and waste ratios must be non-negative")
        if min(self.po4_noise_std, self.nh4_noise_std, self.no3_noise_std, self.sensor_t90_h, self.sensor_sample_interval_h) < 0.0:
            raise ValueError("analyzer response and noise values must be non-negative")
        if min(
            self.price_kwh,
            self.kwh_per_kg_o2,
            self.kwh_per_m3_recycle,
            self.price_fe_kg,
            self.price_cod_kg,
            self.fine_po4_kg,
            self.fine_nh4_kg,
            self.fine_no3_kg,
        ) < 0.0:
            raise ValueError("costs and fines must be non-negative")
        if min(self.po4_limit, self.nh4_limit, self.no3_limit) <= 0.0:
            raise ValueError("effluent limits must be positive")
