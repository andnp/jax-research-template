"""Configuration for the identified H2S scrubber benchmark."""

from dataclasses import dataclass
from enum import StrEnum
from math import inf, isclose, isfinite, pi
from types import MappingProxyType

from process_control.chemistry.redox import ElectrodeCalibration
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.controllers.pi_controller import PIControllerParams
from process_control.scenarios.gas_source import GasSourceParams
from process_control.units.h2s_scrubber.bulk_chlorine_decay import BulkChlorineDecayParams
from process_control.units.h2s_scrubber.contactor import ContactorParams
from process_control.units.h2s_scrubber.plant import ScrubberLiquidParams
from process_control.units.h2s_scrubber.sulfide_oxidation import sulfate_yield
from process_control.units.h2s_scrubber.thiosulfate_oxidation import ThiosulfateOxidationParams
from process_control.units.hydraulics import LevelGeometry, PrismaticGeometry
from process_control.units.residual_rate import ResidualRate

CAUSTIC_ML_PER_MIN_PER_RPM = 1.008 * 1000.0 / 60.0
BLEACH_ML_PER_MIN_PER_RPM = 1.632 * 1000.0 / 60.0


class H2SScenario(StrEnum):
    NOMINAL = "nominal"
    LOAD_SHIFT = "load_shift"


@dataclass(frozen=True, slots=True)
class H2SScenarioContract:
    name: H2SScenario
    load_shift_step: int | None
    load_shift_multiplier: float


H2S_SCENARIO_CONTRACTS = MappingProxyType({
    H2SScenario.NOMINAL: H2SScenarioContract(H2SScenario.NOMINAL, None, 1.0),
    H2SScenario.LOAD_SHIFT: H2SScenarioContract(H2SScenario.LOAD_SHIFT, 2_000, 2.0),
})


@dataclass(frozen=True, slots=True)
class H2SObjectiveProfile:
    name: str
    target_efficiency: float
    outlet_h2s_limit_ppm: float
    efficiency_penalty_weight: float
    source: str


ARC0879C_OBJECTIVE = H2SObjectiveProfile(
    "arc0879c_85_percent", 0.85, 1.0, 100.0, "Benchmark objective profile with an 85% threshold."
)
DEPLOYMENT_OBJECTIVE = H2SObjectiveProfile(
    "deployment_90_percent", 0.90, 1.0, 100.0,
    "Public case study reports a 90% operating target and a 90.2% median for 2025; not independent validation.",
)
HISTORICAL_OBJECTIVE = H2SObjectiveProfile(
    "historical_95_percent", 0.95, 1.0, 100.0, "Historical benchmark configuration; not a verified operating target."
)
H2S_OBJECTIVE_PROFILES = MappingProxyType(
    {profile.name: profile for profile in (ARC0879C_OBJECTIVE, DEPLOYMENT_OBJECTIVE, HISTORICAL_OBJECTIVE)}
)


@dataclass(frozen=True)
class H2SOperatingCosts:
    weight: float = 0.12
    caustic_per_l: float = 0.45
    bleach_per_l: float = 0.83
    makeup_per_l: float = 0.0014
    energy_per_kwh: float = 0.12
    recirc_kwh_per_m3: float = 0.4
    pump_kwh_per_l: float = 0.0001


@dataclass(frozen=True)
class SetpointRange:
    low: float
    high: float
    default: float
    operator: float


@dataclass(frozen=True)
class MeteringPumpLoop:
    setpoint: SetpointRange
    controller: PIControllerParams
    flow_l_per_h_per_rpm: tuple[float, float]
    device: str
    stop_rpm: float
    max_ramp: float
    sensor_noise: float
    sensor_t90: float
    sensor_drift_std_per_sqrt_h: float
    selector_mode: int


@dataclass(frozen=True)
class MakeupValveLoop:
    setpoint: SetpointRange
    controller: PIControllerParams
    position_knots_pct: tuple[float, ...]
    flow_knots_l_per_min: tuple[float, ...]
    close_level_mm: float
    reopen_level_mm: float
    flow_max_l_per_min: float
    max_ramp: float
    sensor_noise: float
    sensor_t90: float
    sensor_drift_std_per_sqrt_h: float
    selector_mode: int


@dataclass(frozen=True)
class SumpConfig:
    geometry: LevelGeometry = PrismaticGeometry(area_m2=pi * 2.896**2 / 4.0)
    level_min_m: float = 0.05
    level_max_m: float = 0.7
    nominal_level_m: float = 0.595
    overflow_crest_m: float = 0.585
    overflow_pipe_diameter_m: float = 0.075
    overflow_discharge_coefficient: float = 0.6
    initial_temperature_c: float = 25.0
    substeps: int = 10
    initial_free_chlorine_mol_per_m3: float = 2.7
    initial_chloride_mol_per_m3: float = 30.0
    initial_excess_base_mol_per_m3: float = 0.1


@dataclass(frozen=True)
class H2SAnalyzers:
    inlet_min_ppm: float = 0.0
    inlet_max_ppm: float = 100.0
    outlet_min_ppm: float = 0.0
    outlet_max_ppm: float = 30.0
    end_tolerance: float = 0.0


@dataclass(frozen=True)
class H2SScrubberConfig:
    dt: float = 1.0 / 12.0
    supervisory_period_hours: float = 0.5
    scenario: H2SScenario = H2SScenario.NOMINAL
    objective: H2SObjectiveProfile = ARC0879C_OBJECTIVE
    analyzers: H2SAnalyzers = H2SAnalyzers()
    loop_modes: LoopModeCodes = LoopModeCodes(remote=32, local=16)
    caustic: MeteringPumpLoop = MeteringPumpLoop(
        SetpointRange(9.4, 10.0, 9.8, 9.8),
        PIControllerParams(5.0 / CAUSTIC_ML_PER_MIN_PER_RPM, 1.0 / CAUSTIC_ML_PER_MIN_PER_RPM,
                           15.0 / CAUSTIC_ML_PER_MIN_PER_RPM, 0.0, 125.0, setpoint_weight=1.0),
        (1.008, 0.576), "A", 0.0, inf, 0.05, 1.1806753322569987, 0.0, 32,
    )
    bleach: MeteringPumpLoop = MeteringPumpLoop(
        SetpointRange(650.0, 750.0, 700.0, 670.0),
        PIControllerParams(0.1 / BLEACH_ML_PER_MIN_PER_RPM, 0.02 / BLEACH_ML_PER_MIN_PER_RPM,
                           20.0 / BLEACH_ML_PER_MIN_PER_RPM, 0.0, 125.0, setpoint_weight=1.0),
        (1.632, 1.632), "A", 0.0, inf, 5.0, 0.859904263209681, 0.0, 32,
    )
    bleach_mixing_time_constant: float = 0.0
    makeup: MakeupValveLoop = MakeupValveLoop(
        SetpointRange(10.0, 30.0, 20.0, 19.0),
        PIControllerParams(5.0, 2.0, 47.5, 0.0, 100.0),
        (0.0, 100.0), (0.0, 40.0), 695.0, 600.0, 40.0, 50.0, 0.02, 0.5379746863177401, 0.0, 32,
    )
    sump: SumpConfig = SumpConfig()
    sulfate_fraction: float = sulfate_yield(9.8)
    liquid: ScrubberLiquidParams = ScrubberLiquidParams(
        0.5, 1.515, 150.0, 1.2, 0.0, ElectrodeCalibration(-400.0, 1.0),
        BulkChlorineDecayParams(0.0, 0.0), 0.0, 0.1, ThiosulfateOxidationParams(0.0), 0.0,
    )
    contactor: ContactorParams = ContactorParams(column_area_m2=0.0992)
    recirc_flow: float = 1.8
    gas_source: GasSourceParams = GasSourceParams(
        mean_gas_flow=500.0, gas_flow_amplitude=100.0, min_gas_flow=200.0,
        max_gas_flow=800.0, mean_h2s_ppm=50.0, h2s_amplitude=20.0,
    )
    synthetic_gas_temperature_c: float = 25.0
    inlet_co2_ppm: float = 420.0
    makeup_alkalinity_mol_per_m3: float = 0.0
    steps_per_day: int = 288
    costs: H2SOperatingCosts = H2SOperatingCosts()
    caustic_active: bool = True
    bleach_active: bool = True
    residuals: tuple[ResidualRate, ...] = ()

    def __post_init__(self) -> None:
        if not isfinite(self.dt) or not isfinite(self.supervisory_period_hours):
            raise ValueError("process and supervisory periods must be finite")
        if self.dt <= 0.0 or self.supervisory_period_hours <= 0.0:
            raise ValueError("process and supervisory periods must be positive")
        if not isclose(self.supervisory_period_hours / self.dt, round(self.supervisory_period_hours / self.dt)):
            raise ValueError("supervisory period must be a multiple of the process step")
        if not isfinite(self.synthetic_gas_temperature_c):
            raise ValueError("synthetic gas temperature must be finite")
        if (
            not isfinite(self.objective.target_efficiency)
            or not 0.0 <= self.objective.target_efficiency <= 1.0
            or not isfinite(self.objective.outlet_h2s_limit_ppm)
            or self.objective.outlet_h2s_limit_ppm < 0.0
            or not isfinite(self.objective.efficiency_penalty_weight)
            or self.objective.efficiency_penalty_weight < 0.0
        ):
            raise ValueError("objective profile values must be finite and within their physical ranges")
        if self.caustic.device not in ("A", "B") or self.bleach.device not in ("A", "B"):
            raise ValueError("selected chemical pump must be A or B")
        pump_rates = (*self.caustic.flow_l_per_h_per_rpm, *self.bleach.flow_l_per_h_per_rpm)
        if len(self.caustic.flow_l_per_h_per_rpm) != 2 or len(self.bleach.flow_l_per_h_per_rpm) != 2:
            raise ValueError("chemical pump curves must define A and B flow rates")
        if any(not isfinite(rate) or rate <= 0.0 for rate in pump_rates):
            raise ValueError("chemical pump flow rates must be finite and positive")
        if (
            not isfinite(self.makeup.reopen_level_mm)
            or not isfinite(self.makeup.close_level_mm)
            or self.makeup.reopen_level_mm >= self.makeup.close_level_mm
        ):
            raise ValueError("makeup valve level thresholds must be finite and increasing")
        ranges = (
            (self.analyzers.inlet_min_ppm, self.analyzers.inlet_max_ppm),
            (self.analyzers.outlet_min_ppm, self.analyzers.outlet_max_ppm),
        )
        if any(not isfinite(low) or not isfinite(high) or low >= high for low, high in ranges):
            raise ValueError("analyzer ranges must be finite and increasing")
