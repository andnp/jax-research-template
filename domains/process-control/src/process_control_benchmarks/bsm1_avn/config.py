from dataclasses import dataclass, field, replace

from process_control.integration import Integrator
from process_control.scenarios.tabular_influent import DEFAULT_RANDOMIZATION, InfluentRandomization
from process_control.units.asmg1.parameters import ASMG1Params

from process_control_benchmarks.bsm1.config import Fixed, InfluentTemperature, Open, TemperatureMode
from process_control_benchmarks.bsm1_avn.initial_state import BSM1AvNInitialState


@dataclass(frozen=True)
class BSM1AvNConfig:
    initial_state: BSM1AvNInitialState | None = None
    composite_window_hours: float = 2.0
    influent: InfluentRandomization = field(default_factory=lambda: replace(DEFAULT_RANDOMIZATION, profile_weights=(0.0, 1.0, 0.0, 0.0)))
    temperature: TemperatureMode = field(default_factory=InfluentTemperature)
    biology_params: ASMG1Params = field(default_factory=ASMG1Params)
    integrator: Integrator = "etdrk4"
    substeps: int = 6
    wastage: Fixed | Open = Fixed(385.0 / 24.0)
    sensor_noise: bool = True

    def __post_init__(self) -> None:
        if self.composite_window_hours <= 0.0 or self.substeps < 1:
            raise ValueError("AvN composite duration and integration substeps must be positive")


AVN_OBSERVATION_SCALES = (
    10.0,
    10.0,
    10.0,
    3.0,
    10.0,
    1000.0,
    10.0,
    10.0,
    30.0,
    1.0,
    1.0,
    25.0,
    3.0,
    1.0,
    5.0 / 24.0,
)
AVN_OBSERVATIONS = (
    "s_nh4_5",
    "s_no2_5",
    "s_no3_5",
    "oxygen_5",
    "s_no3_2",
    "influent_flow",
    "influent_s_nh4",
    "rolling_24h_effluent_nh4",
    "rolling_24h_effluent_n_ges",
    "time_of_day_sin",
    "time_of_day_cos",
    "temperature",
    "kla_5_setpoint",
    "last_action_aerated_fraction",
    "last_action_carbon_flow",
)
