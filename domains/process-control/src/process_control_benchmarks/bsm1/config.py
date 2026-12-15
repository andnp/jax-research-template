from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import jax
from process_control.integration import Integrator
from process_control.scenarios.tabular_influent import DEFAULT_RANDOMIZATION, InfluentRandomization


@dataclass(frozen=True)
class InfluentTemperature:
    pass


@dataclass(frozen=True)
class SeasonalTemperature:
    mean: float = 15.0
    amplitude: float = 5.0
    period_h: float = 364.0 * 24.0
    phase: float | None = None


@dataclass(frozen=True)
class RecordedTemperature:
    series: jax.Array
    start_day: int | None = None
    record_start_date: date | None = None

    def __post_init__(self) -> None:
        if self.series.ndim != 1 or self.series.shape[0] == 0 or self.series.shape[0] % 24:
            raise ValueError("a recorded temperature series needs whole days of hourly values")
        if self.start_day is not None and not 0 <= self.start_day < self.series.shape[0] // 24:
            raise ValueError("start_day must be within the recorded temperature series")


type TemperatureMode = InfluentTemperature | SeasonalTemperature | RecordedTemperature


@dataclass(frozen=True)
class RewardWeights:
    effluent_quality: float = 1.0
    aeration_energy: float = 1.0
    pumping_energy: float = 1.0
    mixing_energy: float = 1.0
    sludge_production: float = 5.0
    sludge_wastage: float = 0.0
    limit_violation: float = 2000.0
    scale: float = 1e-4


@dataclass(frozen=True)
class Fixed:
    value: float


@dataclass(frozen=True)
class Open:
    action: str
    low: float | None = None
    high: float | None = None


type Setpoint = Fixed | Open


@dataclass(frozen=True)
class Loop:
    measurement: str
    setpoint: Setpoint
    initial_output: float
    kp: float
    ki: float
    feedforward: float
    tracking_time_h: float | None = None


type Drive = Fixed | Open | Loop


def default_drives() -> dict[str, Drive]:
    return {
        "kla_1": Fixed(0.0),
        "kla_2": Fixed(0.0),
        "kla_3": Open("kla_34"),
        "kla_4": Open("kla_34"),
        "kla_5": Open("kla_5"),
        "q_a": Loop(
            "s_nox_2",
            Fixed(1.0),
            55338.0 / 24.0,
            10000.0 / 24.0,
            (10000.0 / 24.0) / (0.025 * 24.0),
            18500.0 / 24.0,
            0.015 * 24.0,
        ),
        "q_r": Fixed(18446.0 / 24.0),
        "q_w": Open("q_w"),
    }


def reference_closed_loop_drives() -> dict[str, Drive]:
    drives = default_drives()
    drives.update(
        kla_3=Fixed(10.0),
        kla_4=Fixed(10.0),
        kla_5=Loop(
            "oxygen_5", Fixed(2.0), 3.5, 25.0 / 24.0, 25.0 / 24.0 / (0.002 * 24.0), 144.0 / 24.0, 0.001 * 24.0
        ),
        q_w=Fixed(385.0 / 24.0),
    )
    return drives


def bsm1_reference_closed_loop() -> BSM1Config:
    return BSM1Config(drives=reference_closed_loop_drives())


def bsm1_recycle_control() -> BSM1Config:
    drives = default_drives()
    drives.update(
        kla_3=Fixed(10.0),
        kla_4=Fixed(10.0),
        kla_5=reference_closed_loop_drives()["kla_5"],
        q_a=Open("q_a"),
        q_r=Open("q_r"),
        q_w=Fixed(385.0 / 24.0),
    )
    return BSM1Config(drives=drives)


def bsm1_combined_control() -> BSM1Config:
    drives = default_drives()
    drives.update(q_a=Open("q_a"), q_r=Open("q_r"), q_w=Fixed(385.0 / 24.0))
    return BSM1Config(drives=drives)


def bsm1_sludge_control() -> BSM1Config:
    drives = reference_closed_loop_drives()
    drives.update(q_r=Open("q_r"), q_w=Open("q_w"))
    return BSM1Config(drives=drives)


def bsm1_supervisory_control() -> BSM1Config:
    drives = default_drives()
    nitrate = drives["q_a"]
    if not isinstance(nitrate, Loop):
        raise TypeError("the BSM1 supervisory preset requires a nitrate loop")
    drives.update(
        kla_3=Fixed(10.0),
        kla_4=Fixed(10.0),
        kla_5=Loop(
            "oxygen_5",
            Open("kla_5_setpoint", 0.5, 4.0),
            3.5,
            25.0 / 24.0,
            25.0 / 24.0 / (0.002 * 24.0),
            144.0 / 24.0,
            0.001 * 24.0,
        ),
        q_a=Loop(
            nitrate.measurement,
            Open("q_a_setpoint", 0.0, 4.0),
            nitrate.initial_output,
            nitrate.kp,
            nitrate.ki,
            nitrate.feedforward,
            nitrate.tracking_time_h,
        ),
        q_w=Fixed(385.0 / 24.0),
    )
    return BSM1Config(drives=drives)


@dataclass(frozen=True)
class BSM1Config:
    control_interval_h: float = 1.0 / 60.0
    decision_intervals: int = 15
    substeps: int = 4
    integrator: Integrator = "rk4"
    influent: InfluentRandomization = DEFAULT_RANDOMIZATION
    temperature: TemperatureMode = InfluentTemperature()
    reward: RewardWeights = RewardWeights()
    sensor_noise: bool = True
    drives: dict[str, Drive] = field(default_factory=default_drives)

    def __post_init__(self) -> None:
        if self.control_interval_h <= 0.0 or self.decision_intervals < 1 or self.substeps < 1:
            raise ValueError("BSM1 control interval, decision length, and substeps must be positive")
        if set(self.drives) != {"kla_1", "kla_2", "kla_3", "kla_4", "kla_5", "q_a", "q_r", "q_w"}:
            raise ValueError("BSM1 configuration must define all eight control drives")
