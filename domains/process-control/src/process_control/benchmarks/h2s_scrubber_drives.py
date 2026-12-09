"""Dosing loops of the H2S scrubber: loop parameters, drives and the action space."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from process_control.control_slots.action_space import ActionSpace
from process_control.control_slots.evaluation import Drive
from process_control.control_slots.loop import Loop, PIControllerAdapter
from process_control.control_slots.sources import Fixed, Open
from process_control.controllers.pi_controller import PIControllerParams

if TYPE_CHECKING:
    from process_control.benchmarks.h2s_scrubber import H2SScrubberConfig


# caustic pump PDP-65322: 1.008 L/h per rpm
CAUSTIC_ML_PER_MIN_PER_RPM = 1.008 * 1000.0 / 60.0
# bleach pumps PDP-65313/14: 1.632 L/h per rpm
BLEACH_ML_PER_MIN_PER_RPM = 1.632 * 1000.0 / 60.0
PUMP_DEVICE_NAMES = ("A", "B")


@dataclass(frozen=True)
class SetpointRange:
    """The agent's setpoint bounds, the setpoint a direct-dosing loop holds, and the operator's local setpoint."""

    low: float
    high: float
    default: float
    operator: float


@dataclass(frozen=True)
class MeteringPumpLoop:
    """A PI loop trimming a duty/standby pair of metering pumps from an analyzer reading."""

    setpoint: SetpointRange
    controller: PIControllerParams  # output_min/output_max are the pump speed bounds (rpm)
    flow_l_per_h_per_rpm: tuple[float, float]
    device: str
    stop_rpm: float
    max_ramp: float  # rpm per hour
    sensor_noise: float
    sensor_t90: float
    sensor_drift_std_per_sqrt_h: float
    selector_mode: int
    drive: Drive | None = None


@dataclass(frozen=True)
class MakeupValveLoop:
    """A PI loop setting the makeup valve from the metered makeup flow, cut off above a high sump level."""

    setpoint: SetpointRange
    controller: PIControllerParams  # output_min/output_max are the valve position bounds (%)
    position_knots_pct: tuple[float, ...]
    flow_knots_l_per_min: tuple[float, ...]
    close_level_mm: float
    reopen_level_mm: float
    flow_max_l_per_min: float
    max_ramp: float  # valve position % per hour
    sensor_noise: float
    sensor_t90: float
    sensor_drift_std_per_sqrt_h: float
    selector_mode: int
    drive: Drive | None = None


_MEASUREMENTS = {"caustic": "ph", "bleach": "orp", "makeup": "makeup_flow"}
type DosingLoopName = Literal["caustic", "bleach", "makeup"]


def _dosing_loop(config: H2SScrubberConfig, loop: DosingLoopName) -> MeteringPumpLoop | MakeupValveLoop:
    match loop:
        case "caustic":
            return config.caustic
        case "bleach":
            return config.bleach
        case "makeup":
            return config.makeup


def _supervisory_period(config: H2SScrubberConfig) -> int:
    return round(config.supervisory_period_hours / config.dt)


def supervisory_dosing(config: H2SScrubberConfig, loop: DosingLoopName) -> Loop:
    spec = _dosing_loop(config, loop)
    controller = PIControllerAdapter(spec.controller, initial_output=spec.controller.ff)
    return Loop(
        controller,
        _MEASUREMENTS[loop],
        Open(f"{loop}_setpoint", spec.setpoint.low, spec.setpoint.high, _supervisory_period(config)),
        config.loop_modes,
    )


def direct_dosing(config: H2SScrubberConfig, loop: DosingLoopName) -> Open:
    spec = _dosing_loop(config, loop)
    bounds = spec.controller
    return Open(f"{loop}_dose", float(bounds.output_min), float(bounds.output_max), _supervisory_period(config))


def get_action_space(config: H2SScrubberConfig) -> ActionSpace:
    if config.caustic.drive is None or config.bleach.drive is None or config.makeup.drive is None:
        raise ValueError("every H2S dosing handle must declare a drive")
    drives = (config.caustic.drive, config.bleach.drive, config.makeup.drive)
    return replace(ActionSpace.collect(drives, default_period=1), env_step_period=1)


def feedforward_dosing(config: H2SScrubberConfig, loop: DosingLoopName, residual: Open) -> Loop:
    spec = _dosing_loop(config, loop)
    controller = PIControllerAdapter(spec.controller, initial_output=spec.controller.ff)
    period = _supervisory_period(config)
    return Loop(controller, _MEASUREMENTS[loop], Fixed(spec.setpoint.default), config.loop_modes, replace(residual, period=period))
