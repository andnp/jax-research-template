from collections.abc import Callable, Mapping
from typing import Any, override

import jax
import jax.numpy as jnp
import pytest
from process_control.authoring import Action, Equipment, EquipmentPort, Exogenous, Inlet, Measurement, Plant
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import PrescribedContext
from process_control.instrumentation import LevelSensor, LevelSensorParams, RampLimitedPump, RampPumpParams
from process_control.inventory import IdentityChart
from process_control.measurements import ScaleReference, StateReference
from process_control.model import BoundModel, Params
from process_control.scenarios.pulse_train import PulseTrainParams
from process_control.sysid.resampling import canonicalize
from process_control.sysid.trace import SamplingKind, SignalRole, SignalSeries, SignalSpec, UniformTrace
from process_control.units.holdup import HoldupParams, OverflowLaw, VariableHoldup, holdup_policy
from process_control_benchmarks.ph_neutralization.config import PhNeutralizationConfig


@pytest.fixture(name="STEADY")
def steady_config() -> PhNeutralizationConfig:
    no_pulses = PulseTrainParams(0.0, 1.0, 0.0, 0.0)
    return PhNeutralizationConfig(
        flow_amplitude=0.0,
        min_flow=50.0,
        max_flow=50.0,
        flow_drift_scale=0.0,
        flow_slug=no_pulses,
        acid_amplitude=0.0,
        acid_drift_scale=0.0,
        acid_slug=no_pulses,
        alk_drift_scale=0.0,
        alk_drift_clip=0.0,
        ph_noise_std=0.0,
        flow_noise_std=0.0,
    )


INERT = ComponentSchema(
    names=("inert",),
    particulate=(False,),
    tss_factor=(0.0,),
    bases=(ComponentBasis("kg/m3", Quantity.PROXY, "inert"),),
)
CONTROL_PERIOD_H = 0.25
SAMPLE_PERIOD_S = 900.0


def _tank_model() -> BoundModel:
    unit = VariableHoldup(
        INERT,
        inlets=("inlet",),
        draws=("outlet",),
        overflow=None,
        chart=IdentityChart(),
        overflow_law=OverflowLaw.WEIR,
        context=PrescribedContext(pressure_pa=101_325.0),
    )
    tank = Equipment(
        "tank",
        unit,
        HoldupParams(v_min_m3=jnp.asarray(1e-3), capacity_m3=None),
        holdup_policy(unit),
        {
            "q_outlet": Action(
                "outlet",
                "m3/h",
                0.0,
                150.0,
                RampLimitedPump(),
                RampPumpParams(jnp.asarray(0.0), jnp.asarray(150.0), jnp.asarray(100.0), stop_output=jnp.asarray(0.0)),
            ),
            "temperature_k": Exogenous("temperature", "K", 273.0, 330.0),
        },
    )
    level_sensor = LevelSensorParams(jnp.asarray(0.25), jnp.asarray(0.0), jnp.asarray(5.0), jnp.asarray(0.0))
    plant = Plant(
        (tank,),
        (),
        {
            "inlet": Inlet(
                EquipmentPort("tank", "inlet"), (0.0, 150.0), ((0.0,), (10.0,)), (273.0, 330.0), (80_000.0, 120_000.0)
            )
        },
        {"outlet": EquipmentPort("tank", "outlet")},
        (
            Measurement(
                "level",
                ScaleReference(StateReference("tank", "m3", ("volume_m3",)), 1.0 / 60.0, "m"),
                "m",
                0.0,
                5.0,
                LevelSensor(0.25),
                level_sensor,
            ),
        ),
        (),
    )

    def initial_state(params: Params, inlets: Mapping[str, object]) -> Mapping[str, object]:
        del params, inlets
        return {"tank": unit.initial_state(150.0, jnp.asarray([150.0]))}

    return plant.bind((CONTROL_PERIOD_H, "h"), 4, initial_state, {"tank.draw_interlock": 0})


def _tank_series(total: int) -> tuple[dict[str, Any], dict[str, jax.Array]]:
    """Inlet exogenous values and outlet actions for `total` interval rows."""
    exogenous = {
        "inlet": {
            "flow": jnp.full((total,), 75.0),
            "components": jnp.ones((total, 1)),
            "temperature_k": jnp.full((total,), 293.15),
            "pressure_pa": jnp.full((total,), 101_325.0),
        },
        "temperature": jnp.full((total,), 293.15),
    }
    return exogenous, {"outlet": jnp.linspace(20.0, 90.0, total)}


def _tank_trace(
    n: int,
    exogenous: dict[str, Any],
    actions: dict[str, jax.Array],
    level: jax.Array | None = None,
    sampling_kind: SamplingKind = SamplingKind.POINT,
) -> UniformTrace:
    """A historian trace of `n` rows carrying the given replay inputs and a recorded level."""
    grid = jnp.arange(n, dtype=jnp.float32) * SAMPLE_PERIOD_S
    values = jnp.zeros(n) if level is None else level
    trace = canonicalize(
        (SignalSeries(grid, values, SignalSpec("level", SignalRole.MEASUREMENT, "m", target="sensor.level", sampling_kind=sampling_kind)),),
        grid,
        SAMPLE_PERIOD_S,
    )
    trace.arrays.exogenous.update(exogenous)
    trace.arrays.actions.update(actions)
    return trace


def _counting_tank() -> tuple[BoundModel, list[int]]:
    """A tank whose step calls are recorded, so a test can detect retracing."""
    base = _tank_model()
    traced: list[int] = []

    class CountingModel(BoundModel):
        @override
        def step(self, *args: Any, **kwargs: Any) -> Any:
            traced.append(1)
            return super().step(*args, **kwargs)

    return CountingModel(**{name: getattr(base, name) for name in base.__dataclass_fields__}), traced


@pytest.fixture(name="tank_model")
def tank_model_fixture() -> BoundModel:
    """A level-controlled tank with one outlet action and an inlet exogenous stream."""
    return _tank_model()


@pytest.fixture(name="counting_tank")
def counting_tank_fixture() -> tuple[BoundModel, list[int]]:
    """A tank whose step calls are recorded, so a test can detect retracing."""
    return _counting_tank()


@pytest.fixture(name="tank_series")
def tank_series_fixture() -> Callable[[int], tuple[dict[str, Any], dict[str, jax.Array]]]:
    """Factory for inlet exogenous values and outlet actions over a number of interval rows."""
    return _tank_series


@pytest.fixture(name="tank_trace")
def tank_trace_fixture() -> Callable[..., UniformTrace]:
    """Factory for a historian trace of given replay inputs and an optional recorded level."""
    return _tank_trace
