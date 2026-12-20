"""Contracts for repeated bound-model replays."""

from collections.abc import Mapping
from typing import Any, override

import jax
import jax.numpy as jnp
import numpy as np
from process_control.authoring import Action, Equipment, EquipmentPort, Exogenous, Inlet, Measurement, Plant
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import PrescribedContext
from process_control.instrumentation import LevelSensor, LevelSensorParams, RampLimitedPump, RampPumpParams
from process_control.inventory import IdentityChart
from process_control.measurements import ScaleReference, StateReference
from process_control.model import BoundModel, Params
from process_control.sysid.resampling import canonicalize
from process_control.sysid.runner import replay_bound_model
from process_control.sysid.trace import SignalRole, SignalSeries, SignalSpec
from process_control.units.holdup import HoldupParams, OverflowLaw, VariableHoldup, holdup_policy

INERT = ComponentSchema(
    names=("inert",),
    particulate=(False,),
    tss_factor=(0.0,),
    bases=(ComponentBasis("kg/m3", Quantity.PROXY, "inert"),),
)
STEPS = 12
CONTROL_PERIOD_H = 0.25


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


def _replay_inputs(model: BoundModel):
    grid = jnp.arange(STEPS, dtype=jnp.float32) * 900.0
    trace = canonicalize(
        (SignalSeries(grid, jnp.zeros(STEPS), SignalSpec("level", SignalRole.MEASUREMENT, "m")),),
        grid,
        900.0,
    )
    exogenous = {
        "inlet": {
            "flow": jnp.full((STEPS,), 75.0),
            "components": jnp.ones((STEPS, 1)),
            "temperature_k": jnp.full((STEPS,), 293.15),
            "pressure_pa": jnp.full((STEPS,), 101_325.0),
        },
        "temperature": jnp.full((STEPS,), 293.15),
    }
    actions = {"outlet": jnp.linspace(20.0, 90.0, STEPS)}
    return trace, exogenous, actions


def test_repeated_replays_of_one_model_reuse_the_compiled_scan() -> None:
    """Trace the model step once per model and input shape, not once per replay call."""
    base = _tank_model()
    traced: list[int] = []

    class CountingModel(BoundModel):
        @override
        def step(self, *args: Any, **kwargs: Any) -> Any:
            traced.append(1)
            return super().step(*args, **kwargs)

    model = CountingModel(**{name: getattr(base, name) for name in base.__dataclass_fields__})
    params = model.default_params()
    trace, exogenous, actions = _replay_inputs(model)
    key = jax.random.key(0)

    first = replay_bound_model(model, params, trace, key, actions=actions, exogenous=exogenous)
    traces_after_first = len(traced)
    second = replay_bound_model(model, params, trace, key, actions=actions, exogenous=exogenous)

    assert traces_after_first > 0
    assert len(traced) == traces_after_first
    assert np.array_equal(
        np.asarray(first.arrays.predicted_sensors["level"]),
        np.asarray(second.arrays.predicted_sensors["level"]),
    )
