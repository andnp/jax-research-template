from collections.abc import Callable, Mapping
from dataclasses import fields, replace
from typing import override

import jax
import jax.numpy as jnp
import pytest
from process_control.acceptance.adapter import Exogenous, Step
from process_control.acceptance.bound_model import (
    BoundModelBuild,
    ExternalTransferRoute,
    InventorySpec,
    InventoryTerm,
    TransferRoute,
)
from process_control.acceptance.closure import inventory_closure
from process_control.acceptance.report import Verdict
from process_control.actuators.ramp_limited import RampLimitedActuatorState
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.fields import EvaluationGroup, GroupResult, LocalField, Phase, PortSpec, PrescribedContext, StreamField
from process_control.flowsheet import ContinuousInput, Node, Port, RhsEvaluation, build_flowsheet
from process_control.instrumentation import (
    ActuatorBinding,
    ActuatorPort,
    InputSignalSpec,
    Instrumentation,
    LevelSensor,
    LevelSensorParams,
    LoopBinding,
    LoopSetpoint,
    PassthroughInstrument,
    PILevelLoop,
    PILevelLoopParams,
    RampLimitedPump,
    RampPumpParams,
    SensorBinding,
    actuator_output_signal,
)
from process_control.integration import Integrator, _advance_impl, _replay_accepted_path, advance_ode
from process_control.integration_policy import finite_only_policy
from process_control.integration_records import AdvanceResult, AdvanceStatus, IntegrationContext
from process_control.inventory import HoldupState, IdentityChart
from process_control.ledger import LedgerSpec
from process_control.measurements import (
    ConstantReference,
    IntervalIntegral,
    ScaleReference,
    StateReference,
    inlet_flow_reference,
    input_signal_reference,
    outlet_flow_reference,
)
from process_control.model import ActionSpec, BoundModel, ExogenousSpec, FieldSpec, Handle, Interface, Params, SensorSpec, StepStatus, bind
from process_control.sensors.response_time import SensorState
from process_control.streams import Stream
from process_control.sysid.parameter_space import ParameterCoordinate, ParameterSpace
from process_control.units.contract import ContinuousUnit
from process_control.units.holdup import CAPACITY_ACTIVE, HoldupParams, OverflowLaw, VariableHoldup, holdup_policy


def _equalization_model(
    initial_concentration: float = 1.0,
    initial_volume: float = 150.0,
    minimum_volume: float = 1e-3,
    capacity_overflow: bool = True,
    control_period: float = 0.25,
    substeps: int = 4,
    pump_max: float = 150.0,
    noise_period: float = 0.25,
    pump_ramp_rate: float = 100.0,
    pump_stop_output: float = 0.0,
) -> BoundModel:
    schema = ComponentSchema(
        names=("inert",),
        particulate=(False,),
        tss_factor=(0.0,),
        bases=(ComponentBasis("kg/m3", Quantity.PROXY, "inert"),),
    )
    unit = VariableHoldup(
        schema,
        inlets=("inlet",),
        draws=("outlet",),
        overflow="overflow" if capacity_overflow else None,
        chart=IdentityChart(),
        overflow_law=OverflowLaw.CAPACITY if capacity_overflow else OverflowLaw.WEIR,
        context=PrescribedContext(pressure_pa=101_325.0),
    )
    node_params = HoldupParams(
        v_min_m3=jnp.asarray(minimum_volume),
        capacity_m3=jnp.asarray(300.0) if capacity_overflow else None,
    )
    flowsheet = build_flowsheet(
        {"tank": Node(unit, node_params, inputs={"q_outlet": "q_outlet", "temperature_k": "temperature"}, policy=holdup_policy(unit))},
        [],
        {"inlet": Port("tank", "inlet")},
        {
            "outlet": Port("tank", "outlet"),
            **({"overflow": Port("tank", "overflow")} if capacity_overflow else {}),
        },
    )

    outlet_pump = RampLimitedPump()
    sensor_params = LevelSensorParams(jnp.asarray(0.25), jnp.asarray(0.0), jnp.asarray(5.0), jnp.asarray(0.0))
    flow_sensor_params = LevelSensorParams(jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(150.0), jnp.asarray(0.0))
    instrumentation = Instrumentation(
        sensors={
            "level": SensorBinding(
    LevelSensor(noise_period),
    "level",
    (),
    "m",
    ScaleReference(StateReference("tank", ("volume_m3",)), 1.0 / 60.0),
),
            "inlet_flow": SensorBinding(
    LevelSensor(noise_period),
    "inlet_sensor",
    (),
    "m3/h",
    inlet_flow_reference("inlet"),
),
            "outlet_flow": SensorBinding(
    LevelSensor(noise_period),
    "outlet_sensor",
    (),
    "m3/h",
    outlet_flow_reference("outlet"),
),
        },
        actuators={
            "outlet": ActuatorBinding(
                outlet_pump,
                "q_outlet",
                "pump",
                (),
                "m3/h",
                outlet_flow_reference("outlet"),
                continuous=outlet_pump.continuous_input,
            )
        },
        loops={},
        signals={
            "q_outlet": InputSignalSpec((), "m3/h"),
            "temperature": InputSignalSpec((), "K"),
        },
        default_params={
            "level": sensor_params,
            "inlet_sensor": flow_sensor_params,
            "outlet_sensor": flow_sensor_params,
            "pump": RampPumpParams(
                jnp.asarray(0.0), jnp.asarray(pump_max), jnp.asarray(pump_ramp_rate),
                stop_output=jnp.asarray(pump_stop_output),
            ),
        },
    )
    stream_fields = {
        "flow": FieldSpec((), "m3/h", 0.0, 150.0),
        "components": FieldSpec((1,), ("kg/m3",), (0.0,), (10.0,)),
        "temperature_k": FieldSpec((), "K", 273.0, 330.0),
        "pressure_pa": FieldSpec((), "Pa", 80_000.0, 120_000.0),
    }
    specs = Interface(
        actions=(ActionSpec("outlet", (), "m3/h", 0.0, 150.0, ActuatorPort('outlet')),),
        exogenous=(
            ExogenousSpec("inlet", "inlet", fields=stream_fields),
            ExogenousSpec("temperature", "temperature", (), "K", 273.0, 330.0),
        ),
        sensors=(
            SensorSpec("level", (), "m", 0.0, 5.0, "level"),
            SensorSpec("inlet_flow", (), "m3/h", 0.0, 150.0, "inlet_flow"),
            SensorSpec("outlet_flow", (), "m3/h", 0.0, 150.0, "outlet_flow"),
        ),
    )

    def initial_state(params: Params, inlets: Mapping[str, Stream]) -> Mapping[str, object]:
        del params, inlets
        holdup = unit
        amounts = jnp.asarray([initial_volume * initial_concentration])
        return {"tank": holdup.initial_state(initial_volume, amounts)}

    return bind(
        flowsheet,
        instrumentation,
        specs,
        control_period=control_period,
        substeps=substeps,
        initial_state=initial_state,
        initial_modes={
            **({"tank.capacity_active": 0} if capacity_overflow else {}),
            "tank.draw_interlock": 0,
        },
    )


def _inlet(flow: float | jax.Array = 75.0) -> dict[str, jax.Array | Mapping[str, jax.Array]]:
    return {
        "inlet": {
            "flow": jnp.asarray(flow),
            "components": jnp.asarray([1.0]),
            "temperature_k": jnp.asarray(293.15),
            "pressure_pa": jnp.asarray(101_325.0),
        },
        "temperature": jnp.asarray(293.15),
    }


class _LoopProbeUnit(ContinuousUnit[jax.Array, None]):
    @property
    def inlet_ports(self) -> Mapping[str, PortSpec]:
        return {}

    @property
    def outlet_ports(self) -> Mapping[str, PortSpec]:
        return {"out": PortSpec(_LOOP_SCHEMA, Phase.LIQUID)}

    @property
    def evaluation_groups(self) -> tuple[EvaluationGroup, ...]:
        return (
            EvaluationGroup(
                "outlet",
                tuple(LocalField("out", field) for field in StreamField),
                (),
                input_names=("q_outlet", "mode", "local_setpoint", "manual_output", "setpoint_weight", "temperature"),
            ),
        )

    @property
    def input_ports(self) -> tuple[str, ...]:
        return ("q_outlet", "mode", "local_setpoint", "manual_output", "setpoint_weight", "temperature")

    @property
    def stateful(self) -> bool:
        return True

    def evaluate_group(
        self, group_name: str, state: jax.Array, reads: Mapping[LocalField, jax.Array],
        inputs: Mapping[str, jax.Array], params: None,
    ) -> GroupResult:
        del state, reads, params
        if group_name != "outlet":
            raise ValueError(f"unknown probe group {group_name!r}")
        return GroupResult(
            (inputs["q_outlet"], jnp.asarray((1.0,)), inputs["temperature"], jnp.asarray(101_325.0)),
            (),
        )

    def derivatives(
        self, state: jax.Array, inlets: Mapping[str, Stream], inputs: Mapping[str, jax.Array], params: None,
        outlets: Mapping[str, Stream],
    ) -> jax.Array:
        del inlets, inputs, params
        return jnp.zeros_like(state)

    def project(self, state: jax.Array, params: None) -> jax.Array:
        del params
        return state


_LOOP_SCHEMA = ComponentSchema(
    names=("inert",),
    particulate=(False,),
    tss_factor=(0.0,),
    bases=(ComponentBasis("kg/m3", Quantity.PROXY, "inert"),),
)


class _FloorProbeUnit(_LoopProbeUnit):
    """Drains at a constant rate and projects the state back to zero, so every substep's floor injects mass."""

    @override
    def derivatives(
        self, state: jax.Array, inlets: Mapping[str, Stream], inputs: Mapping[str, jax.Array], params: None,
        outlets: Mapping[str, Stream],
    ) -> jax.Array:
        del inlets, inputs, params
        return jnp.full_like(state, -1.0)

    @override
    def project(self, state: jax.Array, params: None) -> jax.Array:
        del params
        return jnp.maximum(state, 0.0)


def _dynamic_loop_model(unit: _LoopProbeUnit | None = None, substeps: int = 1):
    if unit is None:
        unit = _LoopProbeUnit()
    signals = {
        "q_outlet": InputSignalSpec((), "m3/h"),
        "mode": InputSignalSpec((), "dimensionless"),
        "local_setpoint": InputSignalSpec((), "m3/h"),
        "manual_output": InputSignalSpec((), "m3/h"),
        "setpoint_weight": InputSignalSpec((), "dimensionless"),
        "temperature": InputSignalSpec((), "K"),
    }
    loop_modes = LoopModeCodes(remote=1, local=2, manual=(3,))
    outlet_pump = RampLimitedPump()

    instrumentation = Instrumentation(
        sensors={
            "pv": SensorBinding(
    PassthroughInstrument(),
    "pv",
    (),
    "m3/h",
    ConstantReference(0.0),
),
            "output": SensorBinding(
    PassthroughInstrument(),
    "output",
    (),
    "m3/h",
    input_signal_reference("q_outlet"),
),
        },
        actuators={
            "outlet": ActuatorBinding(
                outlet_pump,
                "q_outlet",
                "pump",
                (),
                "m3/h",
                continuous=outlet_pump.continuous_input,
            )
        },
        loops={
            "control": LoopBinding(
                PILevelLoop(loop_modes), "pv", "outlet", "setpoint", "loop", (), "m3/h",
                param_signals={
                    "mode": "mode",
                    "local_setpoint": "local_setpoint",
                    "manual_output": "manual_output",
                    "setpoint_weight": "setpoint_weight",
                },
            )
        },
        signals=signals,
        default_params={
            "pv": None,
            "output": None,
            "pump": RampPumpParams(jnp.asarray(0.0), jnp.asarray(100.0), jnp.asarray(1000.0)),
            "loop": PILevelLoopParams(
                jnp.asarray(1.0), jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(100.0),
                jnp.asarray(1), jnp.asarray(0.0),
            ),
        },
    )
    flowsheet = build_flowsheet(
        {"probe": Node(unit, None, {name: name for name in signals}, policy=finite_only_policy())},
        (),
        {},
        {"out": Port("probe", "out")},
    )
    specs = Interface(
        actions=(ActionSpec("setpoint", (), "m3/h", 0.0, 100.0, LoopSetpoint('control')),),
        exogenous=(
            ExogenousSpec("mode", "mode", (), "dimensionless", 1.0, 3.0),
            ExogenousSpec("local_setpoint", "local_setpoint", (), "m3/h", 0.0, 100.0),
            ExogenousSpec("manual_output", "manual_output", (), "m3/h", 0.0, 100.0),
            ExogenousSpec("setpoint_weight", "setpoint_weight", (), "dimensionless", 0.0, 1.0),
            ExogenousSpec("temperature", "temperature", (), "K", 273.0, 330.0),
        ),
        sensors=(
            SensorSpec("pv", (), "m3/h", 0.0, 100.0, "pv"),
            SensorSpec("output", (), "m3/h", 0.0, 100.0, "output"),
        ),
    )

    def initial_state(params: Params, inlets: Mapping[str, Stream]) -> Mapping[str, object]:
        del params, inlets
        return {"probe": jnp.asarray(0.0)}

    return bind(flowsheet, instrumentation, specs, 0.25, substeps, initial_state, {})


type DynamicLoopCase = tuple[
    BoundModel,
    Params,
    dict[str, jax.Array],
    Handle,
    Callable[..., tuple[Handle, dict[str, jax.Array], StepStatus]],
]


@pytest.fixture(scope="module")
def dynamic_loop_case() -> DynamicLoopCase:
    model = _dynamic_loop_model()
    params = model.default_params()
    exogenous = {
        "mode": jnp.asarray(1),
        "local_setpoint": jnp.asarray(20.0),
        "manual_output": jnp.asarray(7.0),
        "setpoint_weight": jnp.asarray(0.5),
        "temperature": jnp.asarray(293.15),
    }
    handle, _, status = model.init(jax.random.key(81), params, exogenous)
    assert status.integration_status == AdvanceStatus.SUCCESS
    return model, params, exogenous, handle, jax.jit(model.step)


def test_bound_model_routes_dynamic_loop_mode_setpoint_and_manual_output(dynamic_loop_case: DynamicLoopCase):
    """One compiled minimal plant selects remote, local, and manual operation per step."""
    _, params, exogenous, handle, compiled_step = dynamic_loop_case
    expectations = ((1, 5.0), (2, 10.0), (3, 7.0))
    for mode, expected in expectations:
        next_exogenous = exogenous | {"mode": jnp.asarray(mode)}
        handle, sensors, status = compiled_step(
            handle, {"setpoint": jnp.asarray(10.0)}, next_exogenous, jax.random.key(mode), params
        )
        assert status.integration_status == AdvanceStatus.SUCCESS
        assert jnp.allclose(sensors["output"], expected)


def _dynamic_loop_exogenous() -> dict[str, jax.Array]:
    return {
        "mode": jnp.asarray(1),
        "local_setpoint": jnp.asarray(20.0),
        "manual_output": jnp.asarray(7.0),
        "setpoint_weight": jnp.asarray(0.5),
        "temperature": jnp.asarray(293.15),
    }


def test_step_status_reports_projection_injected_mass_summed_over_substeps() -> None:
    """A floor that injects mass is reported per state component, accumulated over the step's substeps."""
    model = _dynamic_loop_model(_FloorProbeUnit(), substeps=4)
    params = model.default_params()
    exogenous = _dynamic_loop_exogenous()
    key = jax.random.key(131)
    handle, _, _ = model.init(key, params, exogenous)
    _, _, status = model.step(handle, {"setpoint": jnp.asarray(10.0)}, exogenous, key, params)

    delta = status.projection_delta["probe"]
    assert status.integration_status == AdvanceStatus.SUCCESS
    assert isinstance(delta, jax.Array)
    assert jnp.allclose(delta, 0.25)


def test_step_status_projection_delta_is_zero_without_projection() -> None:
    """Identity projections report no delta."""
    model = _dynamic_loop_model()
    params = model.default_params()
    exogenous = _dynamic_loop_exogenous()
    key = jax.random.key(132)
    handle, _, _ = model.init(key, params, exogenous)
    _, _, status = model.step(handle, {"setpoint": jnp.asarray(10.0)}, exogenous, key, params)

    delta = status.projection_delta["probe"]
    assert isinstance(delta, jax.Array)
    assert jnp.array_equal(delta, jnp.asarray(0.0))


def test_bound_model_runs_under_jit_vmap_and_scan():
    """A bound equalization model supports the JAX transforms used by batched environments."""
    model = _equalization_model()
    params = model.default_params()
    key = jax.random.key(7)
    handle, _, _ = model.init(key, params, _inlet())
    action = {"outlet": jnp.asarray(90.0)}
    compiled_step = jax.jit(model.step)
    next_handle, sensors, status = compiled_step(handle, action, _inlet(), key, params)
    assert jnp.isfinite(sensors["level"])
    assert status.integration_status == 0
    assert status.substep_sensors == {}
    def duplicate(value: jax.Array) -> jax.Array:
        return jnp.stack((value, value))

    def level_for_handle(current: Handle) -> jax.Array:
        return model.step(current, action, _inlet(), key, params)[1]["level"]

    batched = jax.vmap(level_for_handle)(jax.tree.map(duplicate, handle))
    assert batched.shape == (2,)

    def scan_step(carry: Handle, _: None) -> tuple[Handle, jax.Array]:
        next_handle = model.step(carry, action, _inlet(), key, params)[0]
        step_count = model.inspect(next_handle)["step_count"].value
        if not isinstance(step_count, jax.Array):
            raise TypeError("step_count inspection value must be an array")
        return next_handle, step_count

    _, final = jax.lax.scan(
        scan_step,
        next_handle,
        None,
        length=2,
    )
    assert isinstance(final, jax.Array)
    assert final.shape == (2,)
    assert "plant.tank" in model.inspect(next_handle)


def test_capture_substep_readings_are_reported_from_the_final_sample() -> None:
    """Capture mode advances sensors at each nominal boundary.

    The ordinary step reading remains the last captured reading.
    """
    model = _equalization_model(substeps=4)
    params = model.default_params()
    key = jax.random.key(181)
    handle, _, _ = model.init(key, params, _inlet())
    action = {"outlet": jnp.asarray(90.0)}

    ordinary_handle, _, ordinary_status = model.step(handle, action, _inlet(), key, params)
    captured_step = jax.jit(model.step, static_argnames=("capture_substeps",))
    captured_handle, readings, status = captured_step(
        handle, action, _inlet(), key, params, capture_substeps=True
    )

    assert ordinary_status.substep_sensors == {}
    assert status.integration_status == AdvanceStatus.SUCCESS
    assert set(status.substep_sensors) == set(readings)
    for name, substep_readings in status.substep_sensors.items():
        assert substep_readings.shape == (4,)
        assert jnp.array_equal(readings[name], substep_readings[-1])
    assert all(
        bool(equal)
        for equal in jax.tree.leaves(jax.tree.map(jnp.array_equal, captured_handle._state.plant, ordinary_handle._state.plant))
    )


def test_actuator_realization_updates_output_and_plant_input() -> None:
    """A stopped pump exposes zero realized output to both inspection and the plant flow."""
    model = _equalization_model(pump_stop_output=1.0)
    params = model.default_params()
    handle, _, _ = model.init(jax.random.key(17), params, _inlet())

    next_handle, sensors, _ = model.step(handle, {"outlet": jnp.asarray(0.8)}, _inlet(), jax.random.key(18), params)

    actuator_state = next_handle._state.actuator_states["outlet"]
    assert isinstance(actuator_state, RampLimitedActuatorState)
    assert actuator_state.current_output == 0.0
    assert sensors["outlet_flow"] == 0.0


def test_batched_equalization_primal_matches_serial_lanes_bit_for_bit():
    """Compare serial and batched current-primal execution.

    All 64 environment results must match bit for bit.
    """
    model = _equalization_model()
    params = model.default_params()
    inlet = _inlet()
    handles, _, _ = model.init(jax.random.key(109), params, inlet)

    def duplicate(value: jax.Array) -> jax.Array:
        return jnp.broadcast_to(value, (64, *value.shape))

    batched_handles = jax.tree.map(duplicate, handles)
    actions = jnp.full((64,), 75.0)
    keys = jax.random.split(jax.random.key(110), 64)

    def step(handle: Handle, action: jax.Array, key: jax.Array):
        return model.step(handle, {"outlet": action}, inlet, key, params)

    def repeat(
        values: Handle, commands: jax.Array, step_keys: jax.Array
    ):
        def one(args: tuple[Handle, jax.Array, jax.Array]):
            return step(args[0], args[1], args[2])

        return jax.lax.map(one, (values, commands, step_keys))

    serial = jax.jit(repeat)(batched_handles, actions, keys)
    parallel = jax.jit(jax.vmap(step))(batched_handles, actions, keys)

    assert all(
        jnp.array_equal(serial_leaf, parallel_leaf)
        for serial_leaf, parallel_leaf in zip(
            jax.tree.leaves(serial), jax.tree.leaves(parallel), strict=True
        )
    )


def test_batched_equalization_reverse_mode_matches_per_lane_gradients():
    """Different lanes take different retry and event paths.

    The batched gradient equals the sum of lane gradients, including a held lane.
    """
    lane_models = (
        _equalization_model(initial_volume=299.9, control_period=1.0, substeps=16, pump_ramp_rate=1000.0),
        _equalization_model(initial_volume=250.0, control_period=1.0, substeps=16, pump_ramp_rate=1000.0),
        _equalization_model(
            initial_volume=2.0, minimum_volume=1.0, control_period=1.0, substeps=16,
            pump_ramp_rate=1000.0,
        ),
        _equalization_model(
            initial_volume=1.2, minimum_volume=1.0, control_period=1.0, substeps=16,
            pump_ramp_rate=1000.0,
        ),
    )
    model = lane_models[0]
    params = model.default_params()
    lane_handles = tuple(
        lane_model.init(jax.random.key(index), lane_model.default_params(), _inlet())[0]
        for index, lane_model in enumerate(lane_models)
    )
    def stack_arrays(*values: jax.Array) -> jax.Array:
        return jnp.stack(values)

    handles = jax.tree.map(stack_arrays, *lane_handles)
    actions = jnp.asarray((0.0, 75.0, 150.0, 150.0))
    keys = jax.random.split(jax.random.key(88), len(lane_models))
    lane_count = len(lane_models)
    inlet = {
        "inlet": {
            "flow": jnp.full((lane_count,), 75.0),
            "components": jnp.full((lane_count, 1), 1.0),
            "temperature_k": jnp.full((lane_count,), 293.15),
            "pressure_pa": jnp.full((lane_count,), 101_325.0),
        },
        "temperature": jnp.full((lane_count,), 293.15),
    }

    def lane_level(
        rate: jax.Array,
        handle: Handle,
        action: jax.Array,
        key: jax.Array,
        exogenous: Mapping[str, object],
    ) -> jax.Array:
        pump = RampPumpParams(jnp.asarray(0.0), jnp.asarray(150.0), rate)
        changed = Params(params.nodes, {**params.instruments, "pump": pump})
        _, sensors, _ = model.step(handle, {"outlet": action}, exogenous, key, changed)
        return sensors["level"]

    def batched_loss(rate: jax.Array) -> jax.Array:
        levels = jax.vmap(lane_level, in_axes=(None, 0, 0, 0, 0))(
            rate, handles, actions, keys, inlet
        )
        return jnp.sum(levels)

    def lane_step(
        handle: Handle,
        action: jax.Array,
        key: jax.Array,
        exogenous: Mapping[str, object],
    ):
        return model.step(handle, {"outlet": action}, exogenous, key, params)

    _, _, statuses = jax.vmap(lane_step)(handles, actions, keys, inlet)
    rate = jnp.asarray(1000.0)
    batched_gradient = jax.grad(batched_loss)(rate)
    lane_gradients = jax.vmap(
        jax.grad(lane_level, argnums=0), in_axes=(None, 0, 0, 0, 0)
    )(rate, handles, actions, keys, inlet)

    assert len(set(int(value) for value in statuses.retries)) > 1
    assert jnp.any(statuses.transitions > 0)
    assert jnp.any(statuses.held_last_good)
    assert jnp.all(jnp.isfinite(lane_gradients))
    assert jnp.isfinite(batched_gradient)
    assert jnp.allclose(batched_gradient, jnp.sum(lane_gradients), rtol=1e-5, atol=1e-7)


def test_etdrk4_reverse_mode_transposes_batched_states_and_params():
    """Reverse-mode gradients transpose through batched ETDRK4 states and rates.

    Differentiating a vmapped rollout must match vmapping the single-lane gradients.
    """
    def final_state(rate: jax.Array, initial: jax.Array) -> jax.Array:
        def derivative(state: jax.Array) -> jax.Array:
            return rate * state

        return advance_ode(
            derivative,
            lambda state: state,
            initial,
            0.5,
            substeps=2,
            integrator="etdrk4",
        ).state[0]

    rates = jnp.asarray((-0.4, -0.3, -0.2, -0.1))
    states = jnp.asarray(((2.0,), (1.5,), (1.0,), (0.5,)))
    shared_rate = jnp.asarray(-0.4)
    shared_state = jnp.asarray((2.0,))

    def state_loss(batch: jax.Array) -> jax.Array:
        return jnp.sum(jax.vmap(final_state, in_axes=(None, 0))(shared_rate, batch))

    def rate_loss(batch: jax.Array) -> jax.Array:
        return jnp.sum(jax.vmap(final_state, in_axes=(0, None))(batch, shared_state))

    state_gradient = jax.grad(state_loss)(states)
    state_reference = jax.vmap(jax.grad(final_state, argnums=1), in_axes=(None, 0))(
        shared_rate, states
    )
    rate_gradient = jax.grad(rate_loss)(rates)
    rate_reference = jax.vmap(jax.grad(final_state, argnums=0), in_axes=(0, None))(
        rates, shared_state
    )

    assert jnp.all(jnp.isfinite(state_gradient))
    assert jnp.all(jnp.isfinite(rate_gradient))
    assert jnp.allclose(state_gradient, state_reference, rtol=1e-6, atol=1e-8)
    assert jnp.allclose(rate_gradient, rate_reference, rtol=1e-6, atol=1e-8)
    assert jnp.all(jnp.abs(state_gradient) > 0.0)
    assert jnp.all(jnp.abs(rate_gradient) > 0.0)


def test_accepted_path_replay_matches_equalization_event_primals():
    """Compare equalization replay states and decisions at both holdup boundaries.

    Decisions are exact. Replayed states and quadratures allow 1e-12 relative error with zero
    absolute tolerance because separately compiled stages can differ by a few floating-point ulps.
    """
    cases = (
        ("capacity", 299.0, 1e-3, 75.0, 0.0, 0.25, 4, 1, 0, 0),
        ("minimum", 2.0, 1.0, 0.0, 150.0, 1.0, 16, 1, 2, 3),
    )
    for (
        label, initial_volume, minimum_volume, inlet_flow, outlet_flow,
        interval, substeps, transitions, event_index, retries,
    ) in cases:
        model = _equalization_model(
            initial_volume=initial_volume,
            minimum_volume=minimum_volume,
            control_period=interval,
            substeps=substeps,
            pump_ramp_rate=1000.0,
        )
        params = model.default_params()
        unit = model.flowsheet.nodes["tank"].unit
        schema = unit.inlet_ports["inlet"].schema
        inlet = Stream(
            jnp.asarray(inlet_flow), jnp.asarray((1.0,)), jnp.asarray(293.15),
            jnp.asarray(101_325.0), schema, Phase.LIQUID,
        )
        inlets = {"inlet": inlet}
        inputs = {"q_outlet": jnp.asarray(outlet_flow), "temperature": jnp.asarray(293.15)}
        system = model.flowsheet._guarded_system(inlets, inputs)
        state = model.initial_state(params, inlets)
        context = model.flowsheet.initial_context(model.initial_modes)
        primal, tape = _advance_impl(
            system, state, context, jnp.asarray(interval), substeps, model.budget, "rk4", record=True
        )
        replay_state, replay_quadratures, replay_completed = _replay_accepted_path(
            system, state, context, jnp.asarray(interval), tape, primal.quadratures,
            primal.status, substeps, "rk4", None,
        )

        assert jnp.array_equal(primal.status, AdvanceStatus.SUCCESS)
        assert jnp.array_equal(tape.status, primal.status)
        assert jnp.array_equal(primal.checks.transitions, transitions)
        assert jnp.array_equal(primal.checks.event_index, event_index)
        assert jnp.array_equal(
            jnp.sum(tape.active, dtype=jnp.int32),
            primal.checks.segments - primal.checks.retries,
        )
        assert jnp.array_equal(primal.checks.retries, retries)
        state_pairs = tuple(zip(jax.tree.leaves(primal.state), jax.tree.leaves(replay_state), strict=True))
        relative_differences = [
            jnp.where(
                expected == 0.0,
                jnp.where(actual == expected, 0.0, jnp.inf),
                jnp.abs(actual - expected) / jnp.abs(expected),
            )
            for expected_leaf, actual_leaf in state_pairs
            for expected, actual in zip(expected_leaf.reshape(-1), actual_leaf.reshape(-1), strict=True)
        ]
        max_relative_difference = float(jnp.max(jnp.stack(relative_differences)))
        print(f"equalization {label} replay max_rel={max_relative_difference:.9g}")
        assert max_relative_difference <= 1e-12
        assert all(
            bool(jnp.allclose(left, right, rtol=1e-12, atol=0.0))
            for left, right in state_pairs
        )
        assert all(
            bool(jnp.allclose(left, right, rtol=1e-12, atol=0.0))
            for left, right in zip(
                jax.tree.leaves(primal.quadratures), jax.tree.leaves(replay_quadratures), strict=True
            )
        )
        assert jnp.array_equal(primal.completed_time_h, replay_completed)


def _continuous_flow_model(period: float = 0.25, initial_volume: float = 100.0) -> BoundModel:
    """A level-neutral equalization tank that exposes outlet flow integration directly."""
    return _equalization_model(
        initial_volume=initial_volume,
        minimum_volume=1e-3,
        capacity_overflow=False,
        control_period=period,
        pump_max=150.0,
        pump_ramp_rate=100.0,
    )


def _continuous_flow_inputs(model: BoundModel) -> tuple[Mapping[str, Stream], jax.Array]:
    schema = model.flowsheet.nodes["tank"].unit.inlet_ports["inlet"].schema
    stream = Stream(
        jnp.asarray(0.0),
        jnp.asarray([1.0]),
        jnp.asarray(293.15),
        jnp.asarray(101_325.0),
        schema,
        Phase.LIQUID,
    )
    return {"inlet": stream}, jnp.asarray(293.15)


def test_flowsheet_integrates_external_liquid_inlets_automatically() -> None:
    """External inlet quadratures capture the accepted volume and component amounts."""
    model = _continuous_flow_model()
    flowsheet = model.flowsheet
    inlet = Stream(
        jnp.asarray(2.0),
        jnp.asarray([1.0]),
        jnp.asarray(293.15),
        jnp.asarray(101_325.0),
        flowsheet.nodes["tank"].unit.inlet_ports["inlet"].schema,
        Phase.LIQUID,
    )
    inlets = {"inlet": inlet}
    state = model.initial_state(model.default_params(), inlets)
    name = "tank.inlet@in"

    result = flowsheet.advance(
        state,
        inlets,
        {"q_outlet": jnp.asarray(0.0), "temperature": jnp.asarray(293.15)},
        model.control_period,
        model.substeps,
        flowsheet.initial_context(model.initial_modes),
    )

    assert name in result.quadratures
    assert float(result.quadratures[name]["volume"]) == pytest.approx(0.5)
    assert float(result.quadratures[name]["inert"]) == pytest.approx(0.5)


def _tank_volume(state: Mapping[str, object]) -> jax.Array:
    tank = state["tank"]
    assert isinstance(tank, HoldupState)
    return tank.volume_m3


def _ramp_state(state: Mapping[str, object]) -> RampLimitedActuatorState:
    actuator = state["actuator.outlet"]
    assert isinstance(actuator, RampLimitedActuatorState)
    return actuator


def _flow_ledger() -> LedgerSpec:
    def rates(
        _: Mapping[str, object],
        __: RhsEvaluation,
        inputs: Mapping[str, jax.Array],
        ___: IntegrationContext,
    ) -> Mapping[str, jax.Array]:
        return {"volume": inputs["q_outlet"]}

    return LedgerSpec("delivered", {"volume": "m3"}, rates)


def _acceptance_holdup_build(
    initial_volume: float = 240.0,
    *,
    capacity_overflow: bool = False,
    initial_flow: float = 0.0,
) -> BoundModelBuild:
    """Build a synthetic holdup with an explicit inlet source and outlet ledgers."""
    base = _equalization_model(
        initial_volume=initial_volume,
        capacity_overflow=capacity_overflow,
        pump_ramp_rate=100.0,
        noise_period=0.25,
    )
    level_params = base.instrumentation.default_params["level"]
    assert isinstance(level_params, LevelSensorParams)
    instrumentation = replace(
        base.instrumentation,
        default_params={
            **base.instrumentation.default_params,
            "level": replace(level_params, t90=jnp.asarray(0.0)),
        },
    )

    def flow_rate(port: str):
        def rates(
            _: Mapping[str, object],
            evaluation: RhsEvaluation,
            __: Mapping[str, jax.Array],
            ___: IntegrationContext,
        ) -> Mapping[str, jax.Array]:
            return {"volume": evaluation.streams[Port("tank", port)].flow}

        return rates

    ledgers = [LedgerSpec("outlet", {"volume": "m3/h"}, flow_rate("outlet"))]
    if capacity_overflow:
        ledgers.append(LedgerSpec("overflow", {"volume": "m3/h"}, flow_rate("overflow")))
    model = replace(
        base,
        instrumentation=instrumentation,
        flowsheet=replace(base.flowsheet, ledgers=tuple(ledgers)),
    )
    params = model.default_params()
    leaf_paths = {
        jax.tree_util.keystr(path): value for path, value in jax.tree_util.tree_leaves_with_path(params)
    }
    t90_path = next(path for path in leaf_paths if path.endswith(".t90"))
    parameter_space = ParameterSpace(
        (ParameterCoordinate("level.t90", t90_path, 0.0, 0.5, unit="h", source="synthetic sensor datasheet"),),
        params,
    )
    routes = (
        TransferRoute("outlet", "volume", "tank.water.out", -1.0, "m3"),
        *((TransferRoute("overflow", "volume", "tank.water.spill", -1.0, "m3"),) if capacity_overflow else ()),
    )
    return BoundModelBuild(
        model=model,
        parameter_space=parameter_space,
        initial_exogenous=_inlet(initial_flow),
        inventory_specs={
            "tank.water": InventorySpec("m3", (InventoryTerm("tank.volume_m3"),)),
        },
        transfer_routes=routes,
        external_transfer_routes=(
            ExternalTransferRoute("tank.water.in", (("inlet", "flow"),), 1.0, "m3"),
        ),
    )


def _acceptance_initial(volume: float) -> dict[str, jax.Array]:
    return {
        "tank.volume_m3": jnp.asarray(volume),
        "tank.amount_coordinates": jnp.asarray([volume]),
    }


def _acceptance_inputs(horizon: int, flow: float = 0.0) -> Exogenous:
    return {
        "inlet": {
            "flow": jnp.full((horizon,), flow),
            "components": jnp.ones((horizon, 1)),
            "temperature_k": jnp.full((horizon,), 293.15),
            "pressure_pa": jnp.full((horizon,), 101_325.0),
        },
        "temperature": jnp.full((horizon,), 293.15),
    }


def test_bound_model_acceptance_adapter_closes_a_synthetic_holdup() -> None:
    """Adapt an explicit holdup state and close its water balance through the SDK ledger.

    The zero-inflow outlet integral must equal the tank's volume loss over one interval.
    """
    with jax.enable_x64(True):
        build = _acceptance_holdup_build(initial_volume=100.0)
        params = build.parameter_vector()
        initial = _acceptance_initial(240.0)
        actions = {"outlet": jnp.asarray([75.0])}
        exogenous = _acceptance_inputs(1)
        key = jax.random.key(73)
        state = build.initial_state(params.values, initial)
        assert float(build.sensors(state)["level"]) == pytest.approx(4.0)

        result = inventory_closure(
            build,
            params,
            initial=initial,
            actions=actions,
            exogenous=exogenous,
            key=key,
            scopes={"tank.water": ("tank.water.in", "tank.water.out")},
            thresholds={"water": 1e-6},
        )

    assert result.verdict is Verdict.PASS, result.reason
    assert result.evaluated == 1


def test_bound_model_acceptance_adapter_requires_unit_and_source_per_coordinate() -> None:
    """Require a unit and provenance on every coordinate the acceptance adapter exposes."""
    build = _acceptance_holdup_build()
    path = build.parameter_space.coordinates[0].path
    bare = ParameterSpace((ParameterCoordinate("level.t90", path, 0.0, 0.5),), build.model.default_params())

    with pytest.raises(ValueError, match="needs a unit and source"):
        replace(build, parameter_space=bare)


def test_bound_model_acceptance_adapter_requires_complete_initial_state() -> None:
    """Reject missing or extra node.field values instead of retaining initializer defaults."""
    build = _acceptance_holdup_build()
    params = build.parameter_vector()

    with pytest.raises(ValueError, match="initial state is missing"):
        build.initial_state(params.values, {"tank.volume_m3": jnp.asarray(240.0)})

    with pytest.raises(ValueError, match="initial state has unknown paths"):
        build.initial_state(
            params.values,
            {
                **_acceptance_initial(240.0),
                "tank.not_a_state_field": jnp.asarray(0.0),
            },
        )


def _advance_continuous_input(
    model: BoundModel,
    command: jax.Array,
    dt: float,
    substeps: int,
    integrator: Integrator = "rk4",
    initial_output: float = 0.0,
) -> AdvanceResult[Mapping[str, object]]:
    params = model.default_params()
    inlets, temperature = _continuous_flow_inputs(model)
    plant = model.initial_state(params, inlets)
    pump_params = params.instruments["pump"]
    assert isinstance(pump_params, RampPumpParams)
    continuous = RampLimitedPump().continuous_input(
        "actuator.outlet",
        "q_outlet",
        RampLimitedActuatorState(jnp.asarray(initial_output)),
        command,
        pump_params,
    )
    flowsheet = replace(model.flowsheet, ledgers=(_flow_ledger(),))
    result = flowsheet.advance(
        plant,
        inlets,
        {"q_outlet": command, "temperature": temperature},
        dt,
        substeps,
        flowsheet.initial_context(model.initial_modes),
        integrator=integrator,
        continuous_inputs={continuous.state_name: continuous},
    )
    return result


def test_continuous_ramp_delivers_the_ramped_interval_volume() -> None:
    """A 50-to-75 m3/h ramp over 0.25 h delivers 15.625 m3, not 18.75 m3."""
    model = _continuous_flow_model()
    inlets, _ = _continuous_flow_inputs(model)
    initial = model.initial_state(model.default_params(), inlets)

    result = _advance_continuous_input(model, jnp.asarray(75.0), 0.25, 4, initial_output=50.0)
    delivered = _tank_volume(initial) - _tank_volume(result.state)

    assert delivered == pytest.approx(15.625, abs=1e-8)
    assert result.quadratures["delivered"]["volume"] == pytest.approx(15.625, abs=1e-8)
    assert _ramp_state(result.state).current_output == pytest.approx(75.0, abs=1e-8)
    assert result.checks.location_iterations == 0


def test_acceptance_step_is_a_jax_pytree() -> None:
    """Keep acceptance transition results compatible with jit and vmap."""

    def make_step(value: jax.Array) -> Step:
        return Step(value, {"sensor": value}, {"flow": value}, {"ok": value > 0})

    values = jax.jit(jax.vmap(make_step))(jnp.asarray((1.0, 2.0)))

    assert jnp.array_equal(values.sensors["sensor"], jnp.asarray((1.0, 2.0)))
    assert jnp.array_equal(values.transfers["flow"], jnp.asarray((1.0, 2.0)))


def test_bound_model_status_exposes_accepted_ledger_quadratures() -> None:
    """Expose accepted interval transfers through the step status.

    The outlet integral must equal the volume lost by the zero-inflow holdup.
    """
    base = _continuous_flow_model()
    model = replace(base, flowsheet=replace(base.flowsheet, ledgers=(_flow_ledger(),)))
    params = model.default_params()
    inlet = _inlet(0.0)
    handle, _, initial_status = model.init(jax.random.key(61), params, inlet)
    initial_volume = _tank_volume(handle._state.plant)

    next_handle, _, status = jax.jit(model.step)(
        handle, {"outlet": jnp.asarray(75.0)}, inlet, jax.random.key(62), params
    )

    volume_change = initial_volume - _tank_volume(next_handle._state.plant)
    delivered = status.ledger_quadratures["delivered"]["volume"]
    assert status.integration_status == AdvanceStatus.SUCCESS
    assert jax.tree.structure(initial_status.ledger_quadratures) == jax.tree.structure(status.ledger_quadratures)
    assert initial_status.ledger_quadratures["delivered"]["volume"] == 0.0
    assert delivered == pytest.approx(float(volume_change), abs=1e-8)


def _leaf_signature(quadratures: Mapping[str, Mapping[str, jax.Array]]) -> list[tuple[str, tuple[int, ...], str]]:
    leaves = jax.tree_util.tree_flatten_with_path(quadratures)[0]
    return [(jax.tree_util.keystr(path), leaf.shape, str(leaf.dtype)) for path, leaf in leaves]


def test_ledger_quadratures_keep_structure_shape_and_dtype_across_init_held_and_success() -> None:
    """Automatic outlet ledgers appear with one structure at init, on a held step and on a successful step."""
    model = _continuous_flow_model()
    params = model.default_params()
    inlet = _inlet(0.0)
    handle, _, initial_status = model.init(jax.random.key(63), params, inlet)
    _, _, success = jax.jit(model.step)(handle, {"outlet": jnp.asarray(75.0)}, inlet, jax.random.key(64), params)
    _, _, held = jax.jit(model.step)(handle, {"outlet": jnp.asarray(jnp.nan)}, inlet, jax.random.key(65), params)

    assert bool(held.held_last_good)
    assert not bool(success.held_last_good)
    assert set(initial_status.ledger_quadratures) == {ledger.name for ledger in model.flowsheet.ledgers}
    assert "tank.outlet" in initial_status.ledger_quadratures
    expected = _leaf_signature(initial_status.ledger_quadratures)
    assert jax.tree.structure(success.ledger_quadratures) == jax.tree.structure(initial_status.ledger_quadratures)
    assert jax.tree.structure(held.ledger_quadratures) == jax.tree.structure(initial_status.ledger_quadratures)
    assert _leaf_signature(success.ledger_quadratures) == expected
    assert _leaf_signature(held.ledger_quadratures) == expected


def test_automatic_outlet_ledger_integrates_each_component_at_the_outlet_concentration() -> None:
    """The outlet ledger is named after its port, and at a uniform 1 kg/m3 the inert integral equals the volume integral."""
    model = _continuous_flow_model()
    params = model.default_params()
    inlet = _inlet(0.0)
    handle, _, _ = model.init(jax.random.key(66), params, inlet)

    _, _, status = jax.jit(model.step)(handle, {"outlet": jnp.asarray(75.0)}, inlet, jax.random.key(67), params)

    ledger = next(ledger for ledger in model.flowsheet.ledgers if ledger.name == "tank.outlet")
    assert ledger.units == {"volume": "m3/h", "inert": "kg/h"}
    outlet = status.ledger_quadratures["tank.outlet"]
    assert float(outlet["volume"]) > 0.0
    assert float(outlet["inert"]) == pytest.approx(float(outlet["volume"]), rel=1e-6)


def test_hand_ledger_named_like_an_automatic_outlet_raises() -> None:
    """An explicit ledger may not reuse the name of an automatic outlet ledger."""
    flowsheet = _continuous_flow_model().flowsheet

    with pytest.raises(ValueError, match="ledger names must be unique"):
        build_flowsheet(
            flowsheet.nodes,
            (),
            flowsheet.external_inlets,
            flowsheet.external_outlets,
            ledgers=(replace(_flow_ledger(), name="tank.outlet"),),
        )


def test_continuous_ramp_treats_infinite_rate_as_a_boundary_jump() -> None:
    """An infinite ramp rate jumps to command at the boundary while finite rates remain continuous."""
    pump = RampLimitedPump()
    state = RampLimitedActuatorState(jnp.asarray(3.0))
    command = jnp.asarray(8.0)
    infinite_params = RampPumpParams(jnp.asarray(0.0), jnp.asarray(10.0), jnp.asarray(jnp.inf))
    instantaneous = pump.continuous_input("actuator.pump", "q_pump", state, command, infinite_params)

    assert instantaneous.state.current_output == command
    assert jnp.isfinite(instantaneous.state.current_output)
    assert not instantaneous.initial_modes["ramping_up"]
    assert not instantaneous.initial_modes["ramping_down"]
    instantaneous_modes = {name: jnp.asarray(value) for name, value in instantaneous.initial_modes.items()}
    assert jnp.isfinite(instantaneous.derivative(instantaneous.state, command, infinite_params, instantaneous_modes).current_output)

    finite_params = RampPumpParams(jnp.asarray(0.0), jnp.asarray(10.0), jnp.asarray(2.0))
    finite = pump.continuous_input("actuator.pump", "q_pump", state, command, finite_params)

    assert finite.state.current_output == state.current_output
    assert finite.initial_modes["ramping_up"]
    finite_modes = {name: jnp.asarray(value) for name, value in finite.initial_modes.items()}
    assert finite.derivative(finite.state, command, finite_params, finite_modes).current_output == 2.0


def test_continuous_pump_turns_off_below_positive_minimum_stop() -> None:
    """A positive minimum pump is off when its boundary command is at or below stop output."""
    pump = RampLimitedPump()
    params = RampPumpParams(
        jnp.asarray(2.0), jnp.asarray(10.0), jnp.asarray(5.0), stop_output=jnp.asarray(3.0)
    )
    continuous = pump.continuous_input(
        "actuator.pump", "q_pump", RampLimitedActuatorState(jnp.asarray(5.0)), jnp.asarray(3.0), params
    )

    assert continuous.state.current_output == 0.0
    assert not continuous.initial_modes["ramping_up"]
    assert not continuous.initial_modes["ramping_down"]


def test_continuous_pump_starts_at_stop_output_before_ramping() -> None:
    """A pump starting from off jumps to its stop output before a finite ramp."""
    pump = RampLimitedPump()
    params = RampPumpParams(
        jnp.asarray(2.0), jnp.asarray(10.0), jnp.asarray(5.0), stop_output=jnp.asarray(3.0)
    )
    continuous = pump.continuous_input(
        "actuator.pump", "q_pump", RampLimitedActuatorState(jnp.asarray(0.0)), jnp.asarray(5.0), params
    )

    assert continuous.state.current_output == 3.0
    assert continuous.initial_modes["ramping_up"]


def test_continuous_pump_turns_off_when_realized_output_is_below_stop() -> None:
    """An infinite-rate command below stop output is realized as off at the boundary."""
    pump = RampLimitedPump()
    params = RampPumpParams(
        jnp.asarray(0.0), jnp.asarray(10.0), jnp.asarray(jnp.inf), stop_output=jnp.asarray(1.0)
    )
    continuous = pump.continuous_input(
        "actuator.pump", "q_pump", RampLimitedActuatorState(jnp.asarray(4.0)), jnp.asarray(0.8), params
    )

    assert continuous.state.current_output == 0.0
    assert not continuous.initial_modes["ramping_up"]
    assert not continuous.initial_modes["ramping_down"]


def test_continuous_zero_minimum_pump_ramps_down_on_zero_command() -> None:
    """A zero command keeps ramping down when zero is the stop output and minimum."""
    pump = RampLimitedPump()
    params = RampPumpParams(
        jnp.asarray(0.0), jnp.asarray(100.0), jnp.asarray(10.0), initial_output=jnp.asarray(20.0)
    )
    continuous = pump.continuous_input(
        "actuator.pump", "q_pump", RampLimitedActuatorState(jnp.asarray(20.0)), jnp.asarray(0.0), params
    )
    modes = {name: jnp.asarray(value) for name, value in continuous.initial_modes.items()}

    assert continuous.state.current_output == 20.0
    assert continuous.initial_modes["ramping_down"]
    assert continuous.derivative(continuous.state, jnp.asarray(0.0), params, modes).current_output == -10.0


def test_continuous_first_order_lag_integrates_delivered_flow() -> None:
    """RK4 integrates a first-order actuator's delivered volume against its closed form."""
    model = _continuous_flow_model(period=1.0, initial_volume=1.0)
    params = model.default_params()
    inlets, temperature = _continuous_flow_inputs(model)
    plant = model.initial_state(params, inlets)
    tau = jnp.asarray(1.0)
    continuous = ContinuousInput(
        state_name="actuator.lag",
        signal="q_outlet",
        state=jnp.asarray(0.0),
        command=jnp.asarray(1.0),
        params=tau,
        output=lambda output: output,
        derivative=lambda output, command, time_constant, _: (command - output) / time_constant,
        policy=finite_only_policy(),
    )
    result = replace(model.flowsheet, ledgers=(_flow_ledger(),)).advance(
        plant,
        inlets,
        {"q_outlet": jnp.asarray(1.0), "temperature": temperature},
        1.0,
        32,
        model.flowsheet.initial_context(model.initial_modes),
        continuous_inputs={continuous.state_name: continuous},
    )
    delivered = _tank_volume(plant) - _tank_volume(result.state)

    assert float(delivered) == pytest.approx(1.0 / jnp.e, abs=1e-5)
    assert float(result.quadratures["delivered"]["volume"]) == pytest.approx(float(delivered), abs=2e-7)


@pytest.mark.parametrize("integrator", ("rk4", "etdrk4"))
def test_continuous_input_ledger_matches_state_change(integrator: Integrator) -> None:
    """The integrated delivery ledger equals the plant inventory change for both solvers."""
    model = _continuous_flow_model(period=1.0, initial_volume=1.0)
    params = model.default_params()
    inlets, temperature = _continuous_flow_inputs(model)
    plant = model.initial_state(params, inlets)
    tau = jnp.asarray(0.5)
    continuous = ContinuousInput(
        state_name="actuator.lag",
        signal="q_outlet",
        state=jnp.asarray(0.0),
        command=jnp.asarray(1.0),
        params=tau,
        output=lambda output: output,
        derivative=lambda output, command, time_constant, _: (command - output) / time_constant,
        policy=finite_only_policy(),
    )
    result = replace(model.flowsheet, ledgers=(_flow_ledger(),)).advance(
        plant,
        inlets,
        {"q_outlet": jnp.asarray(1.0), "temperature": temperature},
        1.0,
        24,
        model.flowsheet.initial_context(model.initial_modes),
        integrator=integrator,
        continuous_inputs={continuous.state_name: continuous},
    )

    volume_change = _tank_volume(plant) - _tank_volume(result.state)
    assert jnp.isfinite(volume_change)
    assert float(result.quadratures["delivered"]["volume"]) == pytest.approx(float(volume_change), abs=2e-7)


def test_continuous_ramp_event_has_jit_vmap_stable_shape_and_gradient() -> None:
    """Scheduled ramp completion preserves jit/vmap shape and its event-time gradient."""
    model = _continuous_flow_model(period=0.5)
    inlets, temperature = _continuous_flow_inputs(model)
    plant = model.initial_state(model.default_params(), inlets)

    def run(initial_output: jax.Array, command: jax.Array) -> jax.Array:
        pump_params = model.default_params().instruments["pump"]
        assert isinstance(pump_params, RampPumpParams)
        continuous = RampLimitedPump().continuous_input(
            "actuator.outlet",
            "q_outlet",
            RampLimitedActuatorState(initial_output),
            command,
            pump_params,
        )
        result = model.flowsheet.advance(
            plant,
            inlets,
            {"q_outlet": command, "temperature": temperature},
            0.5,
            1,
            model.flowsheet.initial_context(model.initial_modes),
            continuous_inputs={continuous.state_name: continuous},
        )
        return _tank_volume(plant) - _tank_volume(result.state)

    compiled_batch = jax.jit(jax.vmap(run))
    values = compiled_batch(jnp.asarray((50.0, 40.0)), jnp.asarray((75.0, 80.0)))

    def delivery_for_command(command: jax.Array) -> jax.Array:
        return run(jnp.asarray(50.0), command)

    command_gradient = jax.grad(delivery_for_command)(jnp.asarray(75.0))

    assert values.shape == (2,)
    assert jnp.all(jnp.isfinite(values))
    assert command_gradient == pytest.approx(0.25, abs=1e-6)


def test_bound_model_is_deterministic_and_differentiable_in_params():
    """Explicit keys reproduce sensor trajectories.

    A traced actuator parameter changes level with the forward-mode derivative matching finite differences.
    """
    model = _equalization_model()
    params = model.default_params()
    key = jax.random.key(17)
    handle, _, _ = model.init(key, params, _inlet())
    action = {"outlet": jnp.asarray(100.0)}
    first = model.step(handle, action, _inlet(), key, params)
    second = model.step(handle, action, _inlet(), key, params)
    assert jnp.array_equal(first[1]["level"], second[1]["level"])

    def level_after(ramp_rate: jax.Array) -> jax.Array:
        changed = Params(
            nodes=params.nodes,
            instruments={**params.instruments, "pump": RampPumpParams(jnp.asarray(0.0), jnp.asarray(150.0), ramp_rate)},
        )
        return model.step(handle, action, _inlet(), key, changed)[1]["level"]

    gradient = jax.jacfwd(level_after)(jnp.asarray(100.0))
    epsilon = 0.1
    finite_difference = (
        level_after(jnp.asarray(100.0 + epsilon)) - level_after(jnp.asarray(100.0 - epsilon))
    ) / (2.0 * epsilon)
    assert jnp.abs(gradient) > 0.0
    assert jnp.allclose(gradient, finite_difference, rtol=5e-3, atol=5e-6)


def test_reverse_gradients_match_forward_mode_and_finite_differences_across_capacity_event():
    """A three-interval rollout crosses capacity.

    Later levels differentiate along the selected post-event path.
    """
    model = _equalization_model(initial_volume=299.0)
    defaults = model.default_params()
    key = jax.random.key(103)
    inlet = _inlet()
    actions = jnp.asarray((0.0, 150.0, 80.0))

    def loss(ramp_rate: jax.Array, sensor_time: jax.Array, action_values: jax.Array) -> jax.Array:
        pump = RampPumpParams(jnp.asarray(0.0), jnp.asarray(150.0), ramp_rate)
        level_sensor = defaults.instruments["level"]
        assert isinstance(level_sensor, LevelSensorParams)
        level_sensor = replace(level_sensor, t90=sensor_time)
        params = Params(defaults.nodes, {**defaults.instruments, "pump": pump, "level": level_sensor})
        handle, _, _ = model.init(key, params, inlet)

        def step(carry: Handle, action: jax.Array) -> tuple[Handle, jax.Array]:
            next_handle, sensors, _ = model.step(carry, {"outlet": action}, inlet, key, params)
            return next_handle, sensors["level"]

        _, levels = jax.lax.scan(step, handle, action_values)
        return levels[0] + levels[1] + levels[2]

    params = defaults
    handle, _, _ = model.init(key, params, inlet)
    first, _, first_status = model.step(handle, {"outlet": actions[0]}, inlet, key, params)
    assert first_status.integration_status == AdvanceStatus.SUCCESS
    assert first_status.transitions > 0
    assert model.inspect(first)[f"context.tank.{CAPACITY_ACTIVE}"].value == 1

    rate = jnp.asarray(400.0)
    sensor_time = jnp.asarray(0.25)
    reverse = jax.grad(loss, argnums=(0, 1, 2))(rate, sensor_time, actions)
    forward = jax.jacfwd(loss, argnums=(0, 1, 2))(rate, sensor_time, actions)
    epsilon_rate = jnp.asarray(0.5)
    finite_rate = (
        loss(rate + epsilon_rate, sensor_time, actions) - loss(rate - epsilon_rate, sensor_time, actions)
    ) / (2.0 * epsilon_rate)
    epsilon_action = jnp.asarray(0.1)
    action_delta = jnp.zeros_like(actions).at[2].set(epsilon_action)
    finite_action = (
        loss(rate, sensor_time, actions + action_delta) - loss(rate, sensor_time, actions - action_delta)
    ) / (2.0 * epsilon_action)
    epsilon_sensor = jnp.asarray(1e-3)
    finite_sensor = (
        loss(rate, sensor_time + epsilon_sensor, actions)
        - loss(rate, sensor_time - epsilon_sensor, actions)
    ) / (2.0 * epsilon_sensor)

    assert jnp.allclose(reverse[0], forward[0], rtol=1e-5, atol=1e-7)
    assert jnp.allclose(reverse[1], forward[1], rtol=1e-5, atol=1e-7)
    assert jnp.allclose(reverse[2], forward[2], rtol=1e-5, atol=1e-7)
    assert jnp.allclose(reverse[0], finite_rate, rtol=5e-3, atol=1e-6)
    assert jnp.allclose(reverse[2][2], finite_action, rtol=5e-3, atol=1e-6)
    assert jnp.allclose(reverse[1], finite_sensor, rtol=5e-3, atol=1e-6)
    assert jnp.abs(reverse[0]) > 0.0
    assert jnp.abs(reverse[2][2]) > 0.0
    assert jnp.abs(reverse[1]) > 0.0


def test_bound_model_holds_last_good_state_for_invalid_exogenous_input():
    """A non-finite external flow is replaced safely and reported while the handle is held."""
    model = _equalization_model()
    params = model.default_params()
    key = jax.random.key(23)
    handle, initial_sensors, _ = model.init(key, params, _inlet())
    failed_handle, sensors, status = model.step(handle, {"outlet": jnp.asarray(50.0)}, _inlet(jnp.nan), key, params)

    assert status.held_last_good
    assert status.integration_status == AdvanceStatus.SUCCESS
    assert not bool(status.exogenous_valid)
    assert status.sensors_valid
    assert jnp.isfinite(sensors["level"])
    assert jnp.array_equal(sensors["level"], initial_sensors["level"])
    compiled_handle, compiled_sensors, compiled_status = jax.jit(model.step)(
        handle, {"outlet": jnp.asarray(50.0)}, _inlet(jnp.nan), key, params
    )
    assert compiled_status.held_last_good
    assert not bool(compiled_status.exogenous_valid)
    assert compiled_status.sensors_valid
    assert jnp.isfinite(compiled_sensors["level"])
    assert jnp.array_equal(compiled_sensors["level"], initial_sensors["level"])
    assert model.inspect(compiled_handle)["step_count"].value == 0
    failed_count = model.inspect(failed_handle)["step_count"].value
    initial_count = model.inspect(handle)["step_count"].value
    assert isinstance(failed_count, jax.Array)
    assert isinstance(initial_count, jax.Array)
    assert jnp.array_equal(failed_count, initial_count)


def test_bound_model_holds_last_good_state_for_out_of_bounds_signal():
    """A finite signal outside its declared range is clipped for evaluation and reported as invalid."""
    model = _equalization_model()
    params = model.default_params()
    key = jax.random.key(108)
    handle, initial_sensors, _ = model.init(key, params, _inlet())
    invalid = _inlet()
    invalid["temperature"] = jnp.asarray(331.0)

    next_handle, sensors, status = model.step(
        handle, {"outlet": jnp.asarray(50.0)}, invalid, key, params
    )

    assert status.held_last_good
    assert not bool(status.exogenous_valid)
    assert status.sensors_valid
    assert jnp.array_equal(sensors["level"], initial_sensors["level"])
    assert model.inspect(next_handle)["step_count"].value == 0


def test_held_failed_capacity_step_has_finite_gradients_through_previous_state():
    """Held failures preserve the prior gradients.

    At capacity, level stays pinned while concentration remains differentiable; the x64 central difference uses a
    0.1 command step and 1% tolerance to stay above event-time roundoff after exact ramp splitting.
    """
    with jax.enable_x64(True):
        model = _equalization_model(initial_volume=299.9, initial_concentration=2.0, substeps=1)
        params = model.default_params()
        key = jax.random.key(107)
        inlet = _inlet()
        handle, _, _ = model.init(key, params, inlet)

        def previous_outputs(action: jax.Array) -> tuple[jax.Array, jax.Array]:
            previous, sensors, _ = model.step(handle, {"outlet": action}, inlet, key, params)
            tank = model.inspect(previous)["plant.tank"].value
            if not isinstance(tank, HoldupState):
                raise TypeError("inspected tank must be a HoldupState")
            concentration = tank.amount_coordinates[0] / tank.volume_m3
            return sensors["level"], concentration

        def held_outputs(action: jax.Array) -> tuple[jax.Array, jax.Array]:
            advanced, _, _ = model.step(handle, {"outlet": action}, inlet, key, params)
            held, sensors, _ = model.step(
                advanced, {"outlet": jnp.asarray(50.0)}, _inlet(jnp.nan), key, params
            )
            tank = model.inspect(held)["plant.tank"].value
            if not isinstance(tank, HoldupState):
                raise TypeError("inspected tank must be a HoldupState")
            concentration = tank.amount_coordinates[0] / tank.volume_m3
            return sensors["level"], concentration

        action = jnp.asarray(10.0, dtype=jnp.float64)
        advanced, _, _ = model.step(handle, {"outlet": action}, inlet, key, params)
        assert model.inspect(advanced)[f"context.tank.{CAPACITY_ACTIVE}"].value == 1
        tank = model.inspect(advanced)["plant.tank"].value
        assert isinstance(tank, HoldupState)
        assert jnp.isclose(tank.volume_m3, 300.0, rtol=0.0, atol=1e-8)
        _, _, failed_status = model.step(
            advanced, {"outlet": jnp.asarray(50.0)}, _inlet(jnp.nan), key, params
        )
        assert failed_status.held_last_good
        assert not bool(failed_status.exogenous_valid)
        previous_gradients = jax.jacrev(previous_outputs)(action)
        held_gradients = jax.jacrev(held_outputs)(action)
        finite_difference_step = jnp.asarray(1e-1, dtype=jnp.float64)
        concentration_plus = held_outputs(action + finite_difference_step)[1]
        concentration_minus = held_outputs(action - finite_difference_step)[1]
        concentration_finite_difference = (concentration_plus - concentration_minus) / (2.0 * finite_difference_step)

        assert all(bool(jnp.isfinite(gradient)) for gradient in held_gradients)
        assert bool(jnp.abs(held_gradients[0]) <= 1e-12)
        assert bool(
            jnp.allclose(held_gradients[1], concentration_finite_difference, rtol=1e-2, atol=1e-13)
        )
        assert all(
            bool(jnp.allclose(held, previous, rtol=1e-5, atol=1e-12))
            for held, previous in zip(held_gradients, previous_gradients, strict=True)
        )


def test_bound_model_holds_the_wet_floor_without_failing():
    """A dry tank interlocks its outlet at the wet floor and completes the control interval."""
    with jax.enable_x64(True):
        model = _equalization_model(
                initial_concentration=0.0,
                initial_volume=2.0,
                minimum_volume=0.5,
                capacity_overflow=False,
            control_period=1.0,
            substeps=1,
            pump_max=3.0,
        )
        defaults = model.default_params()
        params = Params(
            nodes=defaults.nodes,
            instruments={
                **defaults.instruments,
                "pump": RampPumpParams(jnp.asarray(0.0), jnp.asarray(3.0), jnp.asarray(100.0)),
            },
        )
        key = jax.random.key(29)
        handle, _, _ = model.init(key, params, _inlet(0.0))
        handle, sensors, status = model.step(handle, {"outlet": jnp.asarray(150.0)}, _inlet(0.0), key, params)

        assert status.integration_status == AdvanceStatus.SUCCESS
        assert not status.held_last_good
        assert jnp.isfinite(sensors["level"])
        tank = model.inspect(handle)["plant.tank"].value
        assert isinstance(tank, HoldupState)
        assert float(tank.volume_m3) == pytest.approx(0.5, abs=1e-8)
        assert model.inspect(handle)["step_count"].value == 1


def test_handle_is_opaque_and_init_checks_validity_and_sensor_range():
    """The public inspection names handle values.

    Init reports an invalid wet-level state and returns its range-limited reset reading.
    """
    model = _equalization_model(initial_volume=150.0, minimum_volume=151.0)
    params = model.default_params()
    sensor_params = params.instruments["level"]
    assert isinstance(sensor_params, LevelSensorParams)
    sensor_params = replace(sensor_params, low=jnp.asarray(3.0), high=jnp.asarray(4.0))
    params = Params(params.nodes, {**params.instruments, "level": sensor_params})
    handle, sensors, status = model.init(jax.random.key(37), params, _inlet())

    assert all(field.name.startswith("_") for field in fields(Handle))
    assert "sensor.level.reading" in model.inspect(handle)
    assert sensors["level"] == 3.0
    assert status.integration_status == AdvanceStatus.INVALID_INITIAL_STATE
    assert not status.plant_valid
    assert not status.held_last_good


def test_invalid_initial_state_reports_eagerly_and_under_jit():
    """An unreconstructable initial inventory is reported without evaluating its unsafe report."""
    model = _equalization_model(initial_volume=0.0)
    params = model.default_params()
    key = jax.random.key(38)

    eager = model.init(key, params, _inlet())
    compiled = jax.jit(model.init)(key, params, _inlet())

    assert eager[2].integration_status == AdvanceStatus.INVALID_INITIAL_STATE
    assert compiled[2].integration_status == AdvanceStatus.INVALID_INITIAL_STATE
    assert jnp.isfinite(eager[1]["level"])
    assert jnp.isfinite(compiled[1]["level"])


def test_action_shape_is_checked_before_clipping():
    """A broadcastable action with the wrong declared shape is rejected before clipping."""
    original = _equalization_model()
    scalar_action = original.specs.actions[0]
    broadcast_spec = replace(scalar_action, shape=(1,), low=(0.0,), high=(150.0,))
    model = replace(original, specs=replace(original.specs, actions=(broadcast_spec,)))
    params = model.default_params()
    handle, _, _ = model.init(jax.random.key(39), params, _inlet())

    try:
        model.step(handle, {"outlet": jnp.asarray(50.0)}, _inlet(), jax.random.key(40), params)
    except ValueError as error:
        assert "shape (1,)" in str(error)
    else:
        raise AssertionError("wrong action shape was accepted")


def test_clipped_action_is_reported_without_holding_the_step() -> None:
    """Report an out-of-range command that clips while the model step succeeds.

    The actuator should receive the clipped value and status should identify the action.
    """
    original = _equalization_model()
    action_spec = replace(original.specs.actions[0], high=10.0)
    model = replace(original, specs=replace(original.specs, actions=(action_spec,)))
    params = model.default_params()
    key = jax.random.key(141)
    handle, _, _ = model.init(key, params, _inlet())

    next_handle, _, status = model.step(handle, {"outlet": jnp.asarray(50.0)}, _inlet(), key, params)

    actuator = model.inspect(next_handle)["actuator.outlet.state"].value
    assert isinstance(actuator, RampLimitedActuatorState)
    assert actuator.current_output == 10.0
    assert not bool(status.held_last_good)
    assert bool(status.action_clipped["outlet"])


def test_bind_rejects_ambiguous_or_unresolved_routes():
    """Binding rejects undeclared routes, duplicate writers, unresolved loops, and bypass actions."""
    model = _equalization_model()
    base = model.instrumentation
    loop_params = PILevelLoopParams(
        jnp.asarray(1.0), jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(150.0),
        jnp.asarray(0), jnp.asarray(2.0),
    )

    def attempt(instrumentation: Instrumentation, specs: Interface) -> None:
        bind(
            model.flowsheet, instrumentation, specs, model.control_period, model.substeps,
            model.initial_state, model.initial_modes, model.budget,
        )

    bad_routes = replace(base, signals={"q_outlet": base.signals["q_outlet"]})
    try:
        attempt(bad_routes, model.specs)
    except ValueError as error:
        assert "exactly match routed" in str(error)
    else:
        raise AssertionError("undeclared routed signal was accepted")

    colliding_signals = {
        **base.signals,
        actuator_output_signal("outlet"): InputSignalSpec((), "m3/h"),
    }
    try:
        attempt(replace(base, signals=colliding_signals), model.specs)
    except ValueError as error:
        assert "reserved actuator output" in str(error)
    else:
        raise AssertionError("a declared signal collided with an actuator output")

    duplicate_specs = replace(
        model.specs,
        exogenous=(*model.specs.exogenous, ExogenousSpec("duplicate", "q_outlet", (), "m3/h", 0.0, 150.0)),
    )
    try:
        attempt(base, duplicate_specs)
    except ValueError as error:
        assert "only one writer" in str(error)
    else:
        raise AssertionError("duplicate signal writers were accepted")

    adapter = PILevelLoop(LoopModeCodes(remote=1, local=0))
    for sensor, actuator, setpoint_action, phrase in (
        ("missing", "outlet", None, "sensor"),
        ("level", "missing", None, "actuator"),
        ("level", "outlet", "missing", "setpoint_action"),
    ):
        loop = LoopBinding(adapter, sensor, actuator, setpoint_action, "loop", (), "m")
        with_loop = replace(base, loops={"level_loop": loop}, default_params={**base.default_params, "loop": loop_params})
        try:
            attempt(with_loop, model.specs)
        except ValueError as error:
            assert phrase in str(error)
        else:
            raise AssertionError(f"unresolved loop {phrase} was accepted")

    driven_loop = LoopBinding(adapter, "level", "outlet", None, "loop", (), "m")
    with_loop = replace(base, loops={"level_loop": driven_loop}, default_params={**base.default_params, "loop": loop_params})
    try:
        attempt(with_loop, model.specs)
    except ValueError as error:
        assert "also driven by a loop" in str(error)
    else:
        raise AssertionError("loop and action were both allowed to drive an actuator")

    signal_action = replace(
        model.specs,
        actions=(ActionSpec("direct", (), "m3/h", 0.0, 150.0, ActuatorPort("signal.q_outlet")),),
    )
    try:
        attempt(base, signal_action)
    except ValueError as error:
        assert "unknown actuator" in str(error)
    else:
        raise AssertionError("direct signal action was accepted")


def test_interval_integral_sensor_resets_per_step_and_differentiates() -> None:
    """Accepted state-dependent quadratures are zero at init and independent per interval."""
    base = _equalization_model(control_period=0.25, substeps=4, initial_volume=150.0)

    def rates(
        state: Mapping[str, object],
        evaluation: RhsEvaluation,
        inputs: Mapping[str, jax.Array],
        context: IntegrationContext,
    ) -> Mapping[str, jax.Array]:
        del evaluation, inputs, context
        tank = state["tank"]
        if not isinstance(tank, HoldupState):
            raise TypeError("tank state must be a HoldupState")
        return {"volume": tank.volume_m3}

    flowsheet = replace(base.flowsheet, ledgers=(LedgerSpec("plant", {"volume": "m3/h"}, rates),))
    binding = SensorBinding(
    PassthroughInstrument(),
    "volume_integral",
    (),
    "m3",
    IntervalIntegral("plant", "volume"),
)
    instrumentation = replace(
        base.instrumentation,
        sensors={**base.instrumentation.sensors, "volume_integral": binding},
        default_params={**base.instrumentation.default_params, "volume_integral": None},
    )
    specs = replace(
        base.specs,
        sensors=(*base.specs.sensors, SensorSpec("volume_integral", (), "m3", 0.0, 100.0, "volume_integral")),
    )
    model = bind(
        flowsheet,
        instrumentation,
        specs,
        base.control_period,
        base.substeps,
        base.initial_state,
        base.initial_modes,
        base.budget,
        base.integrator,
    )
    invalid_binding = replace(binding, measurement=IntervalIntegral("missing", "volume"))
    invalid_instrumentation = replace(
        instrumentation,
        sensors={**instrumentation.sensors, "volume_integral": invalid_binding},
    )
    with pytest.raises(ValueError, match="unknown ledger"):
        bind(
            flowsheet,
            invalid_instrumentation,
            specs,
            base.control_period,
            base.substeps,
            base.initial_state,
            base.initial_modes,
            base.budget,
            base.integrator,
        )
    params = model.default_params()
    inlet = _inlet(60.0)
    handle, sensors, _ = model.init(jax.random.key(51), params, inlet)
    assert float(sensors["volume_integral"]) == 0.0

    capture_step = jax.jit(model.step, static_argnames=("capture_substeps",))
    _, captured, captured_status = capture_step(
        handle,
        {"outlet": jnp.asarray(0.0)},
        inlet,
        jax.random.key(52),
        params,
        capture_substeps=True,
    )
    captured_integrals = captured_status.substep_sensors["volume_integral"]
    assert float(captured["volume_integral"]) == pytest.approx(39.375, abs=1e-6)
    assert captured_integrals.shape == (4,)
    assert float(jnp.sum(captured_integrals)) == pytest.approx(39.375, abs=1e-6)

    step = jax.jit(model.step)
    handle, first, status = step(handle, {"outlet": jnp.asarray(0.0)}, inlet, jax.random.key(52), params)
    assert status.integration_status == AdvanceStatus.SUCCESS
    assert float(first["volume_integral"]) == pytest.approx(39.375, abs=1e-6)
    _, second, _ = step(handle, {"outlet": jnp.asarray(0.0)}, inlet, jax.random.key(53), params)
    assert float(second["volume_integral"]) == pytest.approx(43.125, abs=1e-6)

    def interval_amount(flow: jax.Array) -> jax.Array:
        local_inlet = _inlet(flow)
        local_handle, _, _ = model.init(jax.random.key(54), params, local_inlet)
        _, result, _ = model.step(
            local_handle, {"outlet": jnp.asarray(0.0)}, local_inlet, jax.random.key(55), params
        )
        return result["volume_integral"]

    assert float(jax.grad(interval_amount)(jnp.asarray(60.0))) == pytest.approx(0.03125, abs=1e-6)

def test_sensor_noise_is_keyed_per_step_and_init():
    """Sensor noise follows explicit init and step keys.

    Identical branches match, different keys diverge, and zero-noise outputs ignore step keys.
    """
    model = _equalization_model(noise_period=0.5)
    params = model.default_params()
    level_params = params.instruments["level"]
    assert isinstance(level_params, LevelSensorParams)
    params = Params(
        params.nodes,
        {**params.instruments, "level": replace(level_params, noise_std=jnp.asarray(0.2))},
    )
    initial_key = jax.random.key(41)
    handle, _, _ = model.init(initial_key, params, _inlet())
    action = {"outlet": jnp.asarray(100.0)}
    same_a = model.step(handle, action, _inlet(), jax.random.key(1), params)[1]["level"]
    same_b = model.step(handle, action, _inlet(), jax.random.key(1), params)[1]["level"]
    different = model.step(handle, action, _inlet(), jax.random.key(2), params)[1]["level"]
    assert jnp.array_equal(same_a, same_b)
    assert not jnp.array_equal(same_a, different)

    other_init, _, _ = model.init(jax.random.key(42), params, _inlet())
    initial_a = model.step(handle, action, _inlet(), jax.random.key(3), params)[1]["level"]
    initial_b = model.step(other_init, action, _inlet(), jax.random.key(3), params)[1]["level"]
    assert not jnp.array_equal(initial_a, initial_b)

    quiet_model = _equalization_model()
    quiet_params = quiet_model.default_params()
    quiet_handle, _, _ = quiet_model.init(initial_key, quiet_params, _inlet())
    quiet_a = quiet_model.step(quiet_handle, action, _inlet(), jax.random.key(4), quiet_params)[1]["level"]
    quiet_b = quiet_model.step(quiet_handle, action, _inlet(), jax.random.key(5), quiet_params)[1]["level"]
    assert jnp.array_equal(quiet_a, quiet_b)

    sensor = LevelSensor(noise_period=0.25)
    sensor_params = LevelSensorParams(jnp.asarray(0.25), jnp.asarray(-10.0), jnp.asarray(10.0), jnp.asarray(0.2))
    sensor_state = sensor.reset(jnp.asarray(2.0), initial_key, sensor_params)
    sensor_state, boundary_reading = sensor.sample(
        sensor_state, jnp.asarray(2.0), sensor_params, 0.25, jax.random.key(6)
    )
    next_a = sensor.sample(
        sensor_state, jnp.asarray(2.0), sensor_params, 0.25, jax.random.key(2)
    )
    next_b = sensor.sample(
        sensor_state, jnp.asarray(2.0), sensor_params, 0.25, jax.random.key(999)
    )
    assert jnp.isfinite(boundary_reading)
    assert not jnp.array_equal(next_a[1], next_b[1])

    partial_sensor = LevelSensor(noise_period=0.5)
    partial_state = partial_sensor.reset(jnp.asarray(2.0), initial_key, sensor_params)
    partial_state, partial_reading = partial_sensor.sample(
        partial_state, jnp.asarray(2.0), sensor_params, 0.2, jax.random.key(8)
    )
    _, resumed_reading = partial_sensor.sample(
        partial_state, jnp.asarray(2.0), sensor_params, 0.0, jax.random.key(9)
    )
    assert jnp.array_equal(partial_reading, resumed_reading)


def test_sensor_noise_state_uses_value_dtype_under_x64():
    """Reset and sample preserve a float32 sensor carry when x64 is enabled."""
    with jax.enable_x64(True):
        params = LevelSensorParams(jnp.float32(0.25), jnp.float32(-10.0), jnp.float32(10.0), jnp.float32(0.2))
        sensor = LevelSensor(noise_period=0.25)
        state = sensor.reset(jnp.float32(2.0), jax.random.key(43), params)
        next_state, reading = sensor.sample(state, jnp.float32(2.0), params, 0.25, jax.random.key(44))

        def scan_step(current: SensorState, index: jax.Array) -> tuple[SensorState, jax.Array]:
            next_value, _ = sensor.sample(
                current, jnp.float32(2.0), params, 0.25, jax.random.fold_in(jax.random.key(45), index)
            )
            return next_value, next_value.noise_value

        scanned_state, _ = jax.lax.scan(scan_step, state, jnp.arange(2, dtype=jnp.int32))

    assert state.noise_value.dtype == jnp.float32
    assert next_state.noise_value.dtype == jnp.float32
    assert scanned_state.noise_value.dtype == jnp.float32
    assert jnp.isfinite(reading)
