from collections.abc import Mapping
from dataclasses import fields, replace

import jax
import jax.numpy as jnp
from process_control.benchmarks.equalization_tank import EqualizationTankBenchmarkConfig, make_equalization_tank_benchmark
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.fields import Phase, PrescribedContext
from process_control.flowsheet import FlowsheetReport, Node, Port, build_flowsheet
from process_control.instrumentation import (
    ActuatorBinding,
    InputSignalSpec,
    Instrumentation,
    LevelSensor,
    LevelSensorParams,
    LoopBinding,
    PILevelLoop,
    PILevelLoopParams,
    RampLimitedPump,
    RampPumpParams,
    SensorBinding,
)
from process_control.integration import _advance_impl, _replay_accepted_path, advance_ode
from process_control.integration_records import AdvanceStatus
from process_control.inventory import HoldupState, IdentityChart
from process_control.model import ActionSpec, ExogenousSpec, FieldSpec, Handle, Interface, Params, SensorSpec, bind
from process_control.sensors.response_time import SensorState
from process_control.streams import Stream
from process_control.units.holdup import CAPACITY_ACTIVE, DRAW_INTERLOCK, HoldupParams, OverflowLaw, VariableHoldup, holdup_policy


def _equalization_model(
    interlocked: bool = True,
    initial_concentration: float = 1.0,
    initial_volume: float = 150.0,
    minimum_volume: float = 1e-3,
    capacity_overflow: bool = True,
    control_period: float = 0.25,
    substeps: int = 4,
    pump_max: float = 150.0,
    noise_period: float = 0.25,
    pump_ramp_rate: float = 100.0,
):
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
        interlocked_draws=("outlet",) if interlocked else (),
        context=PrescribedContext(pressure_pa=101_325.0),
    )
    node_params = HoldupParams(
        v_min_m3=jnp.asarray(minimum_volume),
        capacity_m3=jnp.asarray(300.0) if capacity_overflow else None,
    )
    flowsheet = build_flowsheet(
        {"tank": Node(unit, node_params, inputs={"temperature_k": "temperature"}, policy=holdup_policy(unit))},
        [],
        {"inlet": Port("tank", "inlet")},
        {
            "outlet": Port("tank", "outlet"),
            **({"overflow": Port("tank", "overflow")} if capacity_overflow else {}),
        },
    )

    def level(plant: Mapping[str, object], inlets: Mapping[str, object], inputs: Mapping[str, jax.Array], report: FlowsheetReport) -> jax.Array:
        del inlets, inputs, report
        state = plant["tank"]
        if not isinstance(state, HoldupState):
            raise TypeError("tank state must be a HoldupState")
        return state.volume_m3 / 60.0

    def inlet_flow(plant: Mapping[str, object], inlets: Mapping[str, object], inputs: Mapping[str, jax.Array], report: FlowsheetReport) -> jax.Array:
        del plant, inputs, report
        stream = inlets["inlet"]
        if not isinstance(stream, Stream):
            raise TypeError("inlet must be a Stream")
        return stream.flow

    def outlet_flow(plant: Mapping[str, object], inlets: Mapping[str, object], inputs: Mapping[str, jax.Array], report: FlowsheetReport) -> jax.Array:
        del plant, inlets, inputs
        return report.outlets["outlet"].flow

    def outlet_feedback(report: object) -> jax.Array:
        if not isinstance(report, FlowsheetReport):
            raise TypeError("flowsheet report is required")
        return report.outlets["outlet"].flow

    sensor_params = LevelSensorParams(jnp.asarray(0.25), jnp.asarray(0.0), jnp.asarray(5.0), jnp.asarray(0.0))
    flow_sensor_params = LevelSensorParams(jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(150.0), jnp.asarray(0.0))
    instrumentation = Instrumentation(
        sensors={
            "level": SensorBinding(LevelSensor(noise_period), "tank.level", "level", (), "m", level),
            "inlet_flow": SensorBinding(LevelSensor(noise_period), "inlet.flow", "inlet_sensor", (), "m3/h", inlet_flow),
            "outlet_flow": SensorBinding(LevelSensor(noise_period), "q_outlet", "outlet_sensor", (), "m3/h", outlet_flow),
        },
        actuators={
            "outlet": ActuatorBinding(
                RampLimitedPump(), "q_outlet", "pump", (), "m3/h", outlet_feedback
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
            "pump": RampPumpParams(jnp.asarray(0.0), jnp.asarray(pump_max), jnp.asarray(pump_ramp_rate)),
        },
    )
    stream_fields = {
        "flow": FieldSpec((), "m3/h", 0.0, 150.0),
        "components": FieldSpec((1,), ("kg/m3",), (0.0,), (10.0,)),
        "temperature_k": FieldSpec((), "K", 273.0, 330.0),
        "pressure_pa": FieldSpec((), "Pa", 80_000.0, 120_000.0),
    }
    specs = Interface(
        actions=(ActionSpec("outlet", (), "m3/h", 0.0, 150.0, "actuator.outlet"),),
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

    def initial_state(params: Params) -> Mapping[str, object]:
        del params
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
            **({f"tank.{DRAW_INTERLOCK}": 0} if interlocked else {}),
        },
    )


def _inlet(flow: float | jax.Array = 75.0) -> dict[str, object]:
    return {
        "inlet": {
            "flow": jnp.asarray(flow),
            "components": jnp.asarray([1.0]),
            "temperature_k": jnp.asarray(293.15),
            "pressure_pa": jnp.asarray(101_325.0),
        },
        "temperature": jnp.asarray(293.15),
    }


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
        state = model.initial_state(params)
        context = model.flowsheet.initial_context(model.initial_modes)
        primal, tape = _advance_impl(
            system, state, context, jnp.asarray(interval), substeps, model.budget, "rk4"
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
    """A non-finite inlet after capacity activation holds both level and concentration gradients."""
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

    action = jnp.asarray(10.0)
    advanced, _, _ = model.step(handle, {"outlet": action}, inlet, key, params)
    assert model.inspect(advanced)[f"context.tank.{CAPACITY_ACTIVE}"].value == 1
    _, _, failed_status = model.step(
        advanced, {"outlet": jnp.asarray(50.0)}, _inlet(jnp.nan), key, params
    )
    assert failed_status.held_last_good
    assert not bool(failed_status.exogenous_valid)
    previous_gradients = jax.jacrev(previous_outputs)(action)
    held_gradients = jax.jacrev(held_outputs)(action)

    assert all(bool(jnp.isfinite(gradient)) for gradient in held_gradients)
    assert all(bool(jnp.abs(gradient) > 0.0) for gradient in held_gradients)
    assert all(
        bool(jnp.allclose(held, previous, rtol=1e-5, atol=1e-7))
        for held, previous in zip(held_gradients, previous_gradients, strict=True)
    )


def test_bound_model_holds_the_last_good_state_at_depletion():
    """DEPLETED reports its terminal status without committing a partial control interval."""
    with jax.enable_x64(True):
        model = _equalization_model(
                interlocked=False,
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
        status = None
        sensors = None
        for _ in range(3):
            handle, sensors, status = model.step(handle, {"outlet": jnp.asarray(150.0)}, _inlet(0.0), key, params)
            if status.integration_status != 0:
                break

        assert status is not None
        assert sensors is not None
        assert status.integration_status == AdvanceStatus.DEPLETED
        assert status.held_last_good
        assert jnp.isfinite(sensors["level"])
        assert model.inspect(handle)["step_count"].value == 0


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
        actions=(ActionSpec("direct", (), "m3/h", 0.0, 150.0, "signal.q_outlet"),),
    )
    try:
        attempt(base, signal_action)
    except ValueError as error:
        assert "actuator.* or loop.*" in str(error)
    else:
        raise AssertionError("direct signal action was accepted")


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
        sensor_state, jnp.asarray(2.0), sensor_params, jnp.asarray(0.25), jax.random.key(6)
    )
    next_a = sensor.sample(
        sensor_state, jnp.asarray(2.0), sensor_params, jnp.asarray(0.25), jax.random.key(2)
    )
    next_b = sensor.sample(
        sensor_state, jnp.asarray(2.0), sensor_params, jnp.asarray(0.25), jax.random.key(999)
    )
    assert jnp.isfinite(boundary_reading)
    assert not jnp.array_equal(next_a[1], next_b[1])

    partial_sensor = LevelSensor(noise_period=0.5)
    partial_state = partial_sensor.reset(jnp.asarray(2.0), initial_key, sensor_params)
    partial_state, partial_reading = partial_sensor.sample(
        partial_state, jnp.asarray(2.0), sensor_params, jnp.asarray(0.2), jax.random.key(8)
    )
    _, resumed_reading = partial_sensor.sample(
        partial_state, jnp.asarray(2.0), sensor_params, jnp.asarray(0.0), jax.random.key(9)
    )
    assert jnp.array_equal(partial_reading, resumed_reading)


def test_sensor_noise_state_uses_value_dtype_under_x64():
    """Reset and sample preserve a float32 sensor carry when x64 is enabled."""
    with jax.enable_x64(True):
        params = LevelSensorParams(jnp.float32(0.25), jnp.float32(-10.0), jnp.float32(10.0), jnp.float32(0.2))
        sensor = LevelSensor(noise_period=0.25)
        state = sensor.reset(jnp.float32(2.0), jax.random.key(43), params)
        next_state, reading = sensor.sample(state, jnp.float32(2.0), params, jnp.float32(0.25), jax.random.key(44))

        def scan_step(current: SensorState, index: jax.Array) -> tuple[SensorState, jax.Array]:
            next_value, _ = sensor.sample(
                current, jnp.float32(2.0), params, jnp.float32(0.25), jax.random.fold_in(jax.random.key(45), index)
            )
            return next_value, next_value.noise_value

        scanned_state, _ = jax.lax.scan(scan_step, state, jnp.arange(2, dtype=jnp.int32))

    assert state.noise_value.dtype == jnp.float32
    assert next_state.noise_value.dtype == jnp.float32
    assert scanned_state.noise_value.dtype == jnp.float32
    assert jnp.isfinite(reading)


def test_equalization_fixed_trace_reports_and_bounds_sensor_differences():
    """Nominal and event-boundary traces stay within interval-timing tolerances."""
    model = _equalization_model()
    params = model.default_params()
    key = jax.random.key(31)
    handle, _, _ = model.init(key, params, _inlet())
    config = EqualizationTankBenchmarkConfig(
        dt=0.25,
        level_noise_std=0.0,
        diurnal_amplitude=0.0,
        min_flow=75.0,
        max_flow=75.0,
        demand_noise_std=0.0,
        drift_scale=0.0,
        flow_demand_coefficient=0.0,
        pump_max_ramp_rate=100.0,
    )
    reset, benchmark_step = make_equalization_tank_benchmark(config)
    benchmark_state, _ = reset(key)
    maximum = {name: 0.0 for name in ("level", "inlet_flow", "outlet_flow")}
    relative = dict(maximum)
    for command in (100.0, 35.0, 120.0, 60.0):
        action = {"outlet": jnp.asarray(command)}
        handle, sensors, _ = model.step(handle, action, _inlet(), key, params)
        benchmark_state, _, _, _, info = benchmark_step(benchmark_state, jnp.asarray([command]), key)
        reference = {
            "level": info["measured_level"],
            "inlet_flow": info["inlet_flow"],
            "outlet_flow": info["realized_outlet"],
        }
        for name, expected in reference.items():
            difference = jnp.abs(sensors[name] - expected)
            maximum[name] = max(maximum[name], float(difference))
            relative[name] = max(relative[name], float(difference / jnp.maximum(jnp.abs(expected), 1e-12)))

    tolerances = {"level": 1e-7, "inlet_flow": 1e-7, "outlet_flow": 1e-7}
    print("sensor max_abs max_rel atol")
    for name in maximum:
        print(f"{name} {maximum[name]:.9g} {relative[name]:.9g} {tolerances[name]:.1e}")
        assert maximum[name] <= tolerances[name]

    for label, flow, command, steps, pump_max in (
        ("capacity", 75.0, 0.0, 9, 150.0),
        ("minimum", 0.0, 150.0, 6, 150.0),
    ):
        with jax.enable_x64(True):
            boundary_key = jax.random.key(100 if label == "capacity" else 101)
            tank_min_level = 0.0
            tank_area = 60.0
            boundary_config = EqualizationTankBenchmarkConfig(
                dt=0.25,
                tank_min_level=tank_min_level,
                tank_area=tank_area,
                mean_flow=0.001 if label == "minimum" else 75.0,
                level_noise_std=0.0,
                diurnal_amplitude=0.0,
                min_flow=flow,
                max_flow=flow,
                pump_max_flow=pump_max,
                demand_noise_std=0.0,
                drift_scale=0.0,
                flow_demand_coefficient=0.0,
                pump_max_ramp_rate=1000.0 if label == "minimum" else 100.0,
            )
            minimum_volume = max(boundary_config.tank_min_level * boundary_config.tank_area, 1e-3)
            boundary_model = _equalization_model(
                minimum_volume=minimum_volume, pump_max=pump_max,
                substeps=16 if label == "minimum" else 4,
                pump_ramp_rate=1000.0 if label == "minimum" else 100.0,
            )
            boundary_params = boundary_model.default_params()
            bound_handle, _, _ = boundary_model.init(boundary_key, boundary_params, _inlet(flow))
            boundary_reset, boundary_step = make_equalization_tank_benchmark(boundary_config)
            reference_state, _ = boundary_reset(boundary_key)
            maxima = {name: 0.0 for name in ("level", "inlet_flow", "outlet_flow")}
            relatives = dict(maxima)
            final_status = None
            trip_count = 0
            post_trip_count = 0
            for step_index in range(steps):
                interval_command = (
                    149.999
                    if label == "minimum" and step_index < 4
                    else 150.0
                    if label == "minimum" and step_index == 4
                    else 0.0
                    if label == "minimum"
                    else command
                )
                action = {"outlet": jnp.asarray(interval_command)}
                previous_level = reference_state.tank_state.level
                drained_volume = jnp.asarray(0.0)
                bound_handle, values, final_status = boundary_model.step(
                    bound_handle, action, _inlet(flow), boundary_key, boundary_params
                )
                reference_state, _, _, _, info = boundary_step(
                    reference_state, jnp.asarray([interval_command]), boundary_key
                )
                if label == "minimum":
                    drained_volume = (previous_level - reference_state.tank_state.level) * 60.0
                    average_outlet = drained_volume / 0.25
                    assert jnp.allclose(info["realized_outlet"], average_outlet, atol=1e-7, rtol=0.0)
                else:
                    average_outlet = info["realized_outlet"]
                expected_values = {
                    "level": info["measured_level"],
                    "inlet_flow": info["inlet_flow"],
                    "outlet_flow": info["realized_outlet"],
                }
                for name, expected in expected_values.items():
                    difference = jnp.abs(values[name] - expected)
                    maxima[name] = max(maxima[name], float(difference))
                    relatives[name] = max(relatives[name], float(difference / jnp.maximum(jnp.abs(expected), 1e-12)))
                if label == "minimum":
                    bound_outlet = values["outlet_flow"]
                    if average_outlet > 1e-7 and bound_outlet == 0.0:
                        trip_count += 1
                        assert final_status.integration_status == AdvanceStatus.SUCCESS
                        assert jnp.allclose(average_outlet, drained_volume / 0.25, atol=1e-7, rtol=0.0)
                    elif trip_count:
                        post_trip_count += 1
                        assert bound_outlet == 0.0
                        assert average_outlet == 0.0
                    else:
                        assert jnp.allclose(bound_outlet, average_outlet, atol=1e-7, rtol=0.0)

            event_tolerances = {
                "level": (
                    75.0 * 0.25 / 60.0
                    if label == "capacity"
                    else minimum_volume / 60.0 + (pump_max * 1e-9 + 1e-9) / 60.0
                ),
                "inlet_flow": 1e-7,
            }
            print(f"{label} sensor max_abs max_rel atol")
            for name in ("level", "inlet_flow"):
                print(f"{name} {maxima[name]:.9g} {relatives[name]:.9g} {event_tolerances[name]:.9g}")
                assert maxima[name] <= event_tolerances[name]
            print(f"outlet_flow {maxima['outlet_flow']:.9g} {relatives['outlet_flow']:.9g} per-interval")
            if label == "capacity":
                assert maxima["outlet_flow"] <= 1e-7
            else:
                assert trip_count == 1
                assert post_trip_count >= 1
            inspection = boundary_model.inspect(bound_handle)
            tank_state = inspection["plant.tank"].value
            assert isinstance(tank_state, HoldupState)
            assert final_status is not None
            if label == "capacity":
                assert jnp.isclose(tank_state.volume_m3, 300.0, atol=1e-6)
            else:
                assert final_status.integration_status == AdvanceStatus.SUCCESS
                assert jnp.isclose(tank_state.volume_m3, minimum_volume, atol=1e-9)
                assert inspection[f"context.tank.{DRAW_INTERLOCK}"].value == 1
