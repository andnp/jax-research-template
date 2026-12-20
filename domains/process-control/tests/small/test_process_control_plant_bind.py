"""Plant.bind generates the interface and instruments from equipment declarations."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import pytest
from process_control.authoring import (
    Action,
    Equipment,
    EquipmentPort,
    Exogenous,
    Fitted,
    Inlet,
    Measurement,
    PIDLoop,
    Plant,
    Setting,
    Transfer,
)
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.controllers.pid_instrument import PIDLoopParams
from process_control.fields import Phase, PortSpec, PrescribedContext, StreamField
from process_control.flowsheet import Mixer, Port
from process_control.instrumentation import RampLimitedPump, RampPumpParams
from process_control.integration_policy import finite_only_policy
from process_control.inventory import HoldupState
from process_control.measurements import (
    ActuatorOutput,
    IntervalIntegral,
    ScaleReference,
    StateReference,
    StreamLocation,
    StreamReference,
    input_signal_reference,
)
from process_control.model import Params
from process_control.sensors.dead_time import DeadTimeParams, DeadTimeSensor
from process_control.streams import Stream
from process_control.units.feed_source import FeedSource
from process_control.units.holdup import HoldupParams, VariableHoldup, holdup_policy
from process_control.units.hydraulics import PrismaticGeometry
from process_control.units.reactive_cstr import ReactiveCSTR, ReactiveCSTRParams

AREA_M2 = 2.0
SCHEMA = ComponentSchema(("tracer",), (False,), (0.0,), (ComponentBasis("kg/m3", Quantity.SPECIES, "tracer"),))
DRAIN = Action("drain", "m3/h", 0.0, 50.0)


def _plant(level: Measurement, drain: Action | PIDLoop = DRAIN) -> Plant:
    tank = VariableHoldup(SCHEMA, inlets=("feed",), draws=("out",), context=PrescribedContext(pressure_pa=101_325.0))
    return Plant(
        (
            Equipment(
                "F", FeedSource(SCHEMA, 293.15, 101_325.0), None, finite_only_policy(),
                {"flow": Exogenous("feed_flow", "m3/h", 0.0, 100.0), "components": Setting(1.0, "kg/m3")},
            ),
            Equipment(
                "T", tank, HoldupParams(v_min_m3=0.0, geometry=PrismaticGeometry(AREA_M2)), holdup_policy(tank),
                {"q_out": drain, "temperature_k": Setting(293.15, "K")},
            ),
        ),
        (Transfer(EquipmentPort("F", "out"), EquipmentPort("T", "feed")),),
        {},
        {"out": EquipmentPort("T", "out")},
        (level, Measurement("volume", StateReference("T", None, ("volume_m3",)), "m3", observed=False)),
    )


def _level(
    low: float | None = 0.0,
    high: float | None = 10.0,
    instrument: DeadTimeSensor | None = None,
    params: DeadTimeParams | None = None,
) -> Measurement:
    depth = ScaleReference(StateReference("T", None, ("volume_m3",)), 1.0 / AREA_M2, "m")
    if instrument is None:
        return Measurement("LT", depth, "m", low, high)
    return Measurement("LT", depth, "m", low, high, instrument, params)


def _initial(params: Params, inlets: Mapping[str, Stream]) -> Mapping[str, object]:
    del params, inlets
    return {"T": HoldupState(jnp.asarray(4.0), jnp.asarray((0.0,)))}


def test_bind_declares_actions_exogenous_and_observed_measurements_in_order() -> None:
    """Public names come from the declarations; an unobserved measurement stays out of the interface."""
    model = _plant(_level()).bind((60.0, "s"), 4, _initial)

    assert [spec.name for spec in model.specs.actions] == ["drain"]
    assert [(spec.low, spec.high) for spec in model.specs.actions] == [(0.0, 50.0)]
    assert [spec.name for spec in model.specs.exogenous] == ["feed_flow"]
    assert [spec.name for spec in model.specs.sensors] == ["LT"]
    assert {"LT", "volume"} <= set(model.default_params().instruments)
    assert model.control_period == pytest.approx(1.0 / 60.0)


def test_measurement_values_convert_from_reference_unit() -> None:
    """A measurement declared in centimetres converts a metre-valued state before sampling."""
    volume = Measurement("volume_l", StateReference("T", None, ("volume_m3",)), "L", 0.0, 10_000.0)
    plant = replace(_plant(_level()), measurements=(volume,))
    model = plant.bind((60.0, "s"), 1, _initial)

    _, sensors, _ = model.init(jax.random.key(0), model.default_params(), {"feed_flow": jnp.asarray(0.0)})

    assert float(sensors["volume_l"]) == pytest.approx(4000.0)


def test_measurement_reference_with_incompatible_dimension_fails_at_bind() -> None:
    """A time-valued state reference cannot be labelled as a level measurement."""
    time_measurement = Measurement("bad", StateReference("T", "s", ("volume_m3",)), "m3", 0.0, 1000.0)
    plant = replace(_plant(_level()), measurements=(time_measurement,))

    with pytest.raises(ValueError, match="measurement 'bad' declares 'm3' but its reference uses 's'"):
        plant.bind((60.0, "s"), 1, _initial)


def test_input_signals_are_named_after_their_equipment_port() -> None:
    """Each declared port drives the signal `<equipment>.<port>`, whatever its public input is called."""
    model = _plant(_level()).bind((60.0, "s"), 4, _initial)

    assert [spec.target for spec in model.specs.exogenous] == ["F.flow"]
    assert model.flowsheet.routes["T"]["q_out"] == "T.q_out"


def test_setting_values_convert_to_the_target_input_field_unit() -> None:
    """A one-hour 1 L/min feed adds 0.06 m³ to the tank's m³/h flow input."""
    plant = _plant(_level())
    feed = replace(
        plant.equipment[0],
        inputs={"flow": Setting(1.0, "L/min"), "components": Exogenous("components", "kg/m3", 0.0, 2.0, (1,))},
    )
    plant = replace(plant, equipment=(feed, plant.equipment[1]))
    model = plant.bind((1.0, "h"), 1, _initial)
    params = model.default_params()
    exogenous = {"components": jnp.asarray((1.0,))}
    handle, _, _ = model.init(jax.random.key(0), params, exogenous)

    _, sensors, _ = model.step(handle, {"drain": jnp.asarray(0.0)}, exogenous, jax.random.key(1), params)

    assert float(sensors["LT"]) == pytest.approx((4.0 + 0.06) / AREA_M2)


def test_exogenous_values_convert_to_the_target_input_field_unit() -> None:
    """A feed schedule in L/min reaches the plant as m³/h.

    One hour at 1 L/min adds 0.06 m³ to the tank.
    """
    plant = _plant(_level())
    feed = replace(
        plant.equipment[0],
        inputs={**plant.equipment[0].inputs, "flow": Exogenous("feed_flow", "L/min", 0.0, 60.0)},
    )
    plant = replace(plant, equipment=(feed, plant.equipment[1]))
    model = plant.bind((1.0, "h"), 1, _initial)
    spec = next(spec for spec in model.specs.exogenous if spec.name == "feed_flow")
    params = model.default_params()
    exogenous = {"feed_flow": jnp.asarray(1.0)}
    handle, _, _ = model.init(jax.random.key(0), params, exogenous)

    _, sensors, _ = model.step(handle, {"drain": jnp.asarray(0.0)}, exogenous, jax.random.key(1), params)

    assert (spec.unit, spec.field_unit) == ("L/min", "m3/h")
    assert float(sensors["LT"]) == pytest.approx((4.0 + 0.06) / AREA_M2)


def test_exogenous_unit_must_match_its_input_field_dimension() -> None:
    """A mass-flow schedule cannot bind to a volume-flow field."""
    plant = _plant(_level())
    feed = replace(
        plant.equipment[0],
        inputs={**plant.equipment[0].inputs, "flow": Exogenous("feed_flow", "kg/h", 0.0, 60.0)},
    )
    plant = replace(plant, equipment=(feed, plant.equipment[1]))

    with pytest.raises(ValueError, match="input 'F.flow' declares 'kg/h' but its field expects 'm3/h'"):
        plant.bind((60.0, "s"), 1, _initial)


def test_action_bounds_and_values_convert_to_the_target_input_field_unit() -> None:
    """A drain action declared in L/min is converted to the tank's m³/h input."""
    plant = _plant(_level(), Action("drain", "L/min", 60.0, 600.0))
    model = plant.bind((60.0, "s"), 1, _initial)
    spec = model.specs.actions[0]
    params = model.default_params()
    handle, _, _ = model.init(jax.random.key(0), params, {"feed_flow": jnp.asarray(0.0)})

    _, sensors, _ = model.step(handle, {"drain": jnp.asarray(120.0)}, {"feed_flow": jnp.asarray(0.0)}, jax.random.key(1), params)

    assert (spec.unit, spec.field_unit) == ("L/min", "m3/h")
    assert (spec.low, spec.high, spec.field_low, spec.field_high) == pytest.approx((60.0, 600.0, 3.6, 36.0))
    assert float(sensors["LT"]) == pytest.approx((4.0 - 7.2 / 60.0) / AREA_M2)


def test_action_unit_must_match_its_input_field_dimension() -> None:
    """A mass flow command cannot bind to a volume flow field."""
    plant = _plant(_level(), Action("drain", "kg/h", 0.0, 10.0))

    with pytest.raises(ValueError, match="input 'T.q_out' for action 'drain' declares 'kg/h' but its field expects 'm3/h'"):
        plant.bind((60.0, "s"), 1, _initial)


def test_bound_plant_steps_with_settings_held_and_actions_clipped() -> None:
    """Feed 30 m3/h less a drain clipped to 50 m3/h for one minute lowers 4 m3 by 1/3 m3."""
    with jax.enable_x64(True):
        model = _plant(_level()).bind((60.0, "s"), 4, _initial)
        params = model.default_params()
        handle, _, _ = model.init(jax.random.key(0), params, {"feed_flow": jnp.asarray(30.0)})
        _, sensors, status = model.step(handle, {"drain": jnp.asarray(80.0)}, {"feed_flow": jnp.asarray(30.0)}, jax.random.key(1), params)

    assert bool(status.action_clipped["drain"])
    assert float(sensors["LT"]) == pytest.approx((4.0 - 20.0 / 60.0) / AREA_M2, rel=1e-12)


def test_an_action_drives_its_port_through_an_integrated_actuator() -> None:
    """A ramp-limited pump starting at rest reaches 1 m3/h one minute after a 50 m3/h command at 60 m3/h per hour."""
    pump = Action("drain", "m3/h", 0.0, 50.0, RampLimitedPump(), RampPumpParams(jnp.asarray(0.0), jnp.asarray(50.0), jnp.asarray(60.0)))
    plant = _plant(_level(), pump)
    plant = Plant(
        plant.equipment, plant.transfers, plant.inlets, plant.outlets,
        (*plant.measurements, Measurement("FT", input_signal_reference("T.q_out"), "m3/h", 0.0, 50.0)),
    )
    with jax.enable_x64(True):
        model = plant.bind((60.0, "s"), 4, _initial)
        params = model.default_params()
        handle, _, _ = model.init(jax.random.key(0), params, {"feed_flow": jnp.asarray(30.0)})
        _, sensors, _ = model.step(handle, {"drain": jnp.asarray(50.0)}, {"feed_flow": jnp.asarray(30.0)}, jax.random.key(1), params)

    assert float(sensors["FT"]) == pytest.approx(1.0, rel=1e-12)


def _level_loop(setpoint: Action | None) -> PIDLoop:
    params = PIDLoopParams(
        kp=jnp.asarray(-10.0), ki=jnp.asarray(0.0), kd=jnp.asarray(0.0), feedforward=jnp.asarray(30.0),
        output_low=jnp.asarray(0.0), output_high=jnp.asarray(50.0),
        mode=jnp.asarray(0 if setpoint is None else 1), local_setpoint=jnp.asarray(1.5),
    )
    pump = RampPumpParams(jnp.asarray(0.0), jnp.asarray(50.0), jnp.asarray(jnp.inf))
    return PIDLoop("LIC", "LT", "m3/h", params, RampLimitedPump(), pump, setpoint)


def _drain_after_one_step(loop: Action | PIDLoop, action: dict[str, jax.Array], exogenous: Mapping[str, jax.Array] = {}) -> float:
    plant = _plant(_level(), loop)
    plant = Plant(
        plant.equipment, plant.transfers, plant.inlets, plant.outlets,
        (*plant.measurements, Measurement("FT", input_signal_reference("T.q_out"), "m3/h", 0.0, 50.0)),
    )
    with jax.enable_x64(True):
        model = plant.bind((60.0, "s"), 4, _initial)
        params = model.default_params()
        boundary = {"feed_flow": jnp.asarray(30.0), **exogenous}
        handle, _, _ = model.init(jax.random.key(0), params, boundary)
        _, sensors, _ = model.step(handle, action, boundary, jax.random.key(1), params)
    return float(sensors["FT"])


def test_a_loop_drives_its_port_from_the_measured_level_toward_the_setpoint_action() -> None:
    """At 2 m against a 1 m setpoint, a reverse-acting gain of 10 m3/h per m opens the drain to 40 m3/h."""
    drain = _drain_after_one_step(_level_loop(Action("LIC_SP", "m", 0.0, 10.0)), {"LIC_SP": jnp.asarray(1.0)})

    assert drain == pytest.approx(40.0, rel=1e-12)


def test_a_loop_without_a_setpoint_action_follows_its_local_setpoint() -> None:
    """With no setpoint action the loop exposes no action and holds its 1.5 m local setpoint."""
    drain = _drain_after_one_step(_level_loop(None), {})

    assert drain == pytest.approx(35.0, rel=1e-12)


@dataclass(frozen=True)
class _OnOff:
    """Close (output 0) at or above the threshold in its parameters; otherwise open (output 1)."""

    def parameter_units(self, output_unit: str, setpoint_unit: str) -> Mapping[str, str]:
        del output_unit, setpoint_unit
        return {}

    def reset(self, key: jax.Array, params: jax.Array) -> jax.Array:
        del key, params
        return jnp.asarray(False)

    def update(
        self, state: jax.Array, measurement: jax.Array, setpoint: jax.Array, params: jax.Array, dt: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        del state, setpoint, dt
        closed = measurement >= params
        return closed, (~closed).astype(measurement.dtype)


@pytest.mark.parametrize(("close_at", "drain"), [(1.8, 0.0), (3.0, 1.0)])
def test_a_loop_can_use_any_controller(close_at: float, drain: float) -> None:
    """An on/off controller at the 2 m level closes its 1 m3/h drain only when that level reaches its threshold."""
    pump = RampPumpParams(jnp.asarray(0.0), jnp.asarray(50.0), jnp.asarray(jnp.inf))
    loop = PIDLoop("LS", "LT", "m3/h", jnp.asarray(close_at), RampLimitedPump(), pump, controller=_OnOff())

    assert _drain_after_one_step(loop, {}) == drain


@pytest.mark.parametrize(("mode", "drain"), [(0, 35.0), (1, 40.0)])
def test_a_loop_mode_parameter_follows_its_controller_unit(mode: int, drain: float) -> None:
    """A controller-owned dimensionless mode schedule selects the configured loop setpoint."""
    loop = replace(_level_loop(Action("LIC_SP", "m", 0.0, 10.0)), param_inputs={"mode": Exogenous("LIC_mode", "dimensionless", 0.0, 2.0)})

    assert _drain_after_one_step(loop, {"LIC_SP": jnp.asarray(1.0)}, {"LIC_mode": jnp.asarray(mode)}) == pytest.approx(drain, rel=1e-12)


def test_controller_parameter_schedules_convert_to_the_parameter_unit() -> None:
    """A setpoint schedule in centimeters reaches a meter-valued controller parameter."""
    loop = replace(_level_loop(None), param_inputs={"local_setpoint": Exogenous("LIC_local_setpoint", "cm", 0.0, 300.0)})

    assert _drain_after_one_step(loop, {}, {"LIC_local_setpoint": jnp.asarray(150.0)}) == pytest.approx(35.0, rel=1e-12)


def test_manual_output_schedule_converts_to_the_loop_output_unit() -> None:
    """A manual command in L/min reaches the loop actuator in m³/h."""
    loop = replace(
        _level_loop(None),
        param_inputs={
            "mode": Exogenous("LIC_mode", "dimensionless", 0.0, 2.0),
            "manual_output": Exogenous("LIC_manual", "L/min", 0.0, 600.0),
        },
    )

    drain = _drain_after_one_step(loop, {}, {"LIC_mode": jnp.asarray(2.0), "LIC_manual": jnp.asarray(120.0)})

    assert drain == pytest.approx(7.2, rel=1e-12)


def test_controller_parameter_without_unit_metadata_fails_at_bind() -> None:
    """An undeclared controller parameter unit is rejected instead of assumed."""
    loop = replace(_level_loop(None), param_inputs={"mystery": Exogenous("LIC_mystery", "dimensionless", 0.0, 1.0)})

    with pytest.raises(ValueError, match="controller for loop 'LIC' has no unit for parameter 'mystery'"):
        _plant(_level(), loop).bind((60.0, "s"), 4, _initial)


def test_a_loop_parameter_cannot_share_a_port_input_with_a_different_unit() -> None:
    """A shared external signal must have a unit compatible with both destinations."""
    mode = Exogenous("LIC_mode", "dimensionless", 0.0, 2.0)
    plant = _plant(_level(), replace(_level_loop(None), param_inputs={"mode": mode}))
    feed = plant.equipment[0]
    mixer = Equipment(feed.name, feed.unit, feed.params, feed.policy, {**feed.inputs, "flow": mode})
    plant = Plant((mixer, *plant.equipment[1:]), plant.transfers, plant.inlets, plant.outlets, plant.measurements)

    with pytest.raises(ValueError, match="exogenous input 'F.flow' has incompatible target field units"):
        plant.bind((60.0, "s"), 1, _initial)


@pytest.mark.parametrize(("initial", "drain"), [(None, 0.0), (20.0, 20.0)])
def test_an_unactuated_action_starts_at_its_initial_command_or_low(initial: float | None, drain: float) -> None:
    """Before any command, a directly driven drain starts at its given initial command, else at its 0 m3/h low."""
    action = Action("drain", "m3/h", 0.0, 50.0, params=None if initial is None else jnp.asarray(initial))
    plant = _plant(_level(), action)
    plant = Plant(
        plant.equipment, plant.transfers, plant.inlets, plant.outlets,
        (*plant.measurements, Measurement("FT", input_signal_reference("T.q_out"), "m3/h", 0.0, 50.0)),
    )
    model = plant.bind((60.0, "s"), 1, _initial)
    _, sensors, _ = model.init(jax.random.key(0), model.default_params(), {"feed_flow": jnp.asarray(30.0)})

    assert float(sensors["FT"]) == drain


@pytest.mark.parametrize(("active", "drain"), [(0.0, 0.0), (1.0, 20.0)])
def test_an_inactive_actuator_is_commanded_to_zero(active: float, drain: float) -> None:
    """A pump whose active input is below 0.5 delivers nothing whatever its 20 m3/h command."""
    pump = RampPumpParams(jnp.asarray(0.0), jnp.asarray(50.0), jnp.asarray(jnp.inf))
    on = Exogenous("drain_on", "fraction", 0.0, 1.0)
    drain_action = Action("drain", "m3/h", 0.0, 50.0, RampLimitedPump(), pump, active=on)

    assert _drain_after_one_step(drain_action, {"drain": jnp.asarray(20.0)}, {"drain_on": jnp.asarray(active)}) == drain


def test_a_loop_must_measure_a_declared_measurement() -> None:
    loop = _level_loop(None)
    plant = _plant(_level(), PIDLoop("LIC", "LT9", loop.unit, loop.params, loop.actuator, loop.actuator_params))

    with pytest.raises(ValueError, match="loop 'LIC' measures undeclared 'LT9'"):
        plant.bind((60.0, "s"), 4, _initial)


@dataclass(frozen=True)
class _HalfDelivery:
    """An interval actuator whose output reaches the port at half strength."""

    def reset(self, params: None) -> jax.Array:
        del params
        return jnp.asarray(0.0)

    def apply(self, state: jax.Array, command: jax.Array, params: None, dt: jax.Array) -> tuple[jax.Array, jax.Array]:
        del state, params, dt
        return command, command / 2.0

    def commit(self, state: jax.Array, realized: jax.Array, params: None) -> jax.Array:
        del realized, params
        return state

    def output(self, state: jax.Array) -> jax.Array:
        return state


def test_an_actuator_output_is_measured_apart_from_the_signal_it_delivers() -> None:
    """A 40 m3/h output delivered at half strength reads 40 at the actuator and 20 on the port signal."""
    plant = _plant(_level(), Action("drain", "m3/h", 0.0, 50.0, _HalfDelivery()))
    plant = Plant(
        plant.equipment, plant.transfers, plant.inlets, plant.outlets,
        (
            *plant.measurements,
            Measurement("pump", ActuatorOutput("T.q_out"), "m3/h", 0.0, 50.0),
            Measurement("delivered", input_signal_reference("T.q_out"), "m3/h", 0.0, 50.0),
        ),
    )
    with jax.enable_x64(True):
        model = plant.bind((60.0, "s"), 4, _initial)
        params = model.default_params()
        handle, _, _ = model.init(jax.random.key(0), params, {"feed_flow": jnp.asarray(30.0)})
        _, sensors, _ = model.step(handle, {"drain": jnp.asarray(40.0)}, {"feed_flow": jnp.asarray(30.0)}, jax.random.key(1), params)

    assert (float(sensors["pump"]), float(sensors["delivered"])) == (40.0, 20.0)


def test_control_period_keeps_double_precision_without_x64() -> None:
    """A one-minute period is 1/60 h exactly as a Python float, not its float32 rounding."""
    assert _plant(_level()).bind((1.0, "min"), 1, _initial).control_period == 1.0 / 60.0


def test_a_measurement_can_read_a_vector() -> None:
    """A shaped measurement reads every amount coordinate and declares its shape in the interface."""
    plant = _plant(_level())
    amounts = Measurement("amounts", StateReference("T", None, ("amount_coordinates",)), "kg", 0.0, 100.0, shape=(1,))
    plant = Plant(plant.equipment, plant.transfers, plant.inlets, plant.outlets, (*plant.measurements, amounts))
    model = plant.bind((60.0, "s"), 1, _initial)
    _, sensors, _ = model.init(jax.random.key(0), model.default_params(), {"feed_flow": jnp.asarray(0.0)})

    assert [spec.shape for spec in model.specs.sensors if spec.name == "amounts"] == [(1,)]
    assert sensors["amounts"].shape == (1,)


def test_observed_measurement_needs_bounds_to_bind() -> None:
    plant = _plant(_level(low=None, high=None))

    with pytest.raises(ValueError, match="observed measurement 'LT' needs low and high"):
        plant.bind((60.0, "s"), 4, _initial)


def test_action_needs_bounds_to_bind() -> None:
    plant = _plant(_level())
    tank = plant.equipment[1]
    unbounded = Equipment(tank.name, tank.unit, tank.params, tank.policy, {**tank.inputs, "q_out": Action("drain", "m3/h")})

    with pytest.raises(ValueError, match="action 'drain' needs low and high"):
        Plant((plant.equipment[0], unbounded), plant.transfers, plant.inlets, plant.outlets, plant.measurements).bind((60.0, "s"), 4, _initial)


def test_a_measurement_reads_an_interval_integral() -> None:
    """A drain clipped to 50 m3/h for one minute reports 50/60 m3 through the outlet's automatic ledger."""
    plant = _plant(_level())
    plant = Plant(
        plant.equipment, plant.transfers, plant.inlets, plant.outlets,
        (*plant.measurements, Measurement("drained", IntervalIntegral("T.out", "volume"), "L", 0.0, 1000.0)),
    )
    with jax.enable_x64(True):
        model = plant.bind((60.0, "s"), 4, _initial)
        params = model.default_params()
        handle, _, _ = model.init(jax.random.key(0), params, {"feed_flow": jnp.asarray(30.0)})
        _, sensors, _ = model.step(handle, {"drain": jnp.asarray(80.0)}, {"feed_flow": jnp.asarray(30.0)}, jax.random.key(1), params)

    assert float(sensors["drained"]) == pytest.approx(50.0 / 60.0 * 1000.0, rel=1e-12)


def test_component_exogenous_rejects_a_unit_not_owned_by_its_stream_schema() -> None:
    """A feed schedule in g/m3 cannot drive a stream component whose basis is kg/m3."""
    feed = FeedSource(SCHEMA, 293.15, 101_325.0)

    with pytest.raises(ValueError, match="F.components is declared in 'g/m3' but sets 'out' components in \\['kg/m3'\\]"):
        Equipment("F", feed, None, finite_only_policy(), {"components": Exogenous("feed", "g/m3", 0.0, 1.0e3)})


def test_fitted_instrument_parameters_join_the_parameter_space() -> None:
    """A measurement's Fitted instrument parameter becomes a coordinate scoped to the measurement."""
    delay = Fitted(1.0 / 60.0, bounds=(0.0, 1.0 / 30.0), unit="h", source="datasheet")
    plant = _plant(_level(instrument=DeadTimeSensor(2), params=DeadTimeParams(delay)))
    model = plant.bind((60.0, "s"), 4, _initial)
    space = plant.parameter_space()

    with pytest.raises(ValueError, match="unresolved Fitted parameters"):
        model.default_params()

    assert space.names == ("LT.delay_h",)
    params = model.default_params(allow_unfitted=True)
    assert float(space.encode(params)[0]) == pytest.approx(1.0 / 60.0)

    fixed_plant = _plant(_level(instrument=DeadTimeSensor(2), params=DeadTimeParams(0.0)))
    fixed_model = fixed_plant.bind((60.0, "s"), 4, _initial)
    assert isinstance(fixed_model.default_params(), Params)



def _stateless(params: Params, inlets: Mapping[str, Stream]) -> Mapping[str, object]:
    del params, inlets
    return {}


def _feed(equipment: str, port: str) -> Inlet:
    return Inlet(EquipmentPort(equipment, port), (0.0, 10.0), ((0.0,), (1.0,)), (273.15, 323.15), (101_325.0, 101_325.0))


def _mixers(first: Action | PIDLoop, second: Action | PIDLoop) -> Plant:
    port = PortSpec(SCHEMA, Phase.LIQUID)
    mixers = tuple(
        Equipment(name, Mixer(port, ("left", "right"), PrescribedContext(101_325.0)), None, finite_only_policy(), {"temperature_k": temperature})
        for name, temperature in (("M1", first), ("M2", second))
    )
    return Plant(
        mixers,
        (Transfer(EquipmentPort("M1", "out"), EquipmentPort("M2", "left")),),
        {"a": _feed("M1", "left"), "b": _feed("M1", "right"), "c": _feed("M2", "right")},
        {"out": EquipmentPort("M2", "out")},
    )


def test_an_action_shared_by_two_ports_is_one_action() -> None:
    """Equipment that route one declared action to their ports share its first port's signal."""
    model = _mixers(Action("ambient", "K", 273.15, 323.15), Action("ambient", "K", 273.15, 323.15)).bind((60.0, "s"), 1, _stateless)

    assert [spec.name for spec in model.specs.actions] == ["ambient"]
    assert model.flowsheet.routes["M2"]["temperature_k"] == "M1.temperature_k"


def test_a_loop_shared_by_two_ports_is_one_loop() -> None:
    """A loop routed to two ports drives both through its first port's signal and actuator."""
    params = PIDLoopParams(
        kp=jnp.asarray(1.0), ki=jnp.asarray(0.0), kd=jnp.asarray(0.0), feedforward=jnp.asarray(293.15),
        output_low=jnp.asarray(273.15), output_high=jnp.asarray(323.15), mode=jnp.asarray(0), local_setpoint=jnp.asarray(1.0),
    )
    loop = PIDLoop("TIC", "TT", "K", params, None, jnp.asarray(293.15))
    plant = _mixers(loop, loop)
    plant = Plant(
        plant.equipment, plant.transfers, plant.inlets, plant.outlets,
        (Measurement("TT", input_signal_reference("M1.temperature_k"), "K", 0.0, 400.0),),
    )
    model = plant.bind((60.0, "s"), 1, _stateless)

    instruments = set(model.default_params().instruments)
    assert "TIC" in instruments and "M1.temperature_k" in instruments and "M2.temperature_k" not in instruments
    assert model.flowsheet.routes["M2"]["temperature_k"] == "M1.temperature_k"


def test_an_exogenous_can_be_a_vector() -> None:
    """A shaped exogenous keeps its shape and elementwise bounds in the interface."""
    plant = _plant(_level())
    feed = plant.equipment[0]
    components = Exogenous("feed_components", "kg/m3", (0.0,), (5.0,), shape=(1,))
    feed = Equipment(feed.name, feed.unit, feed.params, feed.policy, {**feed.inputs, "components": components})
    model = Plant((feed, *plant.equipment[1:]), plant.transfers, plant.inlets, plant.outlets, plant.measurements).bind(
        (60.0, "s"), 1, _initial
    )

    spec = next(spec for spec in model.specs.exogenous if spec.name == "feed_components")
    assert (spec.shape, spec.low, spec.high) == ((1,), (0.0,), (5.0,))


@dataclass(frozen=True)
class _SampledTemperatureReactor(ReactiveCSTR):
    """A reactor that samples its own 300 K context temperature once per interval."""

    @property
    def sampled_input_ports(self) -> tuple[str, ...]:
        return ("temperature_k",)

    def sample(self, state: object, inlets: Mapping[str, Stream], inputs: Mapping[str, jax.Array], params: object) -> Mapping[str, jax.Array]:
        del state, inlets, inputs, params
        return {"temperature_k": jnp.asarray(300.0)}


def test_equipment_samples_its_own_inputs() -> None:
    """A port the unit samples needs no declaration and drives the plant."""
    reactor = _SampledTemperatureReactor(SCHEMA, temperature_input=False, context=PrescribedContext(101_325.0))
    outlet = Measurement("TT", StreamReference(StreamLocation.FLOWSHEET_PORT, Port("R", "out"), StreamField.TEMPERATURE), "K", 0.0, 400.0)
    plant = Plant(
        (Equipment("R", reactor, ReactiveCSTRParams(1.0), finite_only_policy()),),
        (),
        {"feed": _feed("R", "in")},
        {"out": EquipmentPort("R", "out")},
        (outlet,),
    )
    model = plant.bind((60.0, "s"), 1, lambda params, inlets: {"R": jnp.zeros((1,))})
    feed = {"flow": jnp.asarray(1.0), "components": jnp.zeros((1,)), "temperature_k": jnp.asarray(290.0), "pressure_pa": jnp.asarray(101_325.0)}
    _, sensors, _ = model.init(jax.random.key(0), model.default_params(), {"feed": feed})

    assert float(sensors["TT"]) == 300.0


@pytest.mark.parametrize("active", [Exogenous("on", "dimensionless", 0.0, 1.0), Exogenous("on", "fraction", (0.0,), (1.0,), shape=(1,))])
def test_an_active_input_must_be_a_scalar_fraction(active: Exogenous) -> None:
    with pytest.raises(ValueError, match="active input must be a scalar fraction"):
        Action("drain", "m3/h", 0.0, 50.0, active=active)
    with pytest.raises(ValueError, match="active input must be a scalar fraction"):
        PIDLoop("LIC", "LT", "m3/h", None, RampLimitedPump(), active=active)


def test_every_input_port_needs_a_declaration() -> None:
    plant = _plant(_level())
    feed = plant.equipment[0]
    unfed = Equipment(feed.name, feed.unit, feed.params, feed.policy, {"flow": feed.inputs["flow"]})

    with pytest.raises(ValueError, match=r"input F\.components has no declaration"):
        Plant((unfed, *plant.equipment[1:]), plant.transfers, plant.inlets, plant.outlets, plant.measurements).bind(
            (60.0, "s"), 1, _initial
        )


def test_vector_bounds_need_a_shape() -> None:
    with pytest.raises(ValueError, match="vector bounds but no shape"):
        Exogenous("feed_components", "kg/m3", (0.0,), (5.0,))


def test_a_shared_name_declared_differently_is_rejected() -> None:
    """Two ports naming one action must declare it identically; otherwise one declaration would be dropped."""
    plant = _mixers(Action("ambient", "K", 273.15, 323.15), Action("ambient", "K", 273.15, 300.0))

    with pytest.raises(ValueError, match="M2.temperature_k shares the signal 'M1.temperature_k' but declares it differently"):
        plant.bind((60.0, "s"), 1, _stateless)


def test_an_inlet_is_a_stream_exogenous_in_its_port_units() -> None:
    """A liquid inlet's flow is in m3/h and its components in the port's basis units."""
    model = _mixers(Action("ambient", "K", 273.15, 323.15), Action("ambient", "K", 273.15, 323.15)).bind((60.0, "s"), 1, _stateless)
    fields = model.specs.exogenous[0].fields

    assert [spec.name for spec in model.specs.exogenous] == ["a", "b", "c"]
    assert fields is not None
    assert (fields["flow"].unit, fields["components"].unit, fields["components"].shape) == ("m3/h", ("kg/m3",), (1,))


def test_an_inlet_needs_bounds_on_every_field_to_bind() -> None:
    plant = _mixers(Action("ambient", "K", 273.15, 323.15), Action("ambient", "K", 273.15, 323.15))
    unbounded = Plant(plant.equipment, plant.transfers, {**plant.inlets, "a": Inlet(EquipmentPort("M1", "left"))}, plant.outlets)

    with pytest.raises(ValueError, match="inlet 'a' needs bounds on every field to bind"):
        unbounded.bind((60.0, "s"), 1, _stateless)
