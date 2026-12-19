"""T-101 authoring trial with an independent synthetic trace and SDK acceptance build."""

import math
from collections.abc import Mapping
from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from process_control.acceptance import (
    AcceptanceConfig,
    AcceptanceReport,
    AccountingInput,
    BatchedInput,
    BoundaryInput,
    ClosureInput,
    DelayInput,
    FaultCase,
    FaultInput,
    HeldoutInput,
    SensorThreshold,
    Verdict,
    run_acceptance,
)
from process_control.acceptance.bound_model import BoundModelBuild, InventorySpec, InventoryTerm, TransferRoute
from process_control.actuators.calibrated_flow import CalibratedFlowActuator
from process_control.authoring import Action, Equipment, EquipmentField, EquipmentPort, Fitted, Measurement, Plant, Transfer, convert_unit
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.conservation.transfers import liquid_transfer_ledger
from process_control.fields import PrescribedContext
from process_control.flowsheet import Port
from process_control.instrumentation import (
    ActuatorBinding,
    ActuatorPort,
    InputSignalSpec,
    Instrumentation,
    LevelSensor,
    LevelSensorParams,
    PassthroughActuator,
    SensorBinding,
)
from process_control.integration_policy import finite_only_policy
from process_control.measurements import ScaleReference, StateReference
from process_control.model import ActionSpec, Interface, Params, SensorSpec, bind
from process_control.streams import Stream
from process_control.sysid.parameter_space import ParameterCoordinate, ParameterSpace
from process_control.units.feed_source import CalibratedPumpSource
from process_control.units.holdup import HoldupParams, OrificeDraw, OrificeDrawParams, VariableHoldup, holdup_policy
from process_control.units.hydraulics import PrismaticGeometry

GENERATOR_DT_S = 0.02
SAMPLE_PERIOD_S = 2.0
GENERATOR_ROWS = 181
TANK_RADIUS_CM = 4.45 / 2.0
TANK_AREA_CM2 = math.pi * TANK_RADIUS_CM**2
ORIFICE_AREA_CM2 = math.pi * (0.48 / 2.0) ** 2
DISCHARGE_COEFFICIENT = 0.62
GRAVITY_CM_S2 = 981.0
PUMP_ML_S_PER_V = 3.3
SENSOR_CM_PER_V = 6.1
INITIAL_LEVEL_CM = 10.0
TANK_DIAMETER_M = 0.0445
ORIFICE_DIAMETER_M = 0.0048
TANK_AREA_M2 = math.pi * TANK_DIAMETER_M**2 / 4.0
INITIAL_LEVEL_M = INITIAL_LEVEL_CM / 100.0
SUBSTEPS = 100


def command(kind: str, elapsed_s: float) -> float:
    """Return the pump voltage at elapsed time for the named trace."""
    if kind == "author":
        if elapsed_s < 30.0:
            return 4.0
        if elapsed_s < 120.0:
            return 6.0
        if elapsed_s < 200.0:
            return 3.0
        if elapsed_s < 280.0:
            return 7.0
        return 2.0
    if elapsed_s < 40.0:
        return 5.0
    if elapsed_s < 100.0:
        return 2.5
    if elapsed_s < 180.0:
        return 6.5
    if elapsed_s < 260.0:
        return 4.0
    return 7.0


def _rate_cm_s(level_cm: float, voltage: float) -> float:
    level_cm = max(level_cm, 0.0)
    inflow_cm3_s = PUMP_ML_S_PER_V * voltage
    outflow_cm3_s = DISCHARGE_COEFFICIENT * ORIFICE_AREA_CM2 * math.sqrt(2.0 * GRAVITY_CM_S2 * level_cm)
    return (inflow_cm3_s - outflow_cm3_s) / TANK_AREA_CM2


def _advance_cm(level_cm: float, voltage: float, duration_s: float) -> float:
    for _ in range(round(duration_s / GENERATOR_DT_S)):
        k1 = _rate_cm_s(level_cm, voltage)
        k2 = _rate_cm_s(level_cm + GENERATOR_DT_S * k1 / 2.0, voltage)
        k3 = _rate_cm_s(level_cm + GENERATOR_DT_S * k2 / 2.0, voltage)
        k4 = _rate_cm_s(level_cm + GENERATOR_DT_S * k3, voltage)
        level_cm += GENERATOR_DT_S * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    return level_cm


def trace(kind: str) -> list[tuple[float, float, float]]:
    """Return (elapsed_s, command_V, level_cm) per boundary with held interval commands."""
    level_cm = INITIAL_LEVEL_CM
    samples: list[tuple[float, float, float]] = []
    for index in range(GENERATOR_ROWS):
        elapsed_s = index * SAMPLE_PERIOD_S
        voltage = command(kind, elapsed_s)
        samples.append((elapsed_s, voltage, level_cm))
        if index + 1 < GENERATOR_ROWS:
            level_cm = _advance_cm(level_cm, voltage, SAMPLE_PERIOD_S)
    return samples


def hidden_commands_v() -> tuple[float, ...]:
    """Pump command applied over each interval of the held-out trace."""
    return tuple(voltage for _, voltage, _ in trace("hidden")[:-1])


def hidden_levels_m() -> jax.Array:
    """Held-out LT101 levels at the 181 boundaries, converted from cm to m."""
    return jnp.asarray(tuple(level_cm / 100.0 for _, _, level_cm in trace("hidden")))


def _schema() -> ComponentSchema:
    return ComponentSchema(
        names=("water_marker",),
        particulate=(False,),
        tss_factor=(0.0,),
        bases=(ComponentBasis("g/m3", Quantity.PROXY, "water marker"),),
    )


def _build(*, sensor_scale: float = 1.0, area_scale: float = 1.0) -> BoundModelBuild:
    schema = _schema()
    pump_curve = CalibratedFlowActuator(
        names=("P101",),
        command_knots=jnp.asarray(((0.0, 7.0),)),
        flow_knots=jnp.asarray(((0.0, 0.08316),)),
        min_command=jnp.asarray((0.0,)),
        max_command=jnp.asarray((7.0,)),
        command_unit="V",
        flow_unit="m3/h",
    )
    pump = CalibratedPumpSource(
        schema, pump_curve, "P101", (0.0,), temperature_k=293.15, pressure_pa=101_325.0
    )
    tank = VariableHoldup(
        schema,
        inlets=("inlet",),
        draws=("drain",),
        draw_laws={"drain": OrificeDraw()},
        context=PrescribedContext(pressure_pa=101_325.0),
    )
    equipment = (
        Equipment("P101", pump, None, finite_only_policy(), {"command": Action("P101_V", "V")}),
        Equipment(
            "T101",
            tank,
            HoldupParams(
                v_min_m3=0.0,
                geometry=PrismaticGeometry(TANK_AREA_M2 * area_scale),
                draw_law_params={
                    "drain": OrificeDrawParams(
                        cd=Fitted(
                            DISCHARGE_COEFFICIENT,
                            bounds=(0.3, 1.0),
                            unit="dimensionless",
                            source="T-101 evaluator synthetic discharge coefficient; unknown in equipment brief",
                        ),
                        diameter_m=ORIFICE_DIAMETER_M,
                    )
                },
            ),
            holdup_policy(tank),
            {"temperature_k": Action("T101.temperature_k", "K")},
        ),
    )
    schema_ledger = liquid_transfer_ledger("pump_flow", Port("P101", "out"), schema)
    drain_ledger = liquid_transfer_ledger("tank_drain", Port("T101", "drain"), schema)
    plant = Plant(
        equipment=equipment,
        transfers=(Transfer(EquipmentPort("P101", "out"), EquipmentPort("T101", "inlet")),),
        inlets={},
        outlets={"drain": EquipmentPort("T101", "drain")},
        measurements=(Measurement("LT101", EquipmentField("T101", "volume_m3"), "m", lag_s=0.0),),
        ledgers=(schema_ledger, drain_ledger),
    )
    flowsheet = plant.compile()
    signal = "P101_V"
    instrumentation = Instrumentation(
        sensors={
            "LT101": SensorBinding(
                LevelSensor(),
                "lt101",
                (),
                "m",
                ScaleReference(StateReference("T101", ("volume_m3",)), sensor_scale / TANK_AREA_M2),
            )
        },
        actuators={
            "pump": ActuatorBinding(PassthroughActuator(), signal, "pump", (), "V"),
            "temperature": ActuatorBinding(PassthroughActuator(), "T101.temperature_k", "temperature", (), "K"),
        },
        loops={},
        signals={signal: InputSignalSpec((), "V"), "T101.temperature_k": InputSignalSpec((), "K")},
        default_params={
            "lt101": LevelSensorParams(
                t90=convert_unit(plant.measurements[0].lag_s, "s", "h"),
                low=jnp.asarray(0.0),
                high=jnp.asarray(1.0),
                noise_std=jnp.asarray(0.0),
            ),
            "pump": jnp.asarray(0.0),
            "temperature": jnp.asarray(293.15),
        },
    )
    specs = Interface(
        actions=(
            ActionSpec(signal, (), "V", 0.0, 7.0, ActuatorPort("pump")),
            ActionSpec("T101.temperature_k", (), "K", 273.15, 323.15, ActuatorPort("temperature")),
        ),
        exogenous=(),
        sensors=(SensorSpec("LT101", (), "m", 0.0, 1.0, "LT101"),),
    )

    def initial_state(params: Params, inlets: Mapping[str, Stream]) -> Mapping[str, object]:
        del params, inlets
        return {"T101": tank.initial_state(TANK_AREA_M2 * INITIAL_LEVEL_M, jnp.zeros((1,)))}

    model = bind(
        flowsheet,
        instrumentation,
        specs,
        control_period=float(convert_unit(SAMPLE_PERIOD_S, "s", "h")),
        substeps=SUBSTEPS,
        initial_state=initial_state,
        initial_modes={"T101.draw_interlock": 0},
    )
    model_params = model.default_params()
    plant_space = plant.parameter_space()
    lag_path = next(
        jax.tree_util.keystr(path)
        for path, _ in jax.tree_util.tree_leaves_with_path(model_params)
        if jax.tree_util.keystr(path).endswith(".instruments['lt101'].t90")
    )
    lag_coordinate = ParameterCoordinate(
        "T101.sensor.lag",
        lag_path,
        0.0,
        float(convert_unit(10.0, "s", "h")),
        unit="h",
        source="T-101 brief: negligible instrument lag",
    )
    space = ParameterSpace((*plant_space.coordinates, lag_coordinate), model_params)
    return BoundModelBuild(
        model,
        space,
        initial_exogenous={},
        inventory_specs={"T101.water": InventorySpec("m3", (InventoryTerm("T101.volume_m3"),))},
        transfer_routes=(
            TransferRoute("pump_flow", "volume", "T101.inflow", 1.0, "m3"),
            TransferRoute("tank_drain", "volume", "T101.outflow", -1.0, "m3"),
        ),
    )


def _initial() -> dict[str, jax.Array]:
    return {"T101.volume_m3": jnp.asarray(TANK_AREA_M2 * INITIAL_LEVEL_M), "T101.amount_coordinates": jnp.zeros((1,))}


def _faulted_results(build: BoundModelBuild, *, discharge_coefficient: float | None = None):
    config = _config(build, include_faults=False)
    if discharge_coefficient is not None:
        config = replace(
            config,
            params=type(config.params)(config.params.values.at[0].set(discharge_coefficient), config.params.coordinates),
        )
    return run_acceptance(config).results


def _config(
    build: BoundModelBuild, *, include_faults: bool = True
) -> AcceptanceConfig[Mapping[str, jax.Array]]:
    params = build.parameter_vector()
    delayed_values = params.values.at[1].set(convert_unit(2.0, "s", "h"))
    actions = {"P101_V": jnp.asarray(hidden_commands_v())}
    rows = {"LT101": hidden_levels_m()}
    actions["T101.temperature_k"] = jnp.full((len(hidden_commands_v()),), 293.15)
    exogenous = {}
    return AcceptanceConfig(
        build=build,
        params=params,
        initial=_initial(),
        actions=actions,
        exogenous=exogenous,
        key=jax.random.key(731),
        boundary=BoundaryInput(rows=rows, tolerance=1e-4),
        heldout=HeldoutInput(rows=rows, thresholds={"LT101": SensorThreshold("m", rmse=0.002, peak=0.005)}),
        batched=BatchedInput(2, 1, 15, "P101_V", 1.0, 16),
        closure=ClosureInput({"T101.water": ("T101.inflow", "T101.outflow")}, {"water": 1e-4}),
        delay=DelayInput(
            delayed=type(params)(delayed_values, params.coordinates),
            sensor_paths=(params.coordinates[1].path,),
            measurement_sensors=("LT101",),
        ),
        accounting=AccountingInput(always_changing=("LT101",)),
        faults=(
            FaultInput(
                cases=(
                    FaultCase("LT101 scale doubled", lambda: _faulted_results(_build(sensor_scale=2.0))),
                    FaultCase("tank area doubled", lambda: _faulted_results(_build(area_scale=2.0))),
                    FaultCase(
                        "orifice Cd set too low",
                        lambda: _faulted_results(_build(), discharge_coefficient=0.3),
                    ),
                )
            )
            if include_faults
            else None
        ),
    )


@pytest.fixture(scope="module")
def acceptance_report() -> AcceptanceReport:
    """Compile and score the T-101 authoring build once for the medium-tier gate tests."""
    with jax.enable_x64(True):
        return run_acceptance(_config(_build()))


def test_authoring_build_passes_configured_acceptance_gates(acceptance_report: AcceptanceReport) -> None:
    """The SDK plant passes each configured gate using the adapter and one-call runner."""
    results = {result.gate.split()[0]: result for result in acceptance_report.results}

    assert acceptance_report.verdict is Verdict.UNAVAILABLE
    assert all(results[gate].verdict is Verdict.PASS for gate in ("G1", "G2", "G3", "G4", "G6", "G8")), acceptance_report.to_markdown()
    assert results["G5"].verdict is Verdict.UNAVAILABLE
    assert "not configured: spill" in results["G5"].reason
    assert results["G7"].verdict is Verdict.PASS
    assert results["G7"].reason == "all 3 faults detected and the reference build passes"


def test_orifice_cd_is_fitted_at_the_equipment_declaration() -> None:
    """The Plant discovers T101's discharge coefficient from its nested Fitted declaration."""
    parameter = _build().parameter_vector().coordinates[0]

    assert parameter.path.endswith(".nodes['T101'].draw_law_params['drain'].cd")
    assert parameter.unit == "dimensionless"
    assert parameter.low == pytest.approx(0.3)
    assert parameter.high == pytest.approx(1.0)


def test_blocked_outlet_gains_the_pumped_volume_from_the_sdk_ledger() -> None:
    """With Cd zero, the SDK ledger and tank inventory both gain the calibrated 4 V pump volume."""
    with jax.enable_x64(True):
        build = _build()
        params = build.parameter_vector().values.at[0].set(0.0)
        state = build.initial_state(params, _initial())
        transition = build.compile(params)
        step = transition(
            state,
            {"P101_V": jnp.asarray(4.0), "T101.temperature_k": jnp.asarray(293.15)},
            {},
            jax.random.key(0),
        )
        gained = build.inventories(step.state)["T101.water"] - build.inventories(state)["T101.water"]

    assert float(step.transfers["T101.inflow"]) == pytest.approx(26.4e-6, rel=1e-9)
    assert float(gained) == pytest.approx(float(step.transfers["T101.inflow"]), rel=1e-9)


def test_held_out_trace_has_181_boundaries_two_seconds_apart() -> None:
    """The independent held-out trace has one reading per 2 s boundary and 180 commands."""
    samples = trace("hidden")

    assert len(samples) == 181
    assert [elapsed for elapsed, _, _ in samples[:3]] == [0.0, 2.0, 4.0]
    assert len(hidden_commands_v()) == 180
