"""Run acceptance gates G1, G3, G4 and G6 through the adapter on published benchmark BoundModels."""

import functools
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from process_control.acceptance.adapter import Exogenous, ParameterVector, Step
from process_control.acceptance.batched import batched_transition
from process_control.acceptance.bound_model import (
    BoundModelBuild,
    BoundModelState,
)
from process_control.acceptance.boundary import boundary_alignment
from process_control.acceptance.closure import inventory_closure
from process_control.acceptance.delay import delay_isolation
from process_control.acceptance.report import Verdict
from process_control.model import BoundModel
from process_control.streams import Stream
from process_control.sysid.parameter_space import ParameterCoordinate, ParameterSpace
from process_control.unit_registry import unit_definition
from process_control_benchmarks.anaerobic_digester.environment import make_anaerobic_digester_environment
from process_control_benchmarks.bsm1.environment import make_bsm1_environment
from process_control_benchmarks.bsm1_avn.environment import make_bsm1_avn_environment
from process_control_benchmarks.combined_np.environment import make_combined_np_environment
from process_control_benchmarks.dewatering.environment import make_dewatering_environment
from process_control_benchmarks.drinking_water_train.environment import make_drinking_water_environment
from process_control_benchmarks.equalization_tank import EqualizationTankConfig, make_equalization_environment
from process_control_benchmarks.h2s_scrubber.environment import make_h2s_scrubber_environment
from process_control_benchmarks.membrane_fouling.environment import make_membrane_fouling_environment
from process_control_benchmarks.ph_neutralization.environment import make_ph_neutralization_environment
from process_control_benchmarks.reject_water.environment import make_reject_water_environment

LAG_UNIT = "h"


@dataclass(frozen=True)
class BenchmarkCase:
    """A published benchmark, the sensor whose lag G6 perturbs, and the measurement it reports."""

    name: str
    make_model: Callable[[], BoundModel]
    lag_instrument: str
    measurement_sensor: str
    requires_x64: bool = False
    horizon: int = 3
    pinned_exogenous: Mapping[str, float] = field(default_factory=dict)


CASES = (
    BenchmarkCase("bsm1", lambda: make_bsm1_environment().model, "effluent_s_nh_analyzer", "effluent_s_nh", True),
    BenchmarkCase("bsm1_avn", lambda: make_bsm1_avn_environment().model, "s_nh4_5_sensor", "s_nh4_5", True),
    BenchmarkCase("reject_water", lambda: make_reject_water_environment().model, "nh4_analyzer", "nh4", horizon=8),
    BenchmarkCase("membrane_fouling", lambda: make_membrane_fouling_environment().model, "tmp_sensor", "tmp"),
    BenchmarkCase("anaerobic_digester", lambda: make_anaerobic_digester_environment().model, "vfa_analyzer", "vfa"),
    BenchmarkCase(
        "h2s_scrubber",
        lambda: make_h2s_scrubber_environment().model,
        "ph_sensor",
        "ph",
        # The ph_setpoint action only applies in the loop's remote mode (code 32); a mid-range mode code is local.
        pinned_exogenous={"caustic_mode": 32.0},
    ),
    BenchmarkCase("dewatering", lambda: make_dewatering_environment().model, "dryness_analyzer", "dryness"),
    BenchmarkCase("drinking_water_train", lambda: make_drinking_water_environment().model, "cl2_sensor", "cl2_residual"),
    BenchmarkCase("combined_np", lambda: make_combined_np_environment().model, "po4_analyzer", "po4"),
    BenchmarkCase("ph_neutralization", lambda: make_ph_neutralization_environment().model, "ph_1", "ph_1"),
)


def _schedule(low: object, high: object, shape: tuple[int, ...], horizon: int) -> jax.Array:
    """Midpoint of declared bounds, held constant over the horizon."""
    lower = np.broadcast_to(np.asarray(low, dtype=np.float64), shape)
    upper = np.broadcast_to(np.asarray(high, dtype=np.float64), shape)
    return jnp.broadcast_to(jnp.asarray((lower + upper) / 2.0), (horizon, *shape))


def _exogenous(model: BoundModel, horizon: int, pinned: Mapping[str, float]) -> Exogenous:
    result: dict[str, jax.Array | dict[str, jax.Array]] = {}
    for spec in model.specs.exogenous:
        if spec.fields is not None:
            result[spec.name] = {name: _schedule(item.low, item.high, item.shape, horizon) for name, item in spec.fields.items()}
        else:
            assert spec.shape is not None and spec.low is not None and spec.high is not None
            result[spec.name] = _schedule(spec.low, spec.high, spec.shape, horizon)
    for name, value in pinned.items():
        result[name] = jnp.full((horizon,), value)
    return result


def _actions(model: BoundModel, horizon: int) -> dict[str, jax.Array]:
    return {spec.name: _schedule(spec.low, spec.high, spec.shape, horizon) for spec in model.specs.actions}


def _first(value: jax.Array) -> jax.Array:
    return value[0]


def _leaf_path(path: tuple[object, ...]) -> str:
    parts = []
    for key in path:
        if isinstance(key, jax.tree_util.DictKey):
            parts.append(str(key.key))
        elif isinstance(key, jax.tree_util.GetAttrKey):
            parts.append(key.name)
        else:
            assert isinstance(key, jax.tree_util.SequenceKey)
            parts.append(str(key.idx))
    return ".".join(parts)


def _default_initial(model: BoundModel, initial_exogenous: Exogenous) -> dict[str, jax.Array]:
    """The benchmark's own default plant leaves, read back through inspection as the adapter names them."""
    handle, _, _ = model.init(jax.random.key(0), model.default_params(), initial_exogenous)
    plant = {name.removeprefix("plant."): item.value for name, item in model.inspect(handle).items() if name.startswith("plant.")}
    return {_leaf_path(path): jnp.asarray(value) for path, value in jax.tree_util.tree_flatten_with_path(plant)[0]}


def _build(case: BenchmarkCase, model: BoundModel) -> tuple[BoundModelBuild, Mapping[str, jax.Array], Exogenous]:
    exogenous = _exogenous(model, case.horizon, case.pinned_exogenous)
    initial_exogenous = {name: jax.tree.map(_first, value) for name, value in exogenous.items()}
    initial = _default_initial(model, initial_exogenous)
    params = model.default_params()
    leaves = {jax.tree_util.keystr(path): value for path, value in jax.tree_util.tree_leaves_with_path(params)}
    suffix = f"instruments['{case.lag_instrument}'].t90"
    lag_path = next(path for path in leaves if path.endswith(suffix))
    default_lag = float(leaves[lag_path])
    parameter_space = ParameterSpace((ParameterCoordinate(
        "sensor.lag",
        lag_path,
        0.0,
        default_lag + 0.5,
        unit=LAG_UNIT,
        source=f"{case.lag_instrument} response time from the benchmark configuration",
    ),), params)
    build = BoundModelBuild(
        model,
        parameter_space,
        initial_exogenous,
    )
    return build, initial, exogenous


def _rows(
    build: BoundModelBuild,
    params_values: jax.Array,
    initial: Mapping[str, jax.Array],
    actions: Mapping[str, jax.Array],
    exogenous: Exogenous,
    key: jax.Array,
) -> dict[str, jax.Array]:
    transition = build.compile(params_values)
    state = build.initial_state(params_values, initial)
    keys = jax.random.split(key, jax.tree.leaves(actions)[0].shape[0])

    def advance(
        carry: BoundModelState, inputs: tuple[Mapping[str, jax.Array], Exogenous, jax.Array]
    ) -> tuple[BoundModelState, Mapping[str, jax.Array]]:
        action, exogenous_step, step_key = inputs
        step = transition(carry, action, exogenous_step, step_key)
        return step.state, step.sensors

    _, sensors = jax.lax.scan(advance, state, (actions, exogenous, keys))
    boundary = build.sensors(state)
    return {
        name: jnp.concatenate((jnp.expand_dims(boundary[name], 0), sensors[name]))
        for name in build.sensor_units
        if name in boundary and name in sensors
    }


def _command_change(model: BoundModel, actions: Mapping[str, jax.Array]) -> tuple[str, float]:
    spec = model.specs.actions[0]
    width = float(np.max(np.asarray(spec.high)) - np.min(np.asarray(spec.low)))
    midpoint = float(np.max(np.asarray(actions[spec.name][0])))
    sign = -1.0 if midpoint + 0.1 * width > float(np.max(np.asarray(spec.high))) else 1.0
    return spec.name, sign * 0.1 * width


def _precision(test: Callable[[BenchmarkCase], None]) -> Callable[[BenchmarkCase], None]:
    """Run a gate test at the precision its benchmark declares (BSM1 needs float64)."""

    @functools.wraps(test)
    def wrapper(case: BenchmarkCase) -> None:
        with jax.enable_x64(case.requires_x64):
            test(case)

    return wrapper


@dataclass(frozen=True)
class Scenario:
    """A benchmark wired through the adapter with the schedules every gate consumes."""

    model: BoundModel
    build: BoundModelBuild
    params: ParameterVector
    initial: Mapping[str, jax.Array]
    actions: Mapping[str, jax.Array]
    exogenous: Exogenous
    key: jax.Array


def _scenario(case: BenchmarkCase) -> Scenario:
    model = case.make_model()
    build, initial, exogenous = _build(case, model)
    return Scenario(model, build, build.parameter_vector(), initial, _actions(model, case.horizon), exogenous, jax.random.key(731))


def _spill_scenario() -> Scenario:
    config = EqualizationTankConfig(level_noise_std=0.0, mean_flow=100.0, min_flow=100.0, max_flow=100.0)
    case = BenchmarkCase(
        "equalization_spill",
        lambda: make_equalization_environment(config).model,
        "level",
        "level",
        horizon=1,
    )
    scenario = _scenario(case)
    initial = dict(scenario.initial)
    volume = config.tank_area * config.tank_max_level - 0.01
    initial["tank.volume_m3"] = jnp.asarray(volume)
    initial["tank.amount_coordinates"] = jnp.asarray([volume])
    actions = {"outlet": jnp.asarray([config.pump_max_flow])}
    exogenous = _exogenous(scenario.model, 1, {})
    inlet = exogenous["inlet"]
    assert isinstance(inlet, Mapping)
    exogenous = {**exogenous, "inlet": {**inlet, "flow": jnp.asarray([config.max_flow])}}
    return Scenario(scenario.model, scenario.build, scenario.params, initial, actions, exogenous, scenario.key)


@dataclass(frozen=True)
class _TransferFaultBuild:
    build: BoundModelBuild
    key: str
    kind: str

    @property
    def sensor_units(self) -> Mapping[str, str]:
        return self.build.sensor_units

    @property
    def transfer_units(self) -> Mapping[str, str]:
        return self.build.transfer_units

    def initial_state(self, params: jax.Array, initial: Mapping[str, jax.Array]) -> BoundModelState:
        return self.build.initial_state(params, initial)

    def compile(
        self, params: jax.Array
    ) -> Callable[[BoundModelState, Mapping[str, jax.Array], Exogenous, jax.Array], Step]:
        transition = self.build.compile(params)
        route = next(route for route in self.build.transfer_routes if route.key == self.key)

        def faulty(
            state: BoundModelState,
            action: Mapping[str, jax.Array],
            exogenous: Exogenous,
            key: jax.Array,
        ) -> Step:
            step = transition(state, action, exogenous, key)
            transfers = dict(step.transfers)
            if self.kind == "reverse":
                transfers[self.key] = -transfers[self.key]
            else:
                inspected = self.build.model.inspect(step.state.handle)
                stream_value = inspected[f"stream.{route.ledger}"].value
                assert isinstance(stream_value, Stream)
                transfers[self.key] = route.sign * stream_value.flow * self.build.model.control_period
            return step._replace(transfers=transfers)

        return faulty

    def inventories(self, state: BoundModelState) -> Mapping[str, jax.Array]:
        return self.build.inventories(state)

    def sensors(self, state: BoundModelState) -> Mapping[str, jax.Array]:
        return self.build.sensors(state)


def _closure_result(
    scenario: Scenario, build: BoundModelBuild | _TransferFaultBuild, scopes: Mapping[str, tuple[str, ...]]
):
    return inventory_closure(
        build,
        scenario.params,
        initial=scenario.initial,
        actions=scenario.actions,
        exogenous=scenario.exogenous,
        key=scenario.key,
        scopes=scopes,
        thresholds=_closure_thresholds(build),
    )


def _closure_thresholds(build: BoundModelBuild | _TransferFaultBuild) -> dict[str, float]:
    base = build if isinstance(build, BoundModelBuild) else build.build
    thresholds: dict[str, float] = {}
    for scope, spec in base.inventory_specs.items():
        basis = scope.rsplit(".", 1)[-1]
        tolerance = 1e-4 / unit_definition(spec.unit).scale
        thresholds[basis] = max(thresholds.get(basis, 0.0), tolerance)
    return thresholds


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
@_precision
def test_g1_boundary_alignment_on_benchmark(case: BenchmarkCase) -> None:
    """Boundary 0 comes from the benchmark's own initial state; N+1 sensor rows must align exactly."""
    s = _scenario(case)
    rows = _rows(s.build, s.params.values, s.initial, s.actions, s.exogenous, s.key)
    result = boundary_alignment(
        s.build,
        s.params,
        initial=s.initial,
        actions=s.actions,
        exogenous=s.exogenous,
        rows=rows,
        key=s.key,
        tolerance=0.0,
    )
    assert result.verdict is Verdict.PASS, result.reason


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
@_precision
def test_g3_batched_lane_isolation_on_benchmark(case: BenchmarkCase) -> None:
    """Two lanes under vmap: changing one lane's command must not move the other lane's state or sensors."""
    s = _scenario(case)
    command, delta = _command_change(s.model, s.actions)
    result = batched_transition(
        s.build,
        s.params,
        initial=s.initial,
        actions=s.actions,
        exogenous=s.exogenous,
        key=s.key,
        lanes=2,
        changed_lane=1,
        change_index=0,
        command=command,
        delta=delta,
        first_affected=1,
    )
    assert result.verdict is Verdict.PASS, result.reason


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
@_precision
def test_g6_delay_isolation_on_benchmark(case: BenchmarkCase) -> None:
    """Shifting only the sensor lag must leave the holdup inventory unchanged; no holdup state means unavailable."""
    s = _scenario(case)
    lag = s.params.coordinates[0]
    delayed = ParameterVector(s.params.values.at[0].set(float(s.params.values[0]) + 0.2), s.params.coordinates)
    result = delay_isolation(
        s.build,
        s.params,
        delayed=delayed,
        sensor_paths=(lag.path,),
        measurement_sensors=(case.measurement_sensor,),
        initial=s.initial,
        actions=s.actions,
        exogenous=s.exogenous,
        key=s.key,
    )
    expected = Verdict.PASS if s.build.inventory_specs else Verdict.UNAVAILABLE
    assert result.verdict is expected, result.reason


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
@_precision
def test_g4_inventory_closure_uses_derived_scopes(case: BenchmarkCase) -> None:
    """Automatic holdup scopes close against accepted inlet and outlet ledgers."""
    s = _scenario(case)
    result = inventory_closure(
        s.build,
        s.params,
        initial=s.initial,
        actions=s.actions,
        exogenous=s.exogenous,
        key=s.key,
        scopes=s.build.closure_scopes,
        thresholds=_closure_thresholds(s.build),
    )
    expected = Verdict.PASS if s.build.closure_scopes else Verdict.UNAVAILABLE
    assert result.verdict is expected, result.reason


def test_g4_rejects_omitted_spill_reversed_sign_and_endpoint_rate() -> None:
    """A crossing interval detects missing spill, reversed sign and endpoint-rate transfers."""
    scenario = _spill_scenario()
    scopes = scenario.build.closure_scopes
    water_scope = "tank.water"
    spill_key = next(key for key in scopes[water_scope] if ".out.overflow" in key)
    inlet_key = next(key for key in scopes[water_scope] if ".in.inlet" in key)
    reference = _closure_result(scenario, scenario.build, scopes)
    assert reference.verdict is Verdict.PASS, reference.reason

    omitted_spill = {**scopes, water_scope: tuple(key for key in scopes[water_scope] if key != spill_key)}
    omitted_result = _closure_result(scenario, scenario.build, omitted_spill)
    assert omitted_result.verdict is Verdict.FAIL, omitted_result.reason

    reversed_result = _closure_result(scenario, _TransferFaultBuild(scenario.build, inlet_key, "reverse"), scopes)
    assert reversed_result.verdict is Verdict.FAIL, reversed_result.reason

    endpoint_result = _closure_result(scenario, _TransferFaultBuild(scenario.build, spill_key, "endpoint"), scopes)
    assert endpoint_result.verdict is Verdict.FAIL, endpoint_result.reason
