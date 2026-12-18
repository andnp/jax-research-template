"""Exercise the generic acceptance adapter against SDK benchmark flowsheets."""

from collections.abc import Callable, Mapping

import jax
import jax.numpy as jnp
import pytest
from process_control.acceptance.adapter import Exogenous
from process_control.acceptance.bound_model import (
    BoundModelBuild,
    BoundModelState,
    ExternalTransferRoute,
    InventorySpec,
    InventoryTerm,
    ParameterMetadata,
    TransferRoute,
)
from process_control.acceptance.boundary import boundary_alignment
from process_control.acceptance.closure import inventory_closure
from process_control.acceptance.delay import delay_isolation
from process_control.acceptance.report import Verdict
from process_control.sysid.parameter_space import ParameterCoordinate, ParameterSpace
from process_control_benchmarks.chlorine.config import ChlorineBenchmarkConfig
from process_control_benchmarks.chlorine.model import build_chlorine_model
from process_control_benchmarks.equalization_tank import EqualizationTankConfig, make_equalization_environment

type AcceptanceCase = tuple[BoundModelBuild, Mapping[str, jax.Array], Exogenous, Mapping[str, jax.Array]]


def _first(value: jax.Array) -> jax.Array:
    return value[0]


def _duplicate(value: jax.Array) -> jax.Array:
    return jnp.stack((value, value))


def _change_second_lane(value: jax.Array) -> jax.Array:
    return value.at[1].set(value[1] + 1.0)


def _equal_except_random_keys(first: jax.Array, second: jax.Array) -> bool:
    if jax.dtypes.issubdtype(first.dtype, jax.dtypes.prng_key):
        return True
    return bool(jnp.array_equal(first, second))


def _equalization_case() -> AcceptanceCase:
    config = EqualizationTankConfig(level_noise_std=0.0)
    model = make_equalization_environment(config).model
    exogenous = {
        "inlet": {
            "flow": jnp.full((1,), 75.0),
            "components": jnp.ones((1, 1)),
            "temperature_k": jnp.full((1,), 293.15),
            "pressure_pa": jnp.full((1,), 101_325.0),
        },
        "temperature": jnp.full((1,), 293.15),
    }
    initial_exogenous = {name: jax.tree.map(_first, value) for name, value in exogenous.items()}
    initial_volume = config.tank_area * (config.tank_min_level + config.tank_max_level) / 2.0
    initial = {
        "tank.volume_m3": jnp.asarray(initial_volume),
        "tank.amount_coordinates": jnp.asarray([initial_volume]),
    }
    params = model.default_params()
    path_values = {jax.tree_util.keystr(path): value for path, value in jax.tree_util.tree_leaves_with_path(params)}
    sensor_path = next(path for path in path_values if "level" in path and path.endswith(".t90"))
    parameter_space = ParameterSpace((ParameterCoordinate("level.t90", sensor_path, 0.0, 0.5),), params)
    ledgers = {ledger.name: ledger.units for ledger in model.flowsheet.ledgers}
    assert "outlet" in ledgers and "overflow" in ledgers
    build = BoundModelBuild(
        model,
        parameter_space,
        {sensor_path: ParameterMetadata("h", "equalization sensor specification")},
        initial_exogenous,
        {"tank.water": InventorySpec("m3", (InventoryTerm("tank.volume_m3"),))},
        (
            TransferRoute("outlet", "volume", "tank.water.out", -1.0, "m3"),
            TransferRoute("overflow", "volume", "tank.water.spill", -1.0, "m3"),
        ),
        (ExternalTransferRoute("tank.water.in", (("inlet", "flow"),), 1.0, "m3"),),
    )
    return build, initial, exogenous, {"outlet": jnp.asarray((0.0,))}


def _chlorine_case() -> AcceptanceCase:
    config = ChlorineBenchmarkConfig(
        flow_noise_std=0.0,
        residual_noise_std=0.0,
        residual_drift_std_per_sqrt_h=0.0,
        demand_noise_std=0.0,
        drift_scale=0.0,
        disturbance_specs=(),
    )
    model = build_chlorine_model(config)
    influent_spec = next(spec for spec in model.specs.exogenous if spec.name == "influent")
    assert influent_spec.fields is not None
    component_spec = influent_spec.fields["components"]
    assert isinstance(component_spec.low, tuple) and isinstance(component_spec.high, tuple)
    influent_components = jnp.asarray(component_spec.low).at[0].set(component_spec.high[0])
    exogenous = {
        "influent": {
            "flow": jnp.full((1,), 75.0),
            "components": jnp.tile(influent_components, (1, 1)),
            "temperature_k": jnp.full((1,), 293.15),
            "pressure_pa": jnp.full((1,), 101_325.0),
        }
    }
    initial_exogenous = {"influent": jax.tree.map(_first, exogenous["influent"])}
    initial = {f"segment_{index}": jnp.asarray((8.0, 0.0, 0.0, 0.0, 0.0)) for index in range(config.basin_segments)}
    params = model.default_params()
    path_values = {jax.tree_util.keystr(path): value for path, value in jax.tree_util.tree_leaves_with_path(params)}
    sensor_path = next(path for path in path_values if "residual_sensor" in path and path.endswith(".t90"))
    parameter_space = ParameterSpace((ParameterCoordinate("residual_sensor.t90", sensor_path, 0.0, 0.5),), params)
    build = BoundModelBuild(
        model,
        parameter_space,
        {sensor_path: ParameterMetadata("h", "chlorine analyzer specification")},
        initial_exogenous,
        {
            "basin.free_chlorine": InventorySpec(
                "mg/L as Cl2",
                tuple(InventoryTerm(f"segment_{index}", index=0) for index in range(config.basin_segments)),
            )
        },
        (),
    )
    return build, initial, exogenous, {"dose": jnp.asarray((0.0,))}


def _exercise_acceptance_gates(
    build: BoundModelBuild,
    initial: Mapping[str, jax.Array],
    exogenous: Exogenous,
    actions: Mapping[str, jax.Array],
    *,
    expects_closure: bool,
) -> tuple[float, float, float, str]:
    params = build.parameter_vector()
    key = jax.random.key(731)
    state = build.initial_state(params.values, initial)
    transition = build.compile(params.values)
    keys = jax.random.split(key, jax.tree.leaves(actions)[0].shape[0])

    def run(
        state: BoundModelState,
        inputs: tuple[Mapping[str, jax.Array], Exogenous, jax.Array],
    ) -> tuple[BoundModelState, Mapping[str, jax.Array]]:
        action, exogenous_step, step_key = inputs
        step = transition(state, action, exogenous_step, step_key)
        return step.state, step.sensors

    final_state, step_sensors = jax.lax.scan(
        run,
        state,
        (actions, exogenous, keys),
    )
    del final_state
    initial_sensors = build.sensors(state)
    rows = {
        name: jnp.concatenate((jnp.expand_dims(initial_sensors[name], 0), values))
        for name, values in step_sensors.items()
    }
    alignment = boundary_alignment(
        build,
        params,
        initial=initial,
        actions=actions,
        exogenous=exogenous,
        rows=rows,
        key=key,
        tolerance=0.0,
    )
    assert alignment.verdict is Verdict.PASS, alignment.reason

    batched_transition = jax.jit(jax.vmap(transition, in_axes=(0, 0, 0, 0)))
    state_lanes = jax.tree.map(_duplicate, state)
    action_lanes = jax.tree.map(_duplicate, jax.tree.map(_first, actions))
    exogenous_first = jax.tree.map(_first, exogenous)
    exogenous_lanes = jax.tree.map(_duplicate, exogenous_first)
    lane_actions = jax.tree.map(_change_second_lane, action_lanes)
    lane_keys = jax.random.split(key, 2)
    lane_results = batched_transition(state_lanes, lane_actions, exogenous_lanes, lane_keys)
    baseline = batched_transition(state_lanes, action_lanes, exogenous_lanes, lane_keys)
    first_lane = jax.tree.map(_first, lane_results.state)
    baseline_first_lane = jax.tree.map(_first, baseline.state)
    assert all(
        _equal_except_random_keys(a, b)
        for a, b in zip(jax.tree.leaves(first_lane), jax.tree.leaves(baseline_first_lane), strict=True)
    )
    assert any(
        bool(jnp.any(values[1] != unchanged[1]))
        for values, unchanged in zip(jax.tree.leaves(lane_results.sensors), jax.tree.leaves(baseline.sensors), strict=True)
    )

    current = float(params.values[0])
    shifted = current + 0.2 if current + 0.2 <= params.coordinates[0].high else current - 0.2
    delayed_values = params.values.at[0].set(shifted)
    delayed = type(params)(delayed_values, params.coordinates)
    delay = delay_isolation(
        build,
        params,
        delayed=delayed,
        sensor_paths=(params.coordinates[0].path,),
        measurement_sensors=(next(iter(build.sensor_units)),),
        initial=initial,
        actions=actions,
        exogenous=exogenous,
        key=key,
    )
    assert delay.verdict is Verdict.PASS, delay.reason

    closure = inventory_closure(
        build,
        params,
        initial=initial,
        actions=actions,
        exogenous=exogenous,
        key=key,
        scopes={"tank.water": ("tank.water.in", "tank.water.out", "tank.water.spill")}
        if expects_closure
        else {"basin.free_chlorine": ("basin.influent",)},
        thresholds={"water": 1e-5, "free_chlorine": 1e-3},
    )
    if expects_closure:
        assert closure.verdict is Verdict.PASS, closure.reason
    else:
        assert closure.verdict is Verdict.UNAVAILABLE
        assert "no transfers" in closure.reason
    return alignment.worst_case or 0.0, delay.worst_case or 0.0, closure.worst_case or 0.0, closure.reason


@pytest.mark.parametrize("case", (_equalization_case, _chlorine_case), ids=("equalization", "chlorine"))
def test_bound_model_acceptance_gates_on_benchmarks(case: Callable[[], AcceptanceCase]) -> None:
    """Run boundary, batched transition, inventory closure, and delay isolation on SDK benchmarks."""
    result = _exercise_acceptance_gates(*case(), expects_closure=case is _equalization_case)
    assert all(jnp.isfinite(value) for value in result[:3])
