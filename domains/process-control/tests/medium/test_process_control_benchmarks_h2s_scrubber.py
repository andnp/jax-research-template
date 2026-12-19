from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import pytest
from process_control.chemistry.stocks import CL2_MOLAR_MASS_G_PER_MOL, NAOH_MOLAR_MASS_G_PER_MOL
from process_control.conservation.continuity import inventory_residual
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.integration_records import AdvanceStatus
from process_control.model import BoundModel, Handle, Params, StepStatus
from process_control.units.contract import unit_outlets
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA
from process_control.units.h2s_scrubber.plant import BLEACH_PUMP_FLOW_RATES, STEP_COLUMN, ScrubberPlantState
from process_control.units.h2s_scrubber.sump import sump_concentrations
from process_control_benchmarks.environment import EnvParams
from process_control_benchmarks.h2s_scrubber.config import (
    ARC0879C_OBJECTIVE,
    DEPLOYMENT_OBJECTIVE,
    HISTORICAL_OBJECTIVE,
    H2SScrubberConfig,
)
from process_control_benchmarks.h2s_scrubber.environment import (
    H2SScrubberEnvironment,
    _reward,
    make_h2s_scrubber_environment,
)
from process_control_benchmarks.h2s_scrubber.scenario import advance_scenario, initial_exogenous


class CompiledScrubber(NamedTuple):
    config: H2SScrubberConfig
    environment: H2SScrubberEnvironment
    params: EnvParams[Params, None]
    step: Callable[
        [Handle, Mapping[str, jax.Array], Mapping[str, object], jax.Array, Params],
        tuple[Handle, dict[str, jax.Array], StepStatus],
    ]


class BelowCrestStep(NamedTuple):
    config: H2SScrubberConfig
    initial_handle: Handle
    final_handle: Handle
    initial_sensors: dict[str, jax.Array]
    final_sensors: dict[str, jax.Array]
    model: BoundModel


def _sump_amounts(step: BelowCrestStep, handle: Handle) -> dict[str, jax.Array]:
    """Return each scrubber sump component inventory in mol."""
    inspected = step.model.inspect(handle)["plant.scrubber"].value
    assert isinstance(inspected, ScrubberPlantState)
    amounts = sump_concentrations(inspected.sump, step.config.sulfate_fraction) * inspected.sump.volume_m3
    return dict(zip(LIQUID_SCHEMA.names, amounts, strict=True))


def test_scrubber_rates_use_resolved_recirculation_and_overflow_streams() -> None:
    """Scrubber energy and sump balances consume the evaluated outlet streams."""
    config = H2SScrubberConfig()
    model = make_h2s_scrubber_environment(config).model
    params = model.default_params()
    exogenous = initial_exogenous(config)
    handle, _, status = model.init(jax.random.key(7), params, exogenous)
    assert status.integration_status == AdvanceStatus.SUCCESS
    state = model.inspect(handle)["plant.scrubber"].value
    node = model.flowsheet.nodes["scrubber"]
    inputs = {name: jnp.asarray(0.0) for name in node.unit.input_ports}
    inputs[BLEACH_PUMP_FLOW_RATES] = jnp.zeros((1,))
    inputs[STEP_COLUMN] = jnp.zeros((len(LIQUID_SCHEMA.names) + 6,))
    outlets = unit_outlets(node.unit, state, {}, inputs, node.params)
    altered = dict(outlets)
    altered["recirculation"] = replace(outlets["recirculation"], flow=outlets["recirculation"].flow + 2.0)
    altered["overflow"] = replace(outlets["overflow"], flow=outlets["overflow"].flow + 0.01)

    baseline = node.unit.derivatives(state, {}, inputs, node.params, outlets)
    updated = node.unit.derivatives(state, {}, inputs, node.params, altered)

    assert jnp.allclose(updated.sump.volume_m3 - baseline.sump.volume_m3, -0.01)
    assert jnp.allclose(
        updated.energy_kwh - baseline.energy_kwh,
        2.0 * node.params.energy_kwh_per_m3,
    )


@pytest.fixture(scope="module")
def compiled_scrubber() -> CompiledScrubber:
    """Build one environment and compiled bound step for H2S interaction tests."""
    base = H2SScrubberConfig(loop_modes=LoopModeCodes(remote=32, local=16, manual=(8, 4, 2, 0)))
    config = replace(base, bleach=replace(base.bleach, stop_rpm=1.0))
    environment = make_h2s_scrubber_environment(config)
    params = environment.default_params()
    return CompiledScrubber(config, environment, params, jax.jit(environment.model.step))


def test_bound_scrubber_integrates_cost_accumulators_under_jit(compiled_scrubber: CompiledScrubber):
    """A compiled five-minute plant step advances the identified scrubber.

    Reported chemical, water, and energy totals must increase during the advance.
    """
    config = compiled_scrubber.config
    model = compiled_scrubber.environment.model
    params = compiled_scrubber.params.model_params
    exogenous = initial_exogenous(config) | {
        "bleach_mode": jnp.asarray(config.loop_modes.manual[0]),
        "bleach_manual_output": jnp.asarray(5.0),
    }
    key = jax.random.key(41)
    handle, _, initial_status = model.init(key, params, exogenous)
    assert initial_status.integration_status == AdvanceStatus.SUCCESS
    _, sensors, status = compiled_scrubber.step(
        handle,
        {
            "ph_setpoint": jnp.asarray(config.caustic.setpoint.default),
            "orp_setpoint": jnp.asarray(config.bleach.setpoint.default),
            "makeup_setpoint": jnp.asarray(config.makeup.setpoint.default),
        },
        exogenous,
        jax.random.fold_in(key, 1),
        params,
    )

    assert status.integration_status == AdvanceStatus.SUCCESS
    assert jnp.isfinite(sensors["outlet_h2s"])
    assert sensors["caustic_volume_total"] > 0.0
    assert sensors["bleach_volume_total"] > 0.0
    assert sensors["makeup_volume_total"] > 0.0
    assert sensors["energy_total"] > 0.0

    stopped_exogenous = exogenous | {"bleach_manual_output": jnp.asarray(0.8)}
    handle, stopped_sensors, _ = compiled_scrubber.step(
        handle,
        {
            "ph_setpoint": jnp.asarray(config.caustic.setpoint.default),
            "orp_setpoint": jnp.asarray(config.bleach.setpoint.default),
            "makeup_setpoint": jnp.asarray(config.makeup.setpoint.default),
        },
        stopped_exogenous,
        jax.random.fold_in(key, 2),
        params,
    )
    assert stopped_sensors["bleach_pump"] == 0.0
    assert stopped_sensors["bleach_flow"] == 0.0

    _, environment_state = compiled_scrubber.environment.reset(jax.random.fold_in(key, 3), compiled_scrubber.params)
    _, inactive_exogenous = advance_scenario(
        config,
        environment_state.scenario_state.scenario,
        jax.random.fold_in(key, 4),
    )
    inactive_exogenous["bleach_active"] = jnp.asarray(0.0)
    _, inactive_sensors, inactive_status = compiled_scrubber.step(
        environment_state.handle,
        {
            "ph_setpoint": jnp.asarray(config.caustic.setpoint.default),
            "orp_setpoint": jnp.asarray(config.bleach.setpoint.default),
            "makeup_setpoint": jnp.asarray(config.makeup.setpoint.default),
        },
        inactive_exogenous,
        jax.random.fold_in(key, 5),
        params,
    )
    assert inactive_status.integration_status == AdvanceStatus.SUCCESS
    assert inactive_sensors["bleach_pump"] == 0.0
    assert inactive_sensors["bleach_flow"] == 0.0


@pytest.fixture(scope="module")
def below_crest_step() -> BelowCrestStep:
    """Advance a low-level scrubber interval without overflow."""
    base = H2SScrubberConfig(loop_modes=LoopModeCodes(remote=32, local=16, manual=(8, 4, 2, 0)))
    config = replace(
        base,
        sump=replace(base.sump, nominal_level_m=0.4),
        liquid=replace(base.liquid, gas_humidity_gain_g_per_m3=2.0, sulfide_retained_fraction=0.25),
        makeup_alkalinity_mol_per_m3=2.0,
    )
    model = make_h2s_scrubber_environment(config).model
    params = model.default_params()
    exogenous = initial_exogenous(config) | {
        "bleach_mode": jnp.asarray(config.loop_modes.manual[0]),
        "bleach_manual_output": jnp.asarray(5.0),
    }
    key = jax.random.key(141)
    initial_handle, initial_sensors, initial_status = model.init(key, params, exogenous)
    action = {
        "ph_setpoint": jnp.asarray(config.caustic.setpoint.default),
        "orp_setpoint": jnp.asarray(config.bleach.setpoint.default),
        "makeup_setpoint": jnp.asarray(config.makeup.setpoint.default),
    }
    final_handle, final_sensors, status = model.step(
        initial_handle, action, exogenous, jax.random.fold_in(key, 1), params
    )
    assert initial_status.integration_status == AdvanceStatus.SUCCESS
    assert status.integration_status == AdvanceStatus.SUCCESS
    assert not status.held_last_good
    assert initial_sensors["level"] < config.sump.overflow_crest_m
    assert final_sensors["level"] < config.sump.overflow_crest_m
    return BelowCrestStep(config, initial_handle, final_handle, initial_sensors, final_sensors, model)


def test_h2s_sump_volume_matches_liquid_fluxes(below_crest_step: BelowCrestStep) -> None:
    """A closed sump's volume change matches dosing, makeup, and evaporation.

    The level sensors provide a public volume measurement while the overflow
    crest keeps this interval free of an unmeasured discharge.
    """
    config = below_crest_step.config
    initial_sensors = below_crest_step.initial_sensors
    sensors = below_crest_step.final_sensors
    initial_volume_m3 = config.sump.geometry.volume_m3(initial_sensors["level"])
    final_volume_m3 = config.sump.geometry.volume_m3(sensors["level"])

    input_volume_m3 = (
        sensors["caustic_volume_total"]
        + sensors["bleach_volume_total"]
        + sensors["makeup_volume_total"]
    ) / 1000.0
    evaporation_m3 = sensors["gas_flow"] * config.liquid.gas_humidity_gain_g_per_m3 * config.dt / 1_000_000.0
    assert input_volume_m3 > 0.0
    assert evaporation_m3 > 0.0
    assert jnp.allclose(
        inventory_residual(
            initial_volume_m3,
            final_volume_m3,
            dosing=input_volume_m3,
            evaporation=-evaporation_m3,
        ),
        0.0,
        atol=2e-5,
    )


def test_h2s_chlorine_inventory_matches_bleach_dose(below_crest_step: BelowCrestStep) -> None:
    """
    Total liquid chlorine tracks the available chlorine in the bleach dose.

    The factor of two accounts for equimolar chloride accompanying hypochlorite.
    """
    initial = _sump_amounts(below_crest_step, below_crest_step.initial_handle)
    final = _sump_amounts(below_crest_step, below_crest_step.final_handle)
    initial_total = sum(initial[name] for name in ("free_chlorine", "chloride", "chlorate"))
    final_total = sum(final[name] for name in ("free_chlorine", "chloride", "chlorate"))
    bleach_l = below_crest_step.final_sensors["bleach_volume_total"] - below_crest_step.initial_sensors["bleach_volume_total"]
    bleach_mol = bleach_l * 2.0 * below_crest_step.config.liquid.hypochlorite_available_cl2_g_per_l / CL2_MOLAR_MASS_G_PER_MOL

    assert bleach_l > 0.0
    assert jnp.allclose(inventory_residual(initial_total, final_total, bleach=bleach_mol), 0.0, atol=5e-5)


def test_h2s_sulfur_inventory_matches_absorbed_gas(below_crest_step: BelowCrestStep) -> None:
    """
    Sulfur inventory increases by the H₂S absorbed from the inlet gas.
    """
    initial = _sump_amounts(below_crest_step, below_crest_step.initial_handle)
    final = _sump_amounts(below_crest_step, below_crest_step.final_handle)
    sulfur_names = ("total_sulfide", "total_sulfate", "elemental_sulfur")
    initial_total = sum(initial[name] for name in sulfur_names) + 2.0 * initial["thiosulfate"]
    final_total = sum(final[name] for name in sulfur_names) + 2.0 * final["thiosulfate"]
    sensors = below_crest_step.final_sensors
    molar_volume_l = 22.414 * (below_crest_step.config.synthetic_gas_temperature_c + 273.15) / 273.15
    gas_litres = sensors["gas_flow"] * below_crest_step.config.dt * 1000.0
    inlet_mol = gas_litres * below_crest_step.config.gas_source.mean_h2s_ppm * 1e-6 / molar_volume_l
    absorbed_mol = inlet_mol * sensors["removal"]

    assert sensors["removal"] > 0.0
    assert absorbed_mol > 0.0
    assert final["thiosulfate"] > initial["thiosulfate"]
    assert jnp.allclose(inventory_residual(initial_total, final_total, absorbed=absorbed_mol), 0.0, atol=5e-5)


def test_h2s_sodium_inventory_matches_dosing_and_makeup(below_crest_step: BelowCrestStep) -> None:
    """
    Sodium inventory tracks caustic, bleach, and alkaline makeup additions.
    """
    config = below_crest_step.config
    liquid = config.liquid
    initial_sodium = _sump_amounts(below_crest_step, below_crest_step.initial_handle)["sodium"]
    final_sodium = _sump_amounts(below_crest_step, below_crest_step.final_handle)["sodium"]
    sensors = below_crest_step.final_sensors
    caustic_l = sensors["caustic_volume_total"]
    bleach_l = sensors["bleach_volume_total"]
    makeup_l = sensors["makeup_volume_total"]
    caustic_mol = caustic_l * liquid.caustic_density_kg_per_l * 1000.0 * liquid.caustic_mass_fraction / NAOH_MOLAR_MASS_G_PER_MOL
    bleach_mol = bleach_l * (
        2.0 * liquid.hypochlorite_available_cl2_g_per_l / CL2_MOLAR_MASS_G_PER_MOL
        + liquid.hypochlorite_excess_naoh_g_per_l / NAOH_MOLAR_MASS_G_PER_MOL
    )
    makeup_mol = makeup_l / 1000.0 * config.makeup_alkalinity_mol_per_m3 * liquid.makeup_alkalinity_scale

    assert caustic_l > 0.0
    assert makeup_l > 0.0
    assert jnp.allclose(
        inventory_residual(initial_sodium, final_sodium, caustic=caustic_mol, bleach=bleach_mol, makeup=makeup_mol),
        0.0,
        atol=1e-4,
    )


def test_reward_charges_each_held_flow_for_one_advance() -> None:
    """The reward prices realized rates over the held five-minute advance."""
    config = H2SScrubberConfig()
    sensors = {
        "caustic_flow": jnp.asarray(10.0),
        "bleach_flow": jnp.asarray(4.0),
        "makeup_flow": jnp.asarray(2.0),
        "inlet_h2s": jnp.asarray(50.0),
        "removal": jnp.asarray(1.0),
    }

    reward = _reward(sensors, config)
    expected_cost = config.dt * (
        10.0 * config.costs.caustic_per_l
        + 4.0 * config.costs.bleach_per_l
        + 2.0 * 60.0 * config.costs.makeup_per_l
    )

    assert jnp.allclose(reward, -config.costs.weight * expected_cost)


def test_remote_and_local_modes_select_their_own_caustic_setpoint(compiled_scrubber: CompiledScrubber) -> None:
    """Remote mode follows the action, while local mode follows its exogenous setpoint."""
    config = compiled_scrubber.config
    model = compiled_scrubber.environment.model
    params = compiled_scrubber.params.model_params
    exogenous = initial_exogenous(config)
    key = jax.random.key(101)
    handle, _, _ = model.init(key, params, exogenous)
    base_action = {
        "ph_setpoint": jnp.asarray(config.caustic.setpoint.low),
        "orp_setpoint": jnp.asarray(config.bleach.setpoint.default),
        "makeup_setpoint": jnp.asarray(config.makeup.setpoint.default),
    }
    high_action = base_action | {"ph_setpoint": jnp.asarray(config.caustic.setpoint.high)}
    _, low_remote, _ = compiled_scrubber.step(
        handle, base_action, exogenous, jax.random.fold_in(key, 1), params
    )
    _, high_remote, _ = compiled_scrubber.step(
        handle, high_action, exogenous, jax.random.fold_in(key, 1), params
    )
    local = exogenous | {
        "caustic_mode": jnp.asarray(config.loop_modes.local),
        "caustic_local_setpoint": jnp.asarray(config.caustic.setpoint.high),
    }
    _, local_low_action, _ = compiled_scrubber.step(
        handle, base_action, local, jax.random.fold_in(key, 1), params
    )
    _, local_high_action, _ = compiled_scrubber.step(
        handle, high_action, local, jax.random.fold_in(key, 1), params
    )

    assert low_remote["caustic_pump"] != high_remote["caustic_pump"]
    assert jnp.array_equal(local_low_action["caustic_pump"], local_high_action["caustic_pump"])
    assert local_low_action["caustic_pump"] != low_remote["caustic_pump"]


def test_makeup_flow_setpoint_changes_realized_water_flow(compiled_scrubber: CompiledScrubber) -> None:
    """Drive makeup flow from the supervisory setpoint.

    A higher requested makeup rate must produce more water through the
    bound valve and plant stream.
    """
    config = compiled_scrubber.config
    model = compiled_scrubber.environment.model
    params = compiled_scrubber.params.model_params
    key = jax.random.key(106)
    exogenous = initial_exogenous(config)
    handle, _, _ = model.init(key, params, exogenous)
    low_action = {
        "ph_setpoint": jnp.asarray(config.caustic.setpoint.default),
        "orp_setpoint": jnp.asarray(config.bleach.setpoint.default),
        "makeup_setpoint": jnp.asarray(config.makeup.setpoint.low),
    }
    high_action = low_action | {"makeup_setpoint": jnp.asarray(config.makeup.setpoint.high)}

    _, low_flow, _ = compiled_scrubber.step(handle, low_action, exogenous, key, params)
    _, high_flow, _ = compiled_scrubber.step(handle, high_action, exogenous, key, params)

    assert high_flow["makeup_flow"] > low_flow["makeup_flow"]


def test_manual_caustic_output_uses_the_selected_pump_flow_curve(compiled_scrubber: CompiledScrubber) -> None:
    """Manual mode passes its output through the selected caustic pump curve."""
    config = compiled_scrubber.config
    model = compiled_scrubber.environment.model
    params = compiled_scrubber.params.model_params
    exogenous = initial_exogenous(config) | {
        "caustic_mode": jnp.asarray(config.loop_modes.manual[0]),
        "caustic_manual_output": jnp.asarray(60.0),
        "caustic_device": jnp.asarray(1.0),
    }
    key = jax.random.key(111)
    handle, _, _ = model.init(key, params, exogenous)
    _, sensors, status = compiled_scrubber.step(
        handle,
        {
            "ph_setpoint": jnp.asarray(config.caustic.setpoint.default),
            "orp_setpoint": jnp.asarray(config.bleach.setpoint.default),
            "makeup_setpoint": jnp.asarray(config.makeup.setpoint.default),
        },
        exogenous,
        jax.random.fold_in(key, 1),
        params,
    )

    assert status.integration_status == AdvanceStatus.SUCCESS
    assert sensors["caustic_pump"] == 60.0
    assert jnp.isclose(sensors["caustic_flow"], 60.0 * config.caustic.flow_l_per_h_per_rpm[1])


def test_declared_plant_inputs_change_dosing_and_column_behavior(compiled_scrubber: CompiledScrubber) -> None:
    """Declared operation inputs affect realized flows and treatment.

    Pump selection, activity, calibrated bleach flow, contactor scale, and
    controller setpoint weight are all applied within the same bound step.
    """
    config = compiled_scrubber.config
    model = compiled_scrubber.environment.model
    params = compiled_scrubber.params.model_params
    key = jax.random.key(131)
    action = {
        "ph_setpoint": jnp.asarray(config.caustic.setpoint.high),
        "orp_setpoint": jnp.asarray(config.bleach.setpoint.default),
        "makeup_setpoint": jnp.asarray(config.makeup.setpoint.default),
    }
    handle, _, _ = model.init(key, params, initial_exogenous(config))

    _, default, _ = compiled_scrubber.step(handle, action, initial_exogenous(config), key, params)
    weighted = initial_exogenous(config) | {"caustic_setpoint_weight": jnp.asarray(2.0)}
    _, kick, _ = compiled_scrubber.step(handle, action, weighted, key, params)
    inactive = initial_exogenous(config) | {"caustic_active": jnp.asarray(0.0)}
    _, stopped, _ = compiled_scrubber.step(handle, action, inactive, key, params)
    bleach_manual = initial_exogenous(config) | {
        "bleach_mode": jnp.asarray(config.loop_modes.manual[0]),
        "bleach_manual_output": jnp.asarray(60.0),
    }
    _, standard_rate, _ = compiled_scrubber.step(handle, action, bleach_manual, key, params)
    alternate_rate = bleach_manual | {
        "bleach_pump_flow_rates": 2.0 * bleach_manual["bleach_pump_flow_rates"]
    }
    _, doubled_rate, _ = compiled_scrubber.step(handle, action, alternate_rate, key, params)
    _, base_transfer, _ = compiled_scrubber.step(handle, action, initial_exogenous(config), key, params)
    _, scaled_transfer, _ = compiled_scrubber.step(
        handle, action, initial_exogenous(config) | {"contactor_scale": jnp.asarray(2.0)}, key, params
    )

    assert kick["caustic_pump"] > default["caustic_pump"]
    assert stopped["caustic_pump"] == stopped["caustic_flow"] == 0.0
    assert jnp.isclose(doubled_rate["bleach_flow"], 2.0 * standard_rate["bleach_flow"])
    assert scaled_transfer["outlet_h2s"] < base_transfer["outlet_h2s"]


def test_objective_profiles_keep_distinct_targets_and_provenance() -> None:
    """The named objective profiles preserve their target and source descriptions."""
    assert ARC0879C_OBJECTIVE.target_efficiency == 0.85
    assert DEPLOYMENT_OBJECTIVE.target_efficiency == 0.90
    assert HISTORICAL_OBJECTIVE.target_efficiency == 0.95
    assert all(profile.source for profile in (ARC0879C_OBJECTIVE, DEPLOYMENT_OBJECTIVE, HISTORICAL_OBJECTIVE))


def test_outlet_limit_adjusts_the_efficiency_penalty_target() -> None:
    """An attainable outlet limit can waive or lower the efficiency penalty target."""
    sensors = {
        "caustic_flow": jnp.asarray(0.0),
        "bleach_flow": jnp.asarray(0.0),
        "makeup_flow": jnp.asarray(0.0),
        "inlet_h2s": jnp.asarray(50.0),
        "removal": jnp.asarray(0.4),
    }
    config = H2SScrubberConfig(
        objective=replace(H2SScrubberConfig().objective, target_efficiency=1.0, outlet_h2s_limit_ppm=100.0)
    )
    waived = _reward(sensors, config)
    zero_limit = _reward(
        sensors,
        replace(config, objective=replace(config.objective, outlet_h2s_limit_ppm=0.0)),
    )
    intermediate = _reward(
        sensors,
        replace(config, objective=replace(config.objective, outlet_h2s_limit_ppm=25.0)),
    )

    assert waived == 0.0
    assert jnp.isclose(zero_limit, -60.0)
    assert jnp.isclose(intermediate, -10.0)


def test_bound_analyzers_clip_inlet_and_outlet_to_their_configured_ranges(
    compiled_scrubber: CompiledScrubber,
) -> None:
    """Analyzer readings never exceed their configured measurement spans."""
    config = compiled_scrubber.config
    model = compiled_scrubber.environment.model
    params = compiled_scrubber.params.model_params
    exogenous = initial_exogenous(config) | {"inlet_h2s": jnp.asarray(150.0)}
    key = jax.random.key(121)
    handle, _, _ = model.init(key, params, exogenous)
    _, sensors, _ = compiled_scrubber.step(
        handle,
        {
            "ph_setpoint": jnp.asarray(config.caustic.setpoint.default),
            "orp_setpoint": jnp.asarray(config.bleach.setpoint.default),
            "makeup_setpoint": jnp.asarray(config.makeup.setpoint.default),
        },
        exogenous,
        jax.random.fold_in(key, 1),
        params,
    )

    assert sensors["inlet_h2s"] <= config.analyzers.inlet_max_ppm
    assert sensors["outlet_h2s"] <= config.analyzers.outlet_max_ppm


def test_h2s_task_continues_across_diurnal_period() -> None:
    """Check the scenario period does not end the supervisory task."""
    config = replace(
        H2SScrubberConfig(),
        supervisory_period_hours=H2SScrubberConfig.dt,
        steps_per_day=1,
    )
    environment = make_h2s_scrubber_environment(config)
    params = environment.default_params()
    _, state = environment.reset(jax.random.key(1), params)

    _, next_state, _, done, _ = environment.step(
        jax.random.key(2), state, jnp.full((3,), 0.5), params
    )

    assert not bool(done)
    assert int(next_state.time_index) == 1
