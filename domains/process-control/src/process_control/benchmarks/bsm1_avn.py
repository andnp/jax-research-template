"""BSM1 AvN assembly: ASMG1 biology, German compliance windows and euro scoring."""

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from process_control.benchmarks.bsm1 import (
    AMMONIA_SENSOR,
    BSM1_NITRATE_SENSOR,
    BSM1_OXYGEN_SENSOR,
    FLOW_SENSOR,
    HANDLE_LIMITS,
    INFLUENT_AMMONIA_SENSOR,
    TEMPERATURE_SENSOR,
    BSM1Config,
    InfluentTemperature,
    Observation,
    TemperatureModel,
    bsm1_action_space,
    bsm1_aerated_drives,
    make_bsm1_benchmark_with_layout,
)
from process_control.benchmarks.bsm1_avn_cost import AvNCostScorer
from process_control.benchmarks.bsm1_avn_initial_state import BSM1AvNInitialState, avn_layout, calculate_initial_state
from process_control.benchmarks.bsm1_measurements import PlantSnapshot, stream_qualities
from process_control.compliance.composite_sample import CompositeSampleState
from process_control.compliance.composite_sample import advance as advance_composite
from process_control.compliance.composite_sample import reset as reset_composite
from process_control.compliance.rolling_average import RollingAverageState
from process_control.compliance.rolling_average import advance as advance_rolling
from process_control.compliance.rolling_average import mean as rolling_mean
from process_control.compliance.rolling_average import reset as reset_rolling
from process_control.control_slots.modulator import DutyCycle, Modulator
from process_control.control_slots.sources import Fixed, Open, Source
from process_control.feeds.bsm1_external_carbon import stream as external_carbon_stream
from process_control.feeds.bsm1_profiles import bsm1_influent_profiles
from process_control.integration import Integrator
from process_control.permits.de_abwv_annex1 import ABWV_CLASS_4
from process_control.plants.activated_sludge import ActivatedSludgeLayout, AdditionalFeedInlet
from process_control.scenarios.tabular_influent import DEFAULT_RANDOMIZATION, InfluentRandomization
from process_control.units.asmg1.parameters import ASMG1Params
from process_control.units.bsm1_oxygen import BSM1_PRESSURE_PA


class AvNComplianceExtension:
    def __init__(self, layout: ActivatedSludgeLayout, control_interval: float, composite_window_hours: float = 2.0):
        self.layout = layout
        self.control_interval = control_interval
        self.composite_window_hours = composite_window_hours
        self.matrix = layout.biology.composition_matrix(layout.biology.kinetics_params)
        self.schema = layout.biology.schema
        self.rolling_steps = round(24.0 / control_interval)

    def reset(self, snapshot: PlantSnapshot) -> dict[str, jax.Array]:
        del snapshot
        nh4_rolling = reset_rolling(self.rolling_steps)
        n_ges_rolling = reset_rolling(self.rolling_steps)
        nh4_composite = reset_composite()
        n_ges_composite = reset_composite()
        return {
            "rolling_nh4_values": nh4_rolling.values,
            "rolling_nh4_weights": nh4_rolling.weights,
            "rolling_nh4_index": nh4_rolling.index,
            "rolling_n_ges_values": n_ges_rolling.values,
            "rolling_n_ges_weights": n_ges_rolling.weights,
            "rolling_n_ges_index": n_ges_rolling.index,
            "composite_nh4_weighted_total": nh4_composite.weighted_total,
            "composite_nh4_total_weight": nh4_composite.total_weight,
            "composite_nh4_elapsed": nh4_composite.elapsed,
            "composite_n_ges_weighted_total": n_ges_composite.weighted_total,
            "composite_n_ges_total_weight": n_ges_composite.total_weight,
            "composite_n_ges_elapsed": n_ges_composite.elapsed,
            "rolling_24h_effluent_nh4": jnp.zeros(()),
            "rolling_24h_effluent_n_ges": jnp.zeros(()),
            "last_composite_nh4": jnp.zeros(()),
            "last_composite_n_ges": jnp.zeros(()),
            "last_composite_assessed": jnp.zeros((), dtype=jnp.bool_),
            "composite_count": jnp.zeros((), dtype=jnp.int32),
            "assessed_composite_count": jnp.zeros((), dtype=jnp.int32),
            "nh4_violation_count": jnp.zeros((), dtype=jnp.int32),
            "n_ges_violation_count": jnp.zeros((), dtype=jnp.int32),
            "maximum_n_ges_exceedance_percent": jnp.zeros(()),
            "levy_assessment_year": jnp.asarray(-1, dtype=jnp.int32),
            "annual_n_ges_violation_count": jnp.zeros((), dtype=jnp.int32),
            "annual_maximum_n_ges_exceedance_percent": jnp.zeros(()),
            "last_action_aerated_fraction": jnp.asarray(1.0),
            "last_action_carbon_flow": jnp.zeros(()),
        }

    def advance(
        self,
        state: dict[str, jax.Array],
        record: Mapping[str, jax.Array],
        time: jax.Array,
        dt: jax.Array,
    ) -> dict[str, jax.Array]:
        del time

        components = record["effluent"]
        flow = record["effluent_flow"]
        temperature = record["temperature"]
        qualities = stream_qualities(components, self.matrix, self.schema)
        n_ges = qualities["s_nh"] + qualities["s_nox"]
        aerated_fraction = record["action_aerated_fraction"]
        carbon_flow = record["action_carbon_flow"]
        nh4_rolling = advance_rolling(
            RollingAverageState(state["rolling_nh4_values"], state["rolling_nh4_weights"], state["rolling_nh4_index"]),
            qualities["s_nh"],
            flow * dt,
        )
        n_ges_rolling = advance_rolling(
            RollingAverageState(state["rolling_n_ges_values"], state["rolling_n_ges_weights"], state["rolling_n_ges_index"]),
            n_ges,
            flow * dt,
        )
        nh4_composite, nh4_result = advance_composite(
            CompositeSampleState(
                state["composite_nh4_weighted_total"],
                state["composite_nh4_total_weight"],
                state["composite_nh4_elapsed"],
            ),
            qualities["s_nh"],
            flow,
            temperature,
            dt,
            jnp.asarray(self.composite_window_hours),
        )
        n_ges_composite, n_ges_result = advance_composite(
            CompositeSampleState(
                state["composite_n_ges_weighted_total"],
                state["composite_n_ges_total_weight"],
                state["composite_n_ges_elapsed"],
            ),
            n_ges,
            flow,
            temperature,
            dt,
            jnp.asarray(self.composite_window_hours),
        )
        assessed = nh4_result.assessed & n_ges_result.assessed
        nh4_violation = assessed & (nh4_result.value > ABWV_CLASS_4.ammonium_n_mg_l)
        n_ges_violation = assessed & (n_ges_result.value > ABWV_CLASS_4.total_n_mg_l)
        exceedance_percent = jnp.maximum(n_ges_result.value / ABWV_CLASS_4.total_n_mg_l - 1.0, 0.0) * 100.0
        calendar_year = record["calendar_year"]
        new_assessment_year = calendar_year != state["levy_assessment_year"]
        annual_violation_count = jnp.where(new_assessment_year, 0, state["annual_n_ges_violation_count"])
        annual_maximum_exceedance = jnp.where(new_assessment_year, 0.0, state["annual_maximum_n_ges_exceedance_percent"])
        return {
            "rolling_nh4_values": nh4_rolling.values,
            "rolling_nh4_weights": nh4_rolling.weights,
            "rolling_nh4_index": nh4_rolling.index,
            "rolling_n_ges_values": n_ges_rolling.values,
            "rolling_n_ges_weights": n_ges_rolling.weights,
            "rolling_n_ges_index": n_ges_rolling.index,
            "composite_nh4_weighted_total": nh4_composite.weighted_total,
            "composite_nh4_total_weight": nh4_composite.total_weight,
            "composite_nh4_elapsed": nh4_composite.elapsed,
            "composite_n_ges_weighted_total": n_ges_composite.weighted_total,
            "composite_n_ges_total_weight": n_ges_composite.total_weight,
            "composite_n_ges_elapsed": n_ges_composite.elapsed,
            "rolling_24h_effluent_nh4": rolling_mean(nh4_rolling),
            "rolling_24h_effluent_n_ges": rolling_mean(n_ges_rolling),
            "last_composite_nh4": jnp.where(nh4_result.closed, nh4_result.value, state["last_composite_nh4"]),
            "last_composite_n_ges": jnp.where(n_ges_result.closed, n_ges_result.value, state["last_composite_n_ges"]),
            "last_composite_assessed": jnp.where(n_ges_result.closed, assessed, state["last_composite_assessed"]),
            "composite_count": state["composite_count"] + n_ges_result.closed.astype(jnp.int32),
            "assessed_composite_count": state["assessed_composite_count"] + assessed.astype(jnp.int32),
            "nh4_violation_count": state["nh4_violation_count"] + nh4_violation.astype(jnp.int32),
            "n_ges_violation_count": state["n_ges_violation_count"] + n_ges_violation.astype(jnp.int32),
            "maximum_n_ges_exceedance_percent": jnp.maximum(
                state["maximum_n_ges_exceedance_percent"], jnp.where(n_ges_violation, exceedance_percent, 0.0)
            ),
            "levy_assessment_year": calendar_year,
            "annual_n_ges_violation_count": annual_violation_count + n_ges_violation.astype(jnp.int32),
            "annual_maximum_n_ges_exceedance_percent": jnp.maximum(
                annual_maximum_exceedance, jnp.where(n_ges_violation, exceedance_percent, 0.0)
            ),
            "last_action_aerated_fraction": aerated_fraction,
            "last_action_carbon_flow": carbon_flow,
        }


@dataclass(frozen=True)
class BSM1AvNBenchmarkConfig:
    """The ASMG1 BSM1 preset; projection and N₂O traces require a finer RK4 step for the stiff NO/N₂O subsystem."""

    initial_state: BSM1AvNInitialState | None = None
    composite_window_hours: float = 2.0
    influent: InfluentRandomization = dataclasses.replace(DEFAULT_RANDOMIZATION, profile_weights=(0.0, 1.0, 0.0, 0.0))
    temperature: TemperatureModel = InfluentTemperature()
    biology_params: ASMG1Params = dataclasses.field(default_factory=ASMG1Params)
    integrator: Integrator = "etdrk4"
    substeps: int = 6
    wastage: Source = Fixed(385.0 / 24.0)


AVN_DUTY_CYCLE = Modulator(
    ("kla_3", "kla_4", "kla_5"), DutyCycle(24.0 / 60.0), Open("aerated_fraction", 0.3, 1.0)
)
AVN_OBSERVATIONS = (
    Observation("s_nh4_5", 10.0, AMMONIA_SENSOR),
    Observation("s_no2_5", 10.0, BSM1_NITRATE_SENSOR),
    Observation("s_no3_5", 10.0, BSM1_NITRATE_SENSOR),
    Observation("oxygen_5", 3.0, BSM1_OXYGEN_SENSOR),
    Observation("s_no3_2", 10.0, BSM1_NITRATE_SENSOR),
    Observation("influent_flow", 1000.0, FLOW_SENSOR),
    Observation("influent_s_nh4", 10.0, INFLUENT_AMMONIA_SENSOR),
    Observation("rolling_24h_effluent_nh4", 10.0),
    Observation("rolling_24h_effluent_n_ges", 30.0),
    Observation("time_of_day_sin", 1.0),
    Observation("time_of_day_cos", 1.0),
    Observation("temperature", 25.0, TEMPERATURE_SENSOR),
    Observation("kla_5_setpoint", 3.0),
    Observation("last_action_aerated_fraction", 1.0),
    Observation("last_action_carbon_flow", 5.0 / 24.0),
)


def _avn_observations(config: BSM1AvNBenchmarkConfig):
    if isinstance(config.wastage, Fixed):
        return AVN_OBSERVATIONS
    return (*AVN_OBSERVATIONS, Observation("q_w", HANDLE_LIMITS["q_w"][1]))


def _avn_drives(config: BSM1AvNBenchmarkConfig):
    drives, sensors, measurement_sources = bsm1_aerated_drives(Open("do_setpoint", 0.3, 3.0))
    drives.update(
        q_r=Fixed(18446.0 / 24.0),
        q_w=config.wastage,
        carbon_flow=Open("carbon_flow", 0.0, 5.0 / 24.0),
    )
    return drives, sensors, measurement_sources


def _avn_action_space(config: BSM1AvNBenchmarkConfig):
    drives, sensors, measurement_sources = _avn_drives(config)
    return bsm1_action_space(
        BSM1Config(drives=drives, drive_sensors=sensors, measurement_sources=measurement_sources, modulators=(AVN_DUTY_CYCLE,))
    )


def make_bsm1_avn_config(
    config: BSM1AvNBenchmarkConfig,
    initial_state: BSM1AvNInitialState | None = None,
) -> BSM1Config:
    """Build the ASMG1 preset; levy annual flow is the dry-profile mean annualised over a year.

    At 4, 16 and 64 substeps, a 24-hour trace added 1,988, 61 and 0 kg N by
    projection clipping and stripped 358, 9.96 and 9.94 kg N₂O-N. Explicit RK4
    has no local error control for the stiff NO/N₂O subsystem.
    At 64 substeps, the dry [2, 1, 0] trace measured €35.60/h in energy plus
    carbon, setting the reward scale to 0.03. Scored permit levy increments can
    dominate by about three orders of magnitude by design.
    """
    if initial_state is None:
        initial_state = calculate_initial_state(biology_params=config.biology_params)
    layout = avn_layout_with_carbon(config.biology_params)

    def additional_inlets(actions: Mapping[str, jax.Array]):
        return {
            "external_carbon": external_carbon_stream(
                actions["carbon_flow"],
                layout.biology.schema,
                jnp.asarray(288.15),
                jnp.asarray(BSM1_PRESSURE_PA),
            )
        }

    drives, drive_sensors, measurement_sources = _avn_drives(config)
    return BSM1Config(
        drives=drives,
        drive_sensors=drive_sensors,
        measurement_sources=measurement_sources,
        observations=_avn_observations(config),
        influent=config.influent,
        temperature=config.temperature,
        initial_reactors=tuple(tuple(float(value) for value in row) for row in initial_state.reactors),
        initial_layer_tss=tuple(float(value) for value in initial_state.layer_tss),
        initial_settler_components=tuple(tuple(float(value) for value in row) for row in initial_state.settler_components),
        control_interval=1.0 / 60.0,
        intervals_per_step=60,
        substeps=config.substeps,
        integrator=config.integrator,
        state_extension=AvNComplianceExtension(layout, 1.0 / 60.0, config.composite_window_hours),
        scorer=AvNCostScorer(
            volumes=layout.volumes,
            schema=layout.biology.schema,
            composition_matrix=layout.biology.composition_matrix(layout.biology.kinetics_params),
            exchanges=layout.additional_exchanges,
            annual_influent_flow_m3=float(np.mean(bsm1_influent_profiles()["dry"].flow) * 24.0 * 365.0),
            interval_hours=1.0 / 60.0,
        ),
        modulators=(AVN_DUTY_CYCLE,),
        additional_inlets=additional_inlets,
        extension_observations=(
            "rolling_24h_effluent_nh4",
            "rolling_24h_effluent_n_ges",
            "last_action_aerated_fraction",
            "last_action_carbon_flow",
        ),
    )


def make_bsm1_avn_benchmark(config: BSM1AvNBenchmarkConfig):
    benchmark_config = make_bsm1_avn_config(config, config.initial_state)
    return make_bsm1_benchmark_with_layout(benchmark_config, avn_layout_with_carbon(config.biology_params))


def avn_layout_with_carbon(biology_params: ASMG1Params | None = None) -> ActivatedSludgeLayout:
    return dataclasses.replace(
        avn_layout(biology_params),
        additional_inlets=(AdditionalFeedInlet("external_carbon", "reactor_1"),),
    )


def bsm1_avn_action_bounds(config: BSM1AvNBenchmarkConfig) -> tuple[tuple[float, ...], tuple[float, ...]]:
    space = _avn_action_space(config)
    return tuple(action.low for action in space.actions), tuple(action.high for action in space.actions)


def decode_observation(vector: jax.Array, config: BSM1AvNBenchmarkConfig) -> dict[str, jax.Array]:
    """Restore named physical values from the preset's scaled observation vector."""
    return {item.quantity: vector[index] * item.scale for index, item in enumerate(_avn_observations(config))}


def encode_action(actions: Mapping[str, jax.Array], config: BSM1AvNBenchmarkConfig) -> jax.Array:
    """Encode named actions in the benchmark's declared action-space order."""
    return jnp.stack([actions[name] for name in _avn_action_space(config).names])
