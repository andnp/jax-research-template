"""Build the uncached dry-weather ASMG1 BSM1 starting state by deterministic pre-run."""

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from process_control.benchmarks.bsm1 import (
    BSM1_NITRATE_CONTROL,
    BSM1_OPEN_LOOP_LAYER_TSS,
    BSM1_OPEN_LOOP_REACTORS,
    BSM1_OXYGEN_CONTROL,
    AgentSetpoint,
    BSM1Config,
    BSM1Handles,
    BSM1State,
    DutyCycleControl,
    Fixed,
    Observation,
    make_bsm1_benchmark_with_layout,
    require_float64,
)
from process_control.interfaces.asm1_to_asmg1 import asm1_to_asmg1
from process_control.plants.activated_sludge import BSM1_LAYOUT, ActivatedSludgeLayout
from process_control.scenarios.tabular_influent import NO_RANDOMIZATION
from process_control.units.asm1 import ASM1_SCHEMA
from process_control.units.asmg1.biology import asmg1_biology
from process_control.units.asmg1.gas_exchange import asmg1_gas_exchanges
from process_control.units.asmg1.parameters import ASMG1Params
from process_control.units.asmg1.schema import ASMG1_SCHEMA


@dataclass(frozen=True)
class BSM1AvNInitialState:
    reactors: np.ndarray
    layer_tss: np.ndarray
    settler_components: np.ndarray
    effluent_ammonium: np.ndarray


def avn_layout(biology_params: ASMG1Params | None = None) -> ActivatedSludgeLayout[ASMG1Params]:
    return ActivatedSludgeLayout(
        volumes=BSM1_LAYOUT.volumes,
        biology=asmg1_biology(biology_params),
        aeration=BSM1_LAYOUT.aeration,
        aeration_params=BSM1_LAYOUT.aeration_params,
        context=BSM1_LAYOUT.context,
        projection=BSM1_LAYOUT.projection,
        settler=BSM1_LAYOUT.settler,
        particulates=BSM1_LAYOUT.particulates,
        additional_exchanges=asmg1_gas_exchanges(),
    )


def seeded_reactors(params: ASMG1Params | None = None) -> np.ndarray:
    """Split X_BA by yield because equal N flux and b_AOB = b_NOB imply biomass ∝ yield."""
    params = ASMG1Params() if params is None else params
    asm1 = np.asarray(BSM1_OPEN_LOOP_REACTORS, dtype=np.float64)
    asmg1 = asm1_to_asmg1(asm1)
    x_ba = asm1[:, ASM1_SCHEMA.index("x_ba")]
    total_yield = params.y_aob + params.y_nob
    asmg1[:, ASMG1_SCHEMA.index("x_aob")] = x_ba * (params.y_aob / total_yield)
    asmg1[:, ASMG1_SCHEMA.index("x_nob")] = x_ba * (params.y_nob / total_yield)
    return asmg1


def calculate_initial_state(days: int = 30, biology_params: ASMG1Params | None = None) -> BSM1AvNInitialState:
    """Pre-run dry weather for at least three BSM1 sludge ages from the yield-split seed."""
    if days < 30:
        raise ValueError("the ASMG1 pre-run must cover at least 30 days")
    require_float64()
    oxygen_control = dataclasses.replace(BSM1_OXYGEN_CONTROL, setpoint=AgentSetpoint(2.0, 2.0, "do_setpoint"))
    nitrate_control = dataclasses.replace(BSM1_NITRATE_CONTROL, sensor=dataclasses.replace(BSM1_NITRATE_CONTROL.sensor, noise_std=0.0))
    handles = BSM1Handles(
        kla_3=oxygen_control,
        kla_4=oxygen_control,
        kla_5=oxygen_control,
        q_a=nitrate_control,
        q_r=Fixed(18446.0 / 24.0),
        q_w=Fixed(385.0 / 24.0),
    )
    config = BSM1Config(
        handles=handles,
        observations=(Observation("s_nh4_5", 5.0),),
        influent=dataclasses.replace(NO_RANDOMIZATION, profile_weights=(0.0, 1.0, 0.0, 0.0)),
        initial_reactors=tuple(tuple(float(value) for value in row) for row in seeded_reactors(biology_params)),
        initial_layer_tss=BSM1_OPEN_LOOP_LAYER_TSS,
        duty_cycle=DutyCycleControl(("kla_3", "kla_4", "kla_5"), "aerated_fraction", 24.0 / 60.0, 1.0, 1.0),
        intervals_per_step=60,
        substeps=64,
    )
    reset, step = make_bsm1_benchmark_with_layout(config, avn_layout(biology_params))
    state, _ = reset(jax.random.key(0))
    action = jnp.array([2.0, 1.0])
    keys = jax.random.split(jax.random.key(1), days * 24)

    def advance_hour(current: BSM1State, key: jax.Array) -> tuple[BSM1State, Mapping[str, jax.Array]]:
        next_state, _, _, _, info = step(current, action, key)
        return next_state, info

    def run(initial: BSM1State, rng: jax.Array) -> tuple[BSM1State, Mapping[str, jax.Array]]:
        return jax.lax.scan(advance_hour, initial, rng)

    final_state, reports = jax.jit(run)(state, keys)
    reactors = jnp.stack([final_state.plant[name] for name in avn_layout(biology_params).reactors])
    layer_tss = ASMG1_SCHEMA.tss(final_state.plant["settler"])
    return BSM1AvNInitialState(
        np.asarray(jax.device_get(reactors)).copy(),
        np.asarray(jax.device_get(layer_tss)).copy(),
        np.asarray(jax.device_get(final_state.plant["settler"])).copy(),
        np.asarray(jax.device_get(reports["effluent_s_nh"][-1])).copy(),
    )
