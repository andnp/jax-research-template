import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from process_control.benchmarks.bsm1 import BSM1_OPEN_LOOP_LAYER_TSS, BSM1State, make_bsm1_benchmark_with_layout
from process_control.benchmarks.bsm1_avn import (
    BSM1AvNBenchmarkConfig,
    avn_layout_with_carbon,
    make_bsm1_avn_config,
)
from process_control.benchmarks.bsm1_avn_initial_state import BSM1AvNInitialState, avn_layout, seeded_reactors
from process_control.plants.activated_sludge import settled_state
from process_control.scenarios.tabular_influent import NO_RANDOMIZATION


def _seed() -> BSM1AvNInitialState:
    reactors = jnp.asarray(seeded_reactors())
    layer_tss = jnp.asarray(BSM1_OPEN_LOOP_LAYER_TSS)
    settler_components = settled_state(avn_layout(), reactors, layer_tss)["settler"]
    return BSM1AvNInitialState(np.asarray(reactors), np.asarray(layer_tss), np.asarray(settler_components), np.asarray(0.0))


def test_etdrk4_one_interval_tracks_fine_rk4() -> None:
    """Six-substep ETDRK4 tracks RK4-1024 for one AvN interval.

    This checks the flowsheet-provided species colors on the plant state.
    """
    base = BSM1AvNBenchmarkConfig(initial_state=_seed(), influent=NO_RANDOMIZATION, substeps=6)
    layout = avn_layout_with_carbon(base.biology_params)
    etdrk4_config = dataclasses.replace(
        make_bsm1_avn_config(base), intervals_per_step=1, substeps=6, integrator="etdrk4"
    )
    reference_config = dataclasses.replace(etdrk4_config, substeps=1024, integrator="rk4")
    reset_etdrk4, step_etdrk4 = make_bsm1_benchmark_with_layout(etdrk4_config, layout)
    reset_reference, step_reference = make_bsm1_benchmark_with_layout(reference_config, layout)
    state, _ = reset_etdrk4(jax.random.key(151))
    reference_state, _ = reset_reference(jax.random.key(151))
    action = jnp.asarray([2.0, 1.0, 0.0])
    key = jax.random.key(152)
    end, _, _, failed, info = jax.jit(step_etdrk4)(state, action, key)
    reference_end, _, _, reference_failed, reference_info = jax.jit(step_reference)(reference_state, action, key)
    state_difference = jnp.max(jnp.abs(ravel_pytree(end.plant)[0] - ravel_pytree(reference_end.plant)[0]))
    n2o_difference = jnp.abs(info["n2o_n_kg"] - reference_info["n2o_n_kg"])

    assert not failed
    assert not reference_failed
    assert state_difference <= 1e-2
    assert n2o_difference <= jnp.maximum(1e-4, jnp.abs(reference_info["n2o_n_kg"]) * 1e-3)


def test_storm_trace_keeps_n2o_and_nitrogen_emissions_bounded() -> None:
    """
    The 64-substep AvN preset remains physical over a storm day at both action extremes.
    """
    storm = dataclasses.replace(NO_RANDOMIZATION, profile_weights=(0.0, 0.0, 0.0, 1.0))
    preset = BSM1AvNBenchmarkConfig(initial_state=_seed(), influent=storm)
    assembled = dataclasses.replace(make_bsm1_avn_config(preset), intervals_per_step=1)
    layout = avn_layout_with_carbon(preset.biology_params)
    reset, step = make_bsm1_benchmark_with_layout(assembled, layout)
    actions = jnp.asarray([[3.0, 0.3, 5.0 / 24.0], [0.3, 1.0, 0.0]])
    reset_keys = jax.random.split(jax.random.key(41), actions.shape[0])

    def rollout(action: jax.Array, reset_key: jax.Array):
        state, _ = reset(reset_key)
        interval_keys = jax.random.split(reset_key, 24 * 60)

        def advance(state: BSM1State, key: jax.Array):
            next_state, _, _, failed, info = step(state, action, key)
            reactors = jnp.stack([next_state.plant[name] for name in layout.reactors])
            max_n2o = jnp.max(reactors[:, layout.biology.schema.index("s_n2o")])
            return next_state, (max_n2o, info["n2o_n_kg"], info["influent_n_kg"], failed)

        _, trace = jax.lax.scan(advance, state, interval_keys)
        peak_n2o, n2o_n, influent_n, failed = trace
        emission_factor = jnp.sum(n2o_n) / jnp.sum(influent_n)
        return jnp.max(peak_n2o), emission_factor, jnp.any(failed)

    maximum_n2o, emission_factor, failed = jax.jit(jax.vmap(rollout))(actions, reset_keys)

    assert not jnp.any(failed)
    assert jnp.all(maximum_n2o < 5.0)
    assert jnp.all(emission_factor < 0.05)
