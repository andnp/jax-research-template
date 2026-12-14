from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from process_control.benchmarks.bsm1 import (
    BSM1_LAYOUT,
    BSM1_OPEN_LOOP_LAYER_TSS,
    KLA_HANDLES,
    BSM1Config,
    BSM1State,
    bsm1_influent,
    bsm1_reference_closed_loop,
    make_bsm1_benchmark,
)
from process_control.benchmarks.bsm1_avn import (
    BSM1AvNBenchmarkConfig,
    avn_layout,
    avn_layout_with_carbon,
    make_bsm1_avn_benchmark,
    make_bsm1_avn_config,
)
from process_control.benchmarks.bsm1_avn_initial_state import BSM1AvNInitialState, seeded_reactors
from process_control.integration import (
    DEFAULT_BUDGET,
    _advance_impl,
    _replay_accepted_path,
)
from process_control.integration_records import AdvanceStatus
from process_control.plants.activated_sludge import ActivatedSludgeLayout, activated_sludge_flowsheet, settled_state
from process_control.scenarios import tabular_influent
from process_control.scenarios.tabular_influent import NO_RANDOMIZATION


def _assert_replay_matches_bsm1_family(
    state: BSM1State,
    layout: ActivatedSludgeLayout,
    config: BSM1Config,
    label: str,
    expected_retries: int,
    expected_segments: int,
    expected_transitions: int,
    expected_event_index: int,
) -> None:
    flowsheet = activated_sludge_flowsheet(layout)
    context = flowsheet.initial_context({})
    influent_params = bsm1_influent(layout.biology, config.influent)
    profile_stream, profile_temperature = tabular_influent.influent(state.influent, influent_params)
    temperature = profile_temperature
    signals = {
        **{name: state.handles[name] for name in KLA_HANDLES},
        "q_a": state.handles["q_a"],
        "q_r": state.handles["q_r"],
        "q_underflow": state.handles["q_r"] + state.handles["q_w"],
        "temperature": temperature,
        "temperature_k": temperature + 273.15,
    }
    inlets = {"influent": profile_stream}
    if config.additional_inlets is not None:
        inlets.update(config.additional_inlets({"carbon_flow": jnp.zeros(())}))
    system = flowsheet._guarded_system(inlets, signals)
    interval = jnp.asarray(config.control_interval)
    diagonal = system.diagonal(state.plant, context) if config.integrator == "etdrk4" else None
    primal, tape = _advance_impl(
        system, state.plant, context, interval, config.substeps, DEFAULT_BUDGET, config.integrator, record=True
    )
    replay_state, replay_quadratures, replay_completed = _replay_accepted_path(
        system, state.plant, context, interval, tape, primal.quadratures, primal.status,
        config.substeps, config.integrator, diagonal,
    )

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
    print(f"{label} replay max_rel={max_relative_difference:.9g}")
    assert max_relative_difference <= 1e-12, (label, max_relative_difference)
    assert all(
        bool(jnp.allclose(expected, actual, rtol=1e-12, atol=0.0))
        for expected, actual in state_pairs
    )
    assert jnp.array_equal(primal.checks.retries, expected_retries)
    assert jnp.array_equal(primal.checks.segments, expected_segments)
    assert jnp.array_equal(primal.checks.transitions, expected_transitions)
    assert jnp.array_equal(primal.checks.event_index, expected_event_index)
    assert jnp.array_equal(
        jnp.sum(tape.active, dtype=jnp.int32),
        primal.checks.segments - primal.checks.retries,
    )
    assert jnp.array_equal(primal.status, AdvanceStatus.SUCCESS)
    assert jnp.array_equal(tape.status, primal.status)
    assert all(
        bool(jnp.allclose(left, right, rtol=1e-12, atol=0.0))
        for left, right in zip(
            jax.tree.leaves(primal.quadratures), jax.tree.leaves(replay_quadratures), strict=True
        )
    )
    assert jnp.array_equal(primal.completed_time_h, replay_completed)


def test_bsm1_closed_loop_trace_matches_recorded_output(
    assert_legacy_trace: Callable[..., list[dict[str, jax.Array]]],
) -> None:
    """Compare an 8-step, bound-spanning trace recorded from core at HEAD 717eed4c, to pin BSM1 behaviour across the engine refactor."""
    with jax.enable_x64(True):
        reset, step = make_bsm1_benchmark(bsm1_reference_closed_loop())
        assert_legacy_trace("bsm1", reset, step)


def test_bsm1_avn_trace_matches_recorded_output(
    assert_legacy_trace: Callable[..., list[dict[str, jax.Array]]],
) -> None:
    """Compare an 8-step, bound-spanning trace recorded from core at HEAD 717eed4c, to pin BSM1-AvN behaviour across the engine refactor."""
    with jax.enable_x64(True):
        reset, step = make_bsm1_avn_benchmark(BSM1AvNBenchmarkConfig())
        assert_legacy_trace("bsm1_avn", reset, step)


def test_accepted_path_replay_matches_bsm1_primal() -> None:
    """Compare BSM1 accepted replay and while-primal results.

    Decisions remain exact; state and quadrature values allow 1e-12 relative error because
    separately compiled ETDRK4 replay can differ by a few ulps.
    """
    with jax.enable_x64(True):
        bsm1_config = bsm1_reference_closed_loop()
        bsm1_reset, _ = make_bsm1_benchmark(bsm1_config)
        bsm1_state, _ = bsm1_reset(jax.random.PRNGKey(73))
        _assert_replay_matches_bsm1_family(
            bsm1_state, BSM1_LAYOUT, bsm1_config, "BSM1", 0, bsm1_config.substeps, 0, -1
        )


def test_accepted_path_replay_matches_avn_primal() -> None:
    """Compare BSM1-AvN accepted replay and while-primal results.

    Decisions remain exact; state and quadrature values allow 1e-12 relative error because
    separately compiled ETDRK4 replay can differ by a few ulps.
    """
    with jax.enable_x64(True):
        reactors = jnp.asarray(seeded_reactors())
        layer_tss = jnp.asarray(BSM1_OPEN_LOOP_LAYER_TSS)
        base_layout = avn_layout()
        seed = BSM1AvNInitialState(
            np.asarray(reactors),
            np.asarray(layer_tss),
            np.asarray(settled_state(base_layout, reactors, layer_tss)["settler"]),
            np.asarray(0.0),
        )
        config = BSM1AvNBenchmarkConfig(initial_state=seed, influent=NO_RANDOMIZATION)
        avn_config = make_bsm1_avn_config(config, seed)
        carbon_layout = avn_layout_with_carbon()
        avn_reset, _ = make_bsm1_avn_benchmark(config)
        avn_state, _ = avn_reset(jax.random.PRNGKey(73))
        _assert_replay_matches_bsm1_family(
            avn_state, carbon_layout, avn_config, "BSM1-AvN", 0, avn_config.substeps, 0, -1
        )
