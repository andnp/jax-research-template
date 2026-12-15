from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from process_control.benchmarks.h2s_scrubber import H2SScrubberConfig, scrubber_dynamic_params
from process_control.benchmarks.registry import BenchmarkEntry as LegacyBenchmarkEntry
from process_control.chemistry.redox import ElectrodeCalibration
from process_control.plants.activated_sludge import settled_state
from process_control.scenarios.parameter_drift import SlowDrift, slow_drift
from process_control_benchmarks.bsm1.config import bsm1_recycle_control
from process_control_benchmarks.bsm1.model import OPEN_LOOP_LAYER_TSS
from process_control_benchmarks.bsm1_avn.initial_state import (
    BSM1AvNInitialState,
    avn_layout_with_carbon,
    seeded_reactors,
)
from process_control_benchmarks.registry import BenchmarkEntry, Provenance, ProvenanceKind
from rl_components.action_normalization import make_action_normalization_wrapper
from rl_components.env_protocol import EnvProtocol
from rl_envs.process_control_bridge import (
    _resolve_benchmark_entry,
    get_process_control_benchmark_entry,
    make_process_control_env,
)


def test_chlorine_env_exposes_native_action_bounds() -> None:
    spec = make_process_control_env("chlorine").spec()

    assert spec.action_shape == (1,)
    assert spec.action_low is not None
    assert spec.action_high is not None
    assert jnp.array_equal(spec.action_low, jnp.array([0.0], dtype=jnp.float32))
    assert jnp.array_equal(spec.action_high, jnp.array([8.0], dtype=jnp.float32))


def test_h2s_env_exposes_per_setpoint_action_bounds() -> None:
    """Expose physical pH, ORP, and flow limits for the H2S action vector.

    Continuous-control consumers need these bounds to normalize each setpoint
    without collapsing the three physical ranges into one scalar interval.
    """
    spec = make_process_control_env("h2s_scrubber").spec()

    assert spec.action_shape == (3,)
    assert spec.action_low is not None
    assert spec.action_high is not None
    assert jnp.array_equal(spec.action_low, jnp.array([9.4, 650.0, 10.0], dtype=jnp.float32))
    assert jnp.array_equal(spec.action_high, jnp.array([10.0, 750.0, 30.0], dtype=jnp.float32))


def test_h2s_env_tracks_configured_setpoint_bounds() -> None:
    """Reflect custom H2S setpoint limits in the canonical environment spec."""
    spec = make_process_control_env(
        "h2s_scrubber",
        caustic=replace(H2SScrubberConfig.caustic, setpoint=replace(H2SScrubberConfig.caustic.setpoint, low=8.5, high=10.5)),
        bleach=replace(H2SScrubberConfig.bleach, setpoint=replace(H2SScrubberConfig.bleach.setpoint, low=450.0, high=750.0)),
        makeup=replace(H2SScrubberConfig.makeup, setpoint=replace(H2SScrubberConfig.makeup.setpoint, low=12.0, high=28.0)),
    ).spec()

    assert spec.action_low is not None
    assert spec.action_high is not None
    assert jnp.array_equal(spec.action_low, jnp.array([8.5, 450.0, 12.0], dtype=jnp.float32))
    assert jnp.array_equal(spec.action_high, jnp.array([10.5, 750.0, 28.0], dtype=jnp.float32))


def test_h2s_scenario_is_part_of_static_environment_identity() -> None:
    """Keep the selected H2S scenario visible to batch provenance."""
    assert make_process_control_env("h2s_scrubber", scenario="load_shift").spec().id.endswith(":load_shift")


def test_h2s_environment_supports_normalized_reset_and_step() -> None:
    """Allow TD3-style normalized actions to reach the H2S benchmark."""
    environment = make_action_normalization_wrapper(make_process_control_env("h2s_scrubber"))
    spec = environment.spec()
    reset = environment.reset(jax.random.PRNGKey(0))
    step = environment.step(jax.random.PRNGKey(1), reset.state, jnp.zeros(spec.action_shape))

    assert spec.action_low is not None
    assert spec.action_high is not None
    assert jnp.array_equal(spec.action_low, -jnp.ones((3,), dtype=jnp.float32))
    assert jnp.array_equal(spec.action_high, jnp.ones((3,), dtype=jnp.float32))
    assert jnp.all(jnp.isfinite(step.observation))
    assert jnp.isfinite(step.reward)


@dataclass(frozen=True)
class _OrpOffsetDraw:
    drift: SlowDrift = slow_drift([10.0])

    def draw(self, key: jax.Array):
        return jax.random.uniform(key, minval=-30.0, maxval=30.0)

    def params(self, config: H2SScrubberConfig, run: jax.Array, excursion: jax.Array):
        base = scrubber_dynamic_params(config)
        electrode = ElectrodeCalibration(config.liquid.electrode.offset_mv + run + excursion[0], config.liquid.electrode.slope_factor)
        return replace(base, liquid=replace(base.liquid, electrode=electrode))


def test_h2s_randomization_reaches_the_environment() -> None:
    """A randomized environment keeps the plain one's spec; its reset key sets the run's draw and so the ORP it reads."""
    plain = make_process_control_env("h2s_scrubber")
    randomized = make_process_control_env("h2s_scrubber", _OrpOffsetDraw())
    orp = [randomized.reset(jax.random.PRNGKey(seed)).observation[1] for seed in (0, 0, 1)]

    assert randomized.spec().observation_shape == plain.spec().observation_shape
    assert randomized.spec().action_shape == plain.spec().action_shape
    assert orp[0] == orp[1]
    assert orp[0] != orp[2]


def test_h2s_normalized_extremes_reach_distinct_physical_controls() -> None:
    """Map normalized action extremes to distinct setpoints through the public bridge.

    The benchmark consumes physical setpoints, so double normalization would
    collapse both extremes near the lower end of each actuator range.
    """
    environment = make_action_normalization_wrapper(make_process_control_env("h2s_scrubber"))
    reset = environment.reset(jax.random.PRNGKey(0))
    low = environment.step(jax.random.PRNGKey(1), reset.state, -jnp.ones((3,)))
    high = environment.step(jax.random.PRNGKey(1), reset.state, jnp.ones((3,)))

    assert not jnp.allclose(low.observation, high.observation)
    assert not jnp.allclose(low.reward, high.reward)
    assert any(
        not jnp.allclose(low.info[name], high.info[name])
        for name in ("caustic_pump", "bleach_pump", "makeup_pump")
    )


def test_bsm1_exposes_its_configured_action_space() -> None:
    """The BSM1 action layout follows its handle configuration, in the Table 15 limits per hour."""
    with jax.enable_x64(True):
        default = make_process_control_env("bsm1").spec()
        config = bsm1_recycle_control()
        recycle = make_process_control_env("bsm1", drives=config.drives).spec()

    assert default.action_shape == (3,)
    assert default.action_low is not None
    assert default.action_high is not None
    assert jnp.array_equal(default.action_low, jnp.zeros(3, dtype=jnp.float32))
    assert jnp.allclose(default.action_high, jnp.array([15.0, 15.0, 1844.6 / 24.0], dtype=jnp.float32))
    assert recycle.action_shape == (2,)


def test_bsm1_needs_float64() -> None:
    """Building BSM1 without x64 fails loudly instead of stalling its slow states in float32."""
    with jax.enable_x64(False), pytest.raises(RuntimeError, match="float64"):
        make_process_control_env("bsm1")


def test_bsm1_avn_uses_migrated_bridge_contract() -> None:
    """The AvN bridge exposes bound action limits and advances ASMG1 state.

    The supplied seeded state keeps this contract check independent of the long pre-run.
    """
    with jax.enable_x64(True):
        reactors = jnp.asarray(seeded_reactors(), dtype=jnp.float64)
        layer_tss = jnp.asarray(OPEN_LOOP_LAYER_TSS, dtype=jnp.float64)
        layout = avn_layout_with_carbon()
        settler = settled_state(layout, reactors, layer_tss)["settler"]
        initial_state = BSM1AvNInitialState(
            np.asarray(reactors),
            np.asarray(layer_tss),
            np.asarray(settler),
            np.asarray(0.0),
        )
        environment = make_process_control_env(
            "bsm1_avn",
            initial_state=initial_state,
            sensor_noise=False,
        )
        spec = environment.spec()
        reset = environment.reset(jax.random.key(0))
        step = environment.step(jax.random.key(1), reset.state, jnp.array([2.0, 1.0, 0.0]))

    assert spec.observation_shape == (15,)
    assert spec.action_shape == (3,)
    assert spec.action_low is not None
    assert spec.action_high is not None
    assert jnp.allclose(spec.action_low, jnp.array([0.3, 0.3, 0.0]))
    assert jnp.allclose(spec.action_high, jnp.array([3.0, 1.0, 5.0 / 24.0]))
    assert jnp.all(jnp.isfinite(step.observation))
    assert jnp.isfinite(step.reward)


def test_chlorine_env_tracks_configured_action_bounds() -> None:
    spec = make_process_control_env(
        "chlorine",
        pump_min_dose=1.0,
        pump_max_dose=10.0,
    ).spec()

    assert spec.action_low is not None
    assert spec.action_high is not None
    assert jnp.array_equal(spec.action_low, jnp.array([1.0], dtype=jnp.float32))
    assert jnp.array_equal(spec.action_high, jnp.array([10.0], dtype=jnp.float32))


def test_equalization_tank_exposes_native_action_bounds() -> None:
    spec = make_process_control_env("equalization_tank").spec()
    entry = get_process_control_benchmark_entry("equalization_tank")

    assert isinstance(entry, BenchmarkEntry)
    assert entry.provenance.kind == ProvenanceKind.SYNTHETIC
    assert spec.action_low is not None
    assert spec.action_high is not None
    assert jnp.array_equal(spec.action_low, jnp.array([0.0], dtype=jnp.float32))
    assert jnp.array_equal(spec.action_high, jnp.array([150.0], dtype=jnp.float32))


def test_single_open_drive_receives_the_declared_action_vector() -> None:
    """Pass one-dimensional actions through the bridge without scalar squeezing."""
    environment = make_process_control_env("equalization_tank")
    reset = environment.reset(jax.random.PRNGKey(1))
    step = environment.step(jax.random.PRNGKey(2), reset.state, jnp.array([70.0]))

    assert step.observation.shape == (4,)
    assert jnp.array_equal(step.info["requested_outlet"], jnp.array(25.0))


def test_ph_neutralization_exposes_one_native_bound_per_pump_stage() -> None:
    spec = make_process_control_env("ph_neutralization").spec()

    assert spec.action_shape == (2,)
    assert spec.action_low is not None
    assert spec.action_high is not None
    assert jnp.array_equal(spec.action_low, jnp.array([0.0, 0.0], dtype=jnp.float32))
    assert jnp.array_equal(spec.action_high, jnp.array([2.1, 0.9], dtype=jnp.float32))


def test_chlorine_supervisory_drive_uses_its_configured_action_bounds() -> None:
    spec = make_process_control_env(
        "chlorine", controller_mode="supervisory"
    ).spec()

    assert spec.action_low is not None
    assert spec.action_high is not None
    assert jnp.array_equal(spec.action_low, jnp.array([0.0]))
    assert jnp.array_equal(spec.action_high, jnp.array([8.0]))


def test_process_control_env_conforms_to_env_protocol() -> None:
    assert isinstance(make_process_control_env("chlorine"), EnvProtocol)


def test_bridge_resolves_each_package_registry_independently() -> None:
    """Migrated entries win by package ownership while legacy entries remain resolvable."""
    migrated = BenchmarkEntry(
        "migrated",
        "process_control_benchmarks.example",
        "ExampleConfig",
        "make_example",
        "example",
        Provenance(ProvenanceKind.SYNTHETIC, None, "declared assumptions"),
    )
    legacy = LegacyBenchmarkEntry("legacy", "process_control.benchmarks.example", "ExampleConfig", "make_example", "example")

    migrated_result = _resolve_benchmark_entry("migrated", (migrated,), (legacy,))
    legacy_result = _resolve_benchmark_entry("legacy", (migrated,), (legacy,))

    assert migrated_result == (migrated, True)
    assert legacy_result == (legacy, False)


def test_bridge_metadata_lookup_uses_migrated_registry() -> None:
    """Metadata lookup resolves chlorine through its migrated package registry."""
    entry = get_process_control_benchmark_entry("chlorine")

    assert isinstance(entry, BenchmarkEntry)
    assert entry.name == "chlorine"
    assert entry.provenance.kind is ProvenanceKind.SYNTHETIC


def test_bridge_rejects_duplicate_names_across_package_registries() -> None:
    """A benchmark name cannot resolve to two different implementations."""
    migrated = BenchmarkEntry(
        "same",
        "process_control_benchmarks.example",
        "ExampleConfig",
        "make_example",
        "example",
        Provenance(ProvenanceKind.SYNTHETIC, None, "declared assumptions"),
    )
    legacy = LegacyBenchmarkEntry("same", "process_control.benchmarks.example", "ExampleConfig", "make_example", "example")

    with pytest.raises(ValueError, match="registered in both"):
        _resolve_benchmark_entry("same", (migrated,), (legacy,))


def test_migrated_environment_rejects_legacy_randomization() -> None:
    """Migrated environments reject the legacy randomizer at the public bridge.

    EnvParams scenario draws remain the single randomization path for equalization.
    """
    with pytest.raises(ValueError, match="EnvParams randomization"):
        make_process_control_env("equalization_tank", _OrpOffsetDraw())


def test_migrated_time_limit_maps_to_truncation() -> None:
    """The bridge preserves a migrated environment's time-limit truncation signal."""
    environment = make_process_control_env(
        "equalization_tank",
        episode_intervals=1,
        level_noise_std=0.0,
        diurnal_amplitude=0.0,
        demand_noise_std=0.0,
        drift_scale=0.0,
    )
    reset = environment.reset(jax.random.key(40))
    step = environment.step(jax.random.key(41), reset.state, jnp.asarray((75.0,)))

    assert not bool(step.terminated)
    assert bool(step.truncated)
    assert bool(step.info["truncated"])
    assert bool(jnp.isfinite(step.info["terminal_observation"]).all())


def test_migrated_truncation_returns_terminal_observation_to_the_loop() -> None:
    """The bridge returns the observation reached before the benchmark auto-reset."""
    environment = make_process_control_env(
        "equalization_tank",
        episode_intervals=2,
        level_noise_std=0.0,
        diurnal_amplitude=0.0,
        demand_noise_std=0.0,
        drift_scale=0.0,
    )
    reset = environment.reset(jax.random.key(112))
    first = environment.step(jax.random.key(113), reset.state, jnp.asarray((75.0,)))
    terminal = environment.step(jax.random.key(114), first.state, jnp.asarray((75.0,)))

    assert bool(terminal.truncated)
    assert jnp.array_equal(terminal.observation, terminal.info["terminal_observation"])


def test_spec_reports_registry_shapes_and_native_action_bounds() -> None:
    spec = make_process_control_env("chlorine").spec()

    assert spec.id == "process_control:chlorine"
    assert spec.observation_shape == (4,)
    assert spec.action_shape == (1,)
    assert spec.observation_dtype == jnp.float32
    assert spec.action_dtype == jnp.float32
    assert spec.num_actions is None
    assert spec.action_low is not None
    assert spec.action_high is not None
    assert jnp.array_equal(spec.action_low, jnp.array([0.0], dtype=jnp.float32))
    assert jnp.array_equal(spec.action_high, jnp.array([8.0], dtype=jnp.float32))


def test_spec_tracks_configured_action_bounds() -> None:
    spec = make_process_control_env("chlorine", pump_min_dose=1.0, pump_max_dose=10.0).spec()

    assert spec.action_low is not None
    assert spec.action_high is not None
    assert jnp.array_equal(spec.action_low, jnp.array([1.0], dtype=jnp.float32))
    assert jnp.array_equal(spec.action_high, jnp.array([10.0], dtype=jnp.float32))


@pytest.mark.parametrize(("benchmark_name", "x64"), [("chlorine", False), ("bsm1", True)])
def test_reset_and_step_return_identically_structured_pytrees(benchmark_name: str, x64: bool) -> None:
    with jax.enable_x64(x64):
        env = make_process_control_env(benchmark_name)
        reset = env.reset(jax.random.PRNGKey(0))
        step = env.step(
            jax.random.PRNGKey(1),
            reset.state,
            jnp.zeros(env.spec().action_shape, dtype=jnp.float32),
        )

    reset_leaves, reset_structure = jax.tree.flatten((reset.observation, reset.state))
    step_leaves, step_structure = jax.tree.flatten((step.observation, step.state))

    assert reset_structure == step_structure
    assert [leaf.shape for leaf in reset_leaves] == [leaf.shape for leaf in step_leaves]
    assert [leaf.dtype for leaf in reset_leaves] == [leaf.dtype for leaf in step_leaves]


def test_step_maps_the_fused_done_onto_termination() -> None:
    env = make_process_control_env("chlorine")
    reset = env.reset(jax.random.PRNGKey(0))
    step = env.step(jax.random.PRNGKey(1), reset.state, jnp.array([0.5], dtype=jnp.float32))

    assert step.observation.shape == (4,)
    assert step.reward.shape == ()
    assert step.terminated.dtype == jnp.bool_
    assert step.truncated.dtype == jnp.bool_
    assert step.truncated.shape == step.terminated.shape
    assert not bool(jnp.any(step.truncated))
