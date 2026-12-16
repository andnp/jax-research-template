from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from process_control.chemistry.coagulation import CoagulationParams, coagulate
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.feeds.asm2d_influent import ASM2D_INFLUENT
from process_control.fields import Phase, PrescribedContext
from process_control.streams import Stream
from process_control.units.asm2d import N_COMPONENTS_ASM2D, ASM2dParams, reactions_asm2d
from process_control.units.contract import unit_outlets
from process_control.units.dewatering import DewateringParams, DewateringPress
from process_control_benchmarks.bsm1.environment import BSM1Environment
from process_control_benchmarks.h2s_scrubber.environment import H2SScrubberEnvironment
from process_control_benchmarks.registry import ProvenanceKind, create_environment, get_benchmark_entry


# ---------------------------------------------------------------------------
# Unit model: Dewatering
# ---------------------------------------------------------------------------
class TestDewateringUnit:
    @staticmethod
    def _press():
        schema = ComponentSchema(
            names=("tss",),
            particulate=(True,),
            tss_factor=(1.0,),
            bases=(ComponentBasis("g/m3", Quantity.PROXY, "TSS"),),
        )
        unit = DewateringPress(schema, PrescribedContext(pressure_pa=101_325.0))
        feed = Stream(
            flow=jnp.asarray(30.0),
            components=jnp.asarray([10_000.0]),
            temperature_k=jnp.asarray(293.15),
            pressure_pa=jnp.asarray(101_325.0),
            schema=schema,
            phase=Phase.LIQUID,
        )
        return unit, DewateringParams(), feed

    def test_press_conserves_flow_and_solids_across_outputs(self) -> None:
        """Cake, filtrate, and bypass reconstruct the inlet flow and solids rate."""
        unit, params, feed = self._press()
        outputs = unit_outlets(
            unit,
            None,
            {"feed": feed},
            {"polymer_dose": jnp.asarray(5.0), "belt_flow": jnp.asarray(25.0), "polymer_demand": jnp.asarray(1.0), "temperature_k": feed.temperature_k},
            params,
        )

        assert jnp.allclose(sum(stream.flow for stream in outputs.values()), feed.flow)
        solids_out = sum(stream.flow * stream.components[0] / 1e3 for stream in outputs.values())
        solids_in = feed.flow * feed.components[0] / 1e3
        assert jnp.allclose(solids_out, solids_in, rtol=1e-5)

    def test_press_responds_to_polymer_dose(self) -> None:
        """Higher polymer dose improves the synthetic capture and dryness response."""
        unit, params, feed = self._press()

        def output(dose: jax.Array):
            return unit_outlets(
                unit,
                None,
                {"feed": feed},
                {"polymer_dose": dose, "belt_flow": jnp.asarray(25.0), "polymer_demand": jnp.asarray(1.0), "temperature_k": feed.temperature_k},
                params,
            )

        low = output(jnp.asarray(0.0))
        high = output(jnp.asarray(10.0))
        assert high["cake"].components[0] > low["cake"].components[0]
        assert high["filtrate"].components[0] < low["filtrate"].components[0]
        def compiled_output(dose: jax.Array) -> jax.Array:
            return output(dose)["filtrate"].components[0]

        assert jnp.isfinite(jax.jit(compiled_output)(jnp.asarray(5.0)))

# ---------------------------------------------------------------------------
# Chemistry: Coagulation
# ---------------------------------------------------------------------------
class TestCoagulation:
    def test_optimal_dose_gives_peak_removal(self) -> None:
        params = CoagulationParams()
        feed_tss = jnp.array(100.0)
        turb = jnp.array(10.0)

        _, eta_opt = coagulate(feed_tss, turb, jnp.array(params.dose_opt_base), params)
        _, eta_low = coagulate(feed_tss, turb, jnp.array(params.dose_opt_base * 0.3), params)
        _, eta_high = coagulate(feed_tss, turb, jnp.array(params.dose_opt_base * 3.0), params)

        assert float(eta_opt) > float(eta_low)
        assert float(eta_opt) > float(eta_high)

    def test_effluent_less_than_feed(self) -> None:
        params = CoagulationParams()
        eff, eta = coagulate(jnp.array(100.0), jnp.array(10.0), jnp.array(30.0), params)
        assert float(eff) < 100.0
        assert float(eff) > 0.0

    def test_high_turbidity_shifts_optimal_dose(self) -> None:
        params = CoagulationParams()
        feed_tss = jnp.array(200.0)

        _, eta_low_turb = coagulate(feed_tss, jnp.array(5.0), jnp.array(30.0), params)
        _, eta_high_turb = coagulate(feed_tss, jnp.array(30.0), jnp.array(30.0), params)
        # At 30 mg/L dose and ref turbidity 10, the optimal dose is 30.
        # Higher turbidity shifts optimal dose higher, so 30 mg/L is underdose → less removal
        assert float(eta_high_turb) < float(eta_low_turb)

    def test_jit_compatible(self) -> None:
        params = CoagulationParams()
        def coagulate_fn(d: jax.Array):
            return coagulate(jnp.array(100.0), jnp.array(10.0), d, params)

        jit_coag = jax.jit(coagulate_fn)
        eff, eta = jit_coag(jnp.array(30.0))
        assert jnp.isfinite(eff)
        assert jnp.isfinite(eta)


# ---------------------------------------------------------------------------
# Unit model: ASM2d
# ---------------------------------------------------------------------------
class TestASM2dUnit:
    def test_reactions_output_shape(self) -> None:
        params = ASM2dParams()
        state = ASM2D_INFLUENT
        state = state.at[4].set(2500.0).at[5].set(150.0)
        state = state.at[7].set(0.0)  # anaerobic
        state = state.at[14].set(500.0).at[15].set(100.0).at[16].set(100.0)

        dc = reactions_asm2d(state, params)
        assert dc.shape == (N_COMPONENTS_ASM2D,)

    def test_anaerobic_pao_releases_phosphate(self) -> None:
        params = ASM2dParams()
        state = ASM2D_INFLUENT
        state = state.at[4].set(2500.0).at[5].set(150.0)
        state = state.at[7].set(0.0).at[8].set(0.0)  # anaerobic: no O2, no NO3
        state = state.at[14].set(500.0).at[15].set(50.0).at[16].set(150.0)
        state = state.at[13].set(2.0)  # low initial PO4

        dc = reactions_asm2d(state, params)
        # Under anaerobic conditions, PAOs release P → dS_PO4/dt > 0
        assert float(dc[13]) > 0.0

    def test_aerobic_pao_takes_up_phosphate(self) -> None:
        params = ASM2dParams()
        state = ASM2D_INFLUENT
        state = state.at[4].set(2500.0).at[5].set(150.0)
        state = state.at[7].set(4.0)  # aerobic
        state = state.at[14].set(500.0).at[15].set(200.0).at[16].set(50.0)
        state = state.at[13].set(10.0)  # high PO4 available for uptake

        dc = reactions_asm2d(state, params)
        # Under aerobic conditions with PHA and PO4 available, PP storage → dS_PO4/dt < 0
        assert float(dc[13]) < 0.0

    def test_default_influent_correct_size(self) -> None:
        inf = ASM2D_INFLUENT
        assert inf.shape == (N_COMPONENTS_ASM2D,)

    def test_jit_compatible(self) -> None:
        params = ASM2dParams()
        state = ASM2D_INFLUENT.at[4].set(2500.0).at[14].set(500.0)
        def reactions_fn(s: jax.Array):
            return reactions_asm2d(s, params)

        jit_rxn = jax.jit(reactions_fn)
        dc = jit_rxn(state)
        assert jnp.all(jnp.isfinite(dc))


# ---------------------------------------------------------------------------
# Benchmark helpers
# ---------------------------------------------------------------------------
def _run_benchmark_suite(
    make_fn: Callable,
    config: Any,
    action_dim: int,
    obs_dim: int,
    n_stability_steps: int = 100,
):
    """Shared test logic for all benchmarks: shapes, JIT, stability."""
    reset_fn, step_fn = make_fn(config)
    rng = jax.random.PRNGKey(42)

    # Reset
    state, obs = reset_fn(rng)
    assert obs.shape == (obs_dim,), f"obs shape {obs.shape} != ({obs_dim},)"

    # Step
    action = jnp.ones(action_dim) * 0.5
    rng, k = jax.random.split(rng)
    state2, obs2, reward, done, info = step_fn(state, action, k)
    assert obs2.shape == (obs_dim,)
    assert reward.shape == ()
    assert jnp.isfinite(reward)

    # JIT compile
    jit_step = jax.jit(step_fn)
    rng, k = jax.random.split(rng)
    state3, obs3, reward3, done3, info3 = jit_step(state, action, k)
    assert obs3.shape == (obs_dim,)
    assert jnp.isfinite(reward3)

    # Multi-step stability
    rng = jax.random.PRNGKey(99)
    state_s, obs_s = reset_fn(rng)
    reward_s = jnp.array(0.0)
    for _ in range(n_stability_steps):
        rng, k = jax.random.split(rng)
        state_s, obs_s, reward_s, _, _ = step_fn(state_s, action, k)
    assert jnp.all(jnp.isfinite(obs_s)), f"NaN in obs after {n_stability_steps} steps"
    assert jnp.isfinite(reward_s)


def test_bsm1_registry_selects_its_published_bound_environment() -> None:
    """The stable BSM1 name resolves to the x64 published bound benchmark."""
    entry = get_benchmark_entry("bsm1")

    assert entry.module == "process_control_benchmarks.bsm1.environment"
    assert entry.config_cls == "BSM1Config"
    assert entry.factory == "make_bsm1_environment"
    assert entry.provenance.kind is ProvenanceKind.PUBLISHED_REFERENCE_PLANT
    assert entry.requires_x64
    with jax.enable_x64(True):
        environment = create_environment(entry, {})
    assert isinstance(environment, BSM1Environment)


def test_h2s_registry_selects_its_identified_bound_environment() -> None:
    """Resolve H2S to the identified Flowsheet environment.

    The benchmark registry must construct its bound environment and carry
    real-plant provenance.
    """
    entry = get_benchmark_entry("h2s_scrubber")

    assert entry.module == "process_control_benchmarks.h2s_scrubber.environment"
    assert entry.config_cls == "H2SScrubberConfig"
    assert entry.factory == "make_h2s_scrubber_environment"
    assert entry.provenance.kind is ProvenanceKind.IDENTIFIED_REAL_PLANT
    environment = create_environment(entry, {})
    assert isinstance(environment, H2SScrubberEnvironment)
