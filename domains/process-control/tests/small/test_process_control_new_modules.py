from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from process_control.benchmarks.anaerobic_digester import (
    AnaerobicDigesterConfig,
    make_anaerobic_digester_benchmark,
)
from process_control.benchmarks.combined_np import CombinedNPConfig, make_combined_np_benchmark
from process_control.benchmarks.drinking_water_train import (
    DrinkingWaterTrainConfig,
    make_drinking_water_train_benchmark,
)
from process_control.benchmarks.membrane_fouling import (
    MembraneFoulingConfig,
    make_membrane_fouling_benchmark,
)
from process_control.chemistry.coagulation import CoagulationParams, coagulate
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.feeds.asm2d_influent import ASM2D_INFLUENT
from process_control.fields import Phase, PrescribedContext
from process_control.streams import Stream
from process_control.units.anaerobic_digester import DigesterParams, DigesterState
from process_control.units.anaerobic_digester import reset as digester_reset
from process_control.units.anaerobic_digester import step as digester_step
from process_control.units.asm2d import N_COMPONENTS_ASM2D, ASM2dParams, reactions_asm2d
from process_control.units.contract import unit_outlets
from process_control.units.dewatering import DewateringParams, DewateringPress, DewateringState
from process_control.units.dewatering import reset as dw_reset
from process_control.units.dewatering import step as dw_step
from process_control.units.membrane import MembraneParams, MembraneState, compute_tmp
from process_control.units.membrane import reset as mem_reset
from process_control.units.membrane import step as mem_step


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
        assert jnp.isfinite(jax.jit(lambda dose: output(dose)["filtrate"].components[0])(jnp.asarray(5.0)))

    def test_polymer_increases_capture_and_dryness(self) -> None:
        params = DewateringParams()
        state = dw_reset(params, jax.random.PRNGKey(0))
        feed_tss = jnp.array(10000.0)
        q_feed = jnp.array(30.0)
        dt = jnp.array(0.05)

        _, dry_lo, filt_lo, _, _ = dw_step(state, feed_tss, q_feed, jnp.array(0.0), jnp.array(0.5), params, dt)
        _, dry_hi, filt_hi, _, _ = dw_step(state, feed_tss, q_feed, jnp.array(10.0), jnp.array(0.5), params, dt)

        assert float(dry_hi) > float(dry_lo)
        assert float(filt_hi) < float(filt_lo)

    def test_outputs_positive(self) -> None:
        params = DewateringParams()
        state = dw_reset(params, jax.random.PRNGKey(1))
        state2, dryness, filt_tss, q_filt, _ = dw_step(
            state, jnp.array(10000.0), jnp.array(30.0), jnp.array(5.0), jnp.array(0.5), params, jnp.array(0.05),
        )
        assert float(dryness) > 0.0
        assert float(filt_tss) >= 0.0
        assert float(q_filt) >= 0.0

    def test_cumulative_cake_increases(self) -> None:
        params = DewateringParams()
        state = dw_reset(params, jax.random.PRNGKey(2))
        state2, _, _, _, _ = dw_step(
            state, jnp.array(10000.0), jnp.array(30.0), jnp.array(5.0), jnp.array(0.5), params, jnp.array(0.05),
        )
        assert float(state2.cake_produced) > 0.0

    def test_jit_compatible(self) -> None:
        params = DewateringParams()
        state = dw_reset(params, jax.random.PRNGKey(3))
        def step_fn(s: DewateringState):
            return dw_step(s, jnp.array(10000.0), jnp.array(30.0), jnp.array(5.0), jnp.array(0.5), params, jnp.array(0.05))

        jit_step = jax.jit(step_fn)
        s2, dry, filt, q, _ = jit_step(state)
        assert jnp.isfinite(dry)

    def test_water_and_solids_mass_balance(self) -> None:
        """Cake + filtrate flow must reconstruct the actual throughput, and
        captured + lost solids must reconstruct solids fed in — catches the
        cake-volume formula silently destroying or creating mass."""
        params = DewateringParams()
        state = dw_reset(params, jax.random.PRNGKey(0))
        feed_tss = jnp.array(10000.0)
        q_feed = jnp.array(30.0)
        belt_speed = jnp.array(0.8)
        dt = jnp.array(0.05)

        new_state, dryness, filtrate_tss, q_filtrate, _ = dw_step(
            state, feed_tss, q_feed, jnp.array(5.0), belt_speed, params, dt,
        )

        q_actual = jnp.minimum(q_feed, belt_speed * params.max_throughput)
        cake_mass_flow = (new_state.cake_produced - state.cake_produced) / dt  # kg/h
        implied_q_cake = cake_mass_flow / (dryness * 1000.0)  # kg/h / (kg/m3)
        assert jnp.allclose(implied_q_cake + q_filtrate, q_actual, rtol=1e-5)

        solids_in = feed_tss * q_actual * dt / 1e3
        solids_lost = filtrate_tss * q_filtrate * dt / 1e3
        assert jnp.allclose((new_state.cake_produced - state.cake_produced) + solids_lost, solids_in, rtol=1e-5)


# ---------------------------------------------------------------------------
# Unit model: Membrane
# ---------------------------------------------------------------------------
class TestMembraneUnit:
    def test_fouling_increases_tmp(self) -> None:
        params = MembraneParams()
        state = mem_reset(params, jax.random.PRNGKey(0))
        flux = jnp.array(0.03)
        air = jnp.array(0.0)
        dt = jnp.array(0.01)

        tmp_before = float(compute_tmp(flux / 3600.0, state, params))

        state2, tmp_after, _, _, _, _ = mem_step(state, jnp.array(50.0), flux, air, jnp.array(0.0), params, dt)
        assert float(tmp_after) > tmp_before

    def test_backwash_reduces_reversible_fouling(self) -> None:
        params = MembraneParams()
        state = mem_reset(params, jax.random.PRNGKey(1))
        dt = jnp.array(0.01)

        # Accumulate fouling
        for _ in range(50):
            state, _, _, _, _, _ = mem_step(state, jnp.array(50.0), jnp.array(0.03), jnp.array(0.0), jnp.array(0.0), params, dt)

        r_rev_before = float(state.r_reversible)
        assert r_rev_before > 0.0

        # Backwash
        state_bw, _, _, _, _, _ = mem_step(state, jnp.array(50.0), jnp.array(0.03), jnp.array(0.0), jnp.array(1.0), params, dt)
        assert float(state_bw.r_reversible) < r_rev_before

    def test_air_scour_slows_fouling(self) -> None:
        params = MembraneParams()
        dt = jnp.array(0.01)

        state_no_air = mem_reset(params, jax.random.PRNGKey(2))
        state_air = mem_reset(params, jax.random.PRNGKey(2))

        for _ in range(20):
            state_no_air, _, _, _, _, _ = mem_step(state_no_air, jnp.array(50.0), jnp.array(0.03), jnp.array(0.0), jnp.array(0.0), params, dt)
            state_air, _, _, _, _, _ = mem_step(state_air, jnp.array(50.0), jnp.array(0.03), jnp.array(1.0), jnp.array(0.0), params, dt)

        assert float(state_air.r_reversible) < float(state_no_air.r_reversible)

    def test_permeate_tss_much_lower_than_feed(self) -> None:
        params = MembraneParams()
        state = mem_reset(params, jax.random.PRNGKey(3))
        _, _, perm_tss, _, _, _ = mem_step(state, jnp.array(50.0), jnp.array(0.03), jnp.array(0.5), jnp.array(0.0), params, jnp.array(0.01))
        assert float(perm_tss) < 1.0  # 99.9% rejection

    def test_jit_compatible(self) -> None:
        params = MembraneParams()
        state = mem_reset(params, jax.random.PRNGKey(4))
        def step_fn(s: MembraneState):
            return mem_step(s, jnp.array(50.0), jnp.array(0.03), jnp.array(0.5), jnp.array(0.0), params, jnp.array(0.01))

        jit_step = jax.jit(step_fn)
        s2, tmp, pt, q, backwash_started, cip_started = jit_step(state)
        assert jnp.isfinite(tmp)
        assert not backwash_started
        assert not cip_started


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
# Unit model: Anaerobic Digester
# ---------------------------------------------------------------------------
class TestDigesterUnit:
    def test_biogas_production_positive(self) -> None:
        params = DigesterParams()
        state = digester_reset(30000.0, params, jax.random.PRNGKey(0))
        state2, q_biogas, ch4_frac, ph = digester_step(
            state, jnp.array(30000.0), jnp.array(150.0), jnp.array(35.0), params, jnp.array(0.04167),
        )
        assert float(q_biogas) > 0.0

    def test_ch4_fraction_in_range(self) -> None:
        params = DigesterParams()
        state = digester_reset(30000.0, params, jax.random.PRNGKey(1))
        _, _, ch4_frac, _ = digester_step(
            state, jnp.array(30000.0), jnp.array(150.0), jnp.array(35.0), params, jnp.array(0.04167),
        )
        assert 0.3 < float(ch4_frac) < 0.9

    def test_ph_in_operating_range(self) -> None:
        params = DigesterParams()
        state = digester_reset(30000.0, params, jax.random.PRNGKey(2))
        _, _, _, ph = digester_step(
            state, jnp.array(30000.0), jnp.array(150.0), jnp.array(35.0), params, jnp.array(0.04167),
        )
        assert 5.0 < float(ph) < 9.0

    def test_vfa_stays_controlled_at_steady_feed(self) -> None:
        params = DigesterParams()
        state = digester_reset(30000.0, params, jax.random.PRNGKey(3))
        dt = jnp.array(0.04167)
        for _ in range(100):
            state, _, _, _ = digester_step(state, jnp.array(30000.0), jnp.array(150.0), jnp.array(35.0), params, dt)
        assert float(state.s_vfa) < 2000.0

    def test_jit_compatible(self) -> None:
        params = DigesterParams()
        state = digester_reset(30000.0, params, jax.random.PRNGKey(4))
        def step_fn(s: DigesterState):
            return digester_step(s, jnp.array(30000.0), jnp.array(150.0), jnp.array(35.0), params, jnp.array(0.04167))

        jit_step = jax.jit(step_fn)
        s2, qb, ch4, ph = jit_step(state)
        assert jnp.isfinite(qb)
        assert jnp.isfinite(ph)


def _digester_cod_pool(s: DigesterState) -> jax.Array:
    # CO2 carries no COD; every other tracked pool is mg-COD/L.
    return s.x_substrate + s.x_biomass + s.x_inert + s.s_vfa + s.s_ch4


class TestDigesterCODConservation:
    def test_cod_balance_over_multiple_steps(self) -> None:
        """Input COD equals effluent + CH4-COD vented + storage change, within numerical tolerance."""
        params = DigesterParams()
        state = digester_reset(30000.0, params, jax.random.PRNGKey(5))
        dt = jnp.array(0.04167)
        feed_cod = jnp.array(30000.0)
        q_feed = jnp.array(125.0)
        temperature = jnp.array(35.0)
        dilution = q_feed / params.volume

        pool_before = _digester_cod_pool(state)

        def body(state: DigesterState, _step: None):
            pool_start = _digester_cod_pool(state)
            state, q_biogas, ch4_frac, _ = digester_step(state, feed_cod, q_feed, temperature, params, dt)
            ch4_vol = q_biogas * ch4_frac * dt
            return state, (dilution * (feed_cod - pool_start) * dt, ch4_vol * 1000.0 / 22.4 * 64.0 / params.volume)

        state, (net_dilution, ch4_cod_out) = jax.lax.scan(body, state, None, length=200)
        net_dilution_total = net_dilution.sum()
        ch4_cod_out_total = ch4_cod_out.sum()

        delta_storage = _digester_cod_pool(state) - pool_before
        residual = net_dilution_total - ch4_cod_out_total - delta_storage
        assert abs(float(residual)) < 0.01 * abs(float(net_dilution_total))

    def test_organic_overload_drops_ph(self) -> None:
        """A hydraulic/organic overload accumulates VFA and drops pH (acid-crash failure mode)."""
        params = DigesterParams()
        state = digester_reset(30000.0, params, jax.random.PRNGKey(6))
        dt = jnp.array(0.04167)
        feed_cod = jnp.array(30000.0)
        temperature = jnp.array(35.0)

        def run(state: DigesterState, q_feed: float, n_steps: int):
            def body(state: DigesterState, _step: None):
                state, _, _, ph = digester_step(state, feed_cod, jnp.array(q_feed), temperature, params, dt)
                return state, ph

            return jax.lax.scan(body, state, None, length=n_steps)

        state, baseline_ph = run(state, 125.0, 24 * 10)
        ph_baseline = baseline_ph[-1]

        # dilution rate far exceeds mu_max -> washout + VFA accumulation
        _, overload_ph = run(state, 1500.0, 120)
        ph_overload = overload_ph[-1]

        assert float(ph_overload) < float(ph_baseline) - 0.5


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


# ---------------------------------------------------------------------------
# Benchmark: Membrane Fouling (3D action, 7D obs)
# ---------------------------------------------------------------------------
class TestMembraneFoulingBenchmark:
    def test_shapes_jit_stability(self) -> None:
        _run_benchmark_suite(make_membrane_fouling_benchmark, MembraneFoulingConfig(), action_dim=3, obs_dim=7)


# ---------------------------------------------------------------------------
# Benchmark: Anaerobic Digester (2D action, 7D obs)
# ---------------------------------------------------------------------------
class TestAnaerobicDigesterBenchmark:
    def test_shapes_jit_stability(self) -> None:
        _run_benchmark_suite(make_anaerobic_digester_benchmark, AnaerobicDigesterConfig(), action_dim=2, obs_dim=7)


# ---------------------------------------------------------------------------
# Benchmark: Drinking Water Train (3D action, 8D obs)
# ---------------------------------------------------------------------------
class TestDrinkingWaterTrainBenchmark:
    def test_shapes_jit_stability(self) -> None:
        _run_benchmark_suite(make_drinking_water_train_benchmark, DrinkingWaterTrainConfig(), action_dim=3, obs_dim=8)


# ---------------------------------------------------------------------------
# Benchmark: Combined N+P (4D action, 9D obs)
# ---------------------------------------------------------------------------
class TestCombinedNPBenchmark:
    def test_shapes_jit_stability(self) -> None:
        _run_benchmark_suite(make_combined_np_benchmark, CombinedNPConfig(), action_dim=4, obs_dim=9)

    def test_flowsheet_exposes_effluent_and_recycle_results(self) -> None:
        """One coupled plant step returns bounded effluent, successful integration and finite cost."""
        reset_fn, step_fn = make_combined_np_benchmark(CombinedNPConfig())
        state, _ = reset_fn(jax.random.PRNGKey(7))
        _, observation, reward, done, info = step_fn(
            state, jnp.array([0.4, 0.3, 0.1, 0.2]), jax.random.PRNGKey(8)
        )

        assert not bool(done)
        assert int(info["integration_status"]) == 0
        assert observation.shape == (9,)
        assert bool(jnp.isfinite(reward))
        assert bool(jnp.all(jnp.isfinite(jnp.array([info["po4_eff"], info["nh4_eff"], info["no3_eff"]]))))
