"""Assembly tests for the ASMG1 activated-sludge biology bundle."""

from dataclasses import replace

import jax
import jax.numpy as jnp
from process_control.benchmarks.bsm1 import BSM1Config, Observation, make_bsm1_benchmark_with_layout
from process_control.control_slots.loop import Loop
from process_control.control_slots.sources import Fixed, Source
from process_control.plants.activated_sludge import BSM1_LAYOUT, ActivatedSludgeLayout
from process_control.scenarios.tabular_influent import NO_RANDOMIZATION
from process_control.units.asmg1.biology import asmg1_biology
from process_control.units.asmg1.gas_exchange import asmg1_gas_exchanges
from process_control.units.asmg1.schema import ASMG1_SCHEMA


def test_asmg1_assembles_in_bsm1_and_sums_two_component_nox():
    """
    Guo (2014), Appendix F, p. 191, defines nitrate and nitrite as distinct states in aggregate NOx.
    """
    initial = [0.0] * len(ASMG1_SCHEMA.names)
    initial[ASMG1_SCHEMA.index("s_no3")] = 2.0
    initial[ASMG1_SCHEMA.index("s_no2")] = 3.0
    initial[ASMG1_SCHEMA.index("s_n2o")] = 100.0
    initial[ASMG1_SCHEMA.index("x_i")] = 10.0
    reactors = tuple(tuple(initial) for _ in range(5))
    layout = ActivatedSludgeLayout(
        volumes=(1e9,) * len(BSM1_LAYOUT.volumes),
        biology=asmg1_biology(),
        aeration=BSM1_LAYOUT.aeration,
        aeration_params=BSM1_LAYOUT.aeration_params,
        context=BSM1_LAYOUT.context,
        projection=BSM1_LAYOUT.projection,
        settler=BSM1_LAYOUT.settler,
        particulates=BSM1_LAYOUT.particulates,
        additional_exchanges=asmg1_gas_exchanges(),
    )
    drives: dict[str, Source | Loop] = {
        name: Fixed(0.0) for name in ("kla_1", "kla_2", "kla_3", "kla_4", "kla_5", "q_a", "q_r", "q_w")
    }
    config = BSM1Config(
        drives=drives,
        drive_sensors={},
        initial_reactors=reactors,
        initial_layer_tss=(0.0,) * 10,
        observations=(Observation("s_nox_2", 1.0),),
        influent=replace(NO_RANDOMIZATION, profile_weights=(1.0, 0.0, 0.0, 0.0)),
        control_interval=0.01,
        intervals_per_step=1,
        substeps=1,
    )

    with jax.enable_x64(True):
        reset, step = make_bsm1_benchmark_with_layout(config, layout)
        state, observation = reset(jax.random.key(0))
        end, _, _, _, _ = step(state, jnp.zeros((0,)), jax.random.key(1))

    assert state.plant["reactor_2"].shape == (len(ASMG1_SCHEMA.names),)
    assert jnp.allclose(observation, jnp.array([5.0]))
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(end))
    assert state.handles["kla_1"] == state.handles["kla_2"] == 0.0

    initial_n2o = state.plant["reactor_1"][ASMG1_SCHEMA.index("s_n2o")]
    final_n2o = end.plant["reactor_1"][ASMG1_SCHEMA.index("s_n2o")]
    floor_per_hour = 3.5 / 24.0
    flow_per_hour = 18446.0 / 24.0
    total_rate = floor_per_hour + flow_per_hour / layout.volumes[0]
    dt = config.control_interval * config.intervals_per_step
    scaled_time = total_rate * dt
    rk4_decay = 1.0 - scaled_time + scaled_time**2 / 2.0 - scaled_time**3 / 6.0 + scaled_time**4 / 24.0
    saturation = asmg1_gas_exchanges()[0][0].saturation(jnp.array(15.0))
    equilibrium = floor_per_hour * saturation / total_rate
    expected_n2o = equilibrium + (initial_n2o - equilibrium) * rk4_decay

    assert final_n2o < initial_n2o
    assert jnp.isclose(final_n2o, expected_n2o, rtol=1e-5, atol=1e-5)
