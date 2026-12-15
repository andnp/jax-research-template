from collections.abc import Iterator

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from process_control.plants.activated_sludge import settled_state
from process_control.scenarios.tabular_influent import NO_RANDOMIZATION
from process_control.units.asmg1.schema import ASMG1_SCHEMA
from process_control_benchmarks.bsm1.model import OPEN_LOOP_LAYER_TSS
from process_control_benchmarks.bsm1_avn.config import BSM1AvNConfig
from process_control_benchmarks.bsm1_avn.environment import make_bsm1_avn_environment
from process_control_benchmarks.bsm1_avn.initial_state import BSM1AvNInitialState, avn_layout_with_carbon, seeded_reactors


@pytest.fixture
def float64() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


def test_bound_asmg1_nitrate_sensor_sums_nitrite_and_nitrate(float64: None) -> None:
    """
    The bound ASMG1 NOx sensor sums its distinct nitrite and nitrate states.
    """
    del float64
    layout = avn_layout_with_carbon()
    reactors = jnp.asarray(seeded_reactors(), dtype=jnp.float64)
    reactors = reactors.at[1, ASMG1_SCHEMA.index("s_no2")].set(3.0)
    reactors = reactors.at[1, ASMG1_SCHEMA.index("s_no3")].set(2.0)
    layer_tss = jnp.asarray(OPEN_LOOP_LAYER_TSS, dtype=jnp.float64)
    settler = settled_state(layout, reactors, layer_tss)["settler"]
    initial_state = BSM1AvNInitialState(
        np.asarray(reactors), np.asarray(layer_tss), np.asarray(settler), np.asarray(0.0)
    )
    environment = make_bsm1_avn_environment(
        BSM1AvNConfig(initial_state=initial_state, influent=NO_RANDOMIZATION, sensor_noise=False)
    )
    _, state = environment.reset(jax.random.key(0), environment.default_params())

    assert jnp.isclose(state.scenario_state.last_sensors["s_nox_2_controller"], 5.0)
