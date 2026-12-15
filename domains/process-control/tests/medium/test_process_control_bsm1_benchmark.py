import dataclasses
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import override

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from process_control.benchmarks.bsm1 import (
    BSM1_OPEN_LOOP_REACTORS,
    HANDLE_LIMITS,
    BSM1Config,
    BSM1Scorer,
    BSM1State,
    BSM1StateExtension,
    Observation,
    SeasonalTemperature,
    bsm1_aerated_drives,
    make_bsm1_benchmark,
    make_bsm1_benchmark_with_layout,
)
from process_control.benchmarks.bsm1_measurements import PlantSnapshot
from process_control.binding import NamedAccess
from process_control.components import ComponentSchema
from process_control.control_slots.modulator import DutyCycle, Modulator
from process_control.control_slots.sources import Fixed, Open
from process_control.plants.activated_sludge import BSM1_LAYOUT, ActivatedSludgeLayout
from process_control.plants.biology import BIOLOGY_QUALITIES, ActivatedSludgeBiology
from process_control.scenarios.tabular_influent import NO_RANDOMIZATION
from process_control.units.asm1 import ASM1_SCHEMA

CONSTANT_INFLUENT = dataclasses.replace(NO_RANDOMIZATION, profile_weights=(1.0, 0.0, 0.0, 0.0))
QUANTITIES = ("oxygen_3", "oxygen_5", "s_nox_2", "s_nh_5", "effluent_s_nh", "mlss", "underflow_tss", "blanket_height")
# Exact observations, so tests read the plant rather than one noise realisation.
IDEAL = tuple(Observation(quantity, 1.0) for quantity in QUANTITIES)
STEPS_PER_DAY = 96
Q_W = 385.0 / 24.0
KLA_MAX = HANDLE_LIMITS["kla_5"][1]

type Rollout = tuple[BSM1State, tuple[jax.Array, jax.Array, dict[str, jax.Array]]]
Q_W_MAX = HANDLE_LIMITS["q_w"][1]


@dataclass(frozen=True)
class NoOpKinetics:
    @property
    def access(self) -> NamedAccess:
        return NamedAccess()

    def rates(self, reads: jax.Array, temperature_k: jax.Array, params: None):
        return jnp.zeros((*reads.shape[:-1], 0))


@dataclass(frozen=True)
class CountingExtension(BSM1StateExtension):
    @override
    def reset(self, snapshot: PlantSnapshot):
        del snapshot
        return {"steps": jnp.zeros(()), "time": jnp.zeros(()), "flow": jnp.zeros(())}

    @override
    def advance(self, state: dict[str, jax.Array], record: Mapping[str, jax.Array], time: jax.Array, dt: jax.Array):
        return {"steps": state["steps"] + 1, "time": time + dt, "flow": record["effluent_flow"]}


@dataclass(frozen=True)
class FixedScorer(BSM1Scorer):
    @override
    def score(
        self,
        record: Mapping[str, jax.Array],
        start: BSM1State,
        end: BSM1State,
        info: Mapping[str, jax.Array],
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        del record, start, end
        return jnp.asarray(-3.5), {"custom_metric": info["effluent_flow"]}


def _toy_influent(components: np.ndarray) -> np.ndarray:
    return np.stack((components[..., 7], components[..., 9], components[..., 8], np.zeros_like(components[..., 8])), axis=-1)


@pytest.fixture(scope="module", autouse=True)
def float64() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


def _rollout(config: BSM1Config, actions: jax.Array, steps: int = STEPS_PER_DAY, states: BSM1State | None = None) -> Rollout:
    """Roll the benchmark out once per row of `actions` from one reset, or from each of `states`."""
    reset, step = make_bsm1_benchmark(config)
    if states is None:
        state, _ = reset(jax.random.key(0))
        states = _batched(state, actions.shape[0])
    keys = jax.random.split(jax.random.key(1), steps)

    def run(action: jax.Array, start: BSM1State):
        def body(state: BSM1State, key: jax.Array):
            state, observation, reward, _, info = step(state, action, key)
            return state, (observation, reward, info)

        return jax.lax.scan(body, start, keys)

    return jax.jit(jax.vmap(run))(actions, states)


def _batched(state: BSM1State, size: int) -> BSM1State:
    def stack(leaf: jax.Array) -> jax.Array:
        return jnp.stack([leaf] * size)

    return jax.tree.map(stack, state)


def _pair(first: jax.Array, second: jax.Array) -> jax.Array:
    return jnp.stack([first, second])


def _observed(observations: jax.Array, quantity: str) -> jax.Array:
    return observations[..., QUANTITIES.index(quantity)]


class TestReset:
    def test_starts_at_the_open_loop_steady_state(self) -> None:
        """Reset observes the Table 6 plant, as float32, identically for the same key."""
        reset, _ = make_bsm1_benchmark(BSM1Config(observations=IDEAL))
        _, observation = reset(jax.random.key(0))
        _, again = reset(jax.random.key(0))

        assert observation.dtype == jnp.float32
        assert observation.shape == (len(QUANTITIES),)
        assert jnp.allclose(_observed(observation, "oxygen_5"), BSM1_OPEN_LOOP_REACTORS[4][7], rtol=1e-4)
        assert jnp.array_equal(observation, again)

    def test_optional_extension_state_tracks_interval_records(self) -> None:
        """
        An extension initializes at reset and advances once with each completed interval.
        """
        config = BSM1Config(
            observations=IDEAL,
            influent=CONSTANT_INFLUENT,
            state_extension=CountingExtension(),
            intervals_per_step=1,
            substeps=1,
        )
        reset, step = make_bsm1_benchmark(config)
        state, _ = reset(jax.random.key(0))
        assert state.extension_state == {"steps": jnp.zeros(()), "time": jnp.zeros(()), "flow": jnp.zeros(())}

        end, _, _, _, info = step(state, jnp.zeros(3), jax.random.key(1))

        assert end.extension_state["steps"] == 1
        assert end.extension_state["time"] == state.time + config.control_interval
        assert end.extension_state["flow"] == info["effluent_flow"]

    def test_custom_scorer_replaces_reward_and_adds_info(self) -> None:
        """
        A custom benchmark scorer supplies its reward while standard BSM1 metrics remain available.
        """
        config = BSM1Config(
            observations=IDEAL,
            influent=CONSTANT_INFLUENT,
            scorer=FixedScorer(),
            intervals_per_step=1,
            substeps=1,
        )
        reset, step = make_bsm1_benchmark(config)
        state, _ = reset(jax.random.key(0))

        _, _, reward, _, info = step(state, jnp.zeros(3), jax.random.key(1))

        assert reward == -3.5
        assert info["custom_metric"] == info["effluent_flow"]
        assert "effluent_quality" in info

    def test_duty_cycle_holds_do_integrals_and_ramps_blower_down(self) -> None:
        """
        An off interval freezes aerobic PI integrals while the existing actuator ramps toward zero.
        """
        drives, drive_sensors, measurement_sources = bsm1_aerated_drives(Fixed(2.0))
        drives.update(q_a=Fixed(0.0), q_r=Fixed(18446.0 / 24.0), q_w=Fixed(0.0))
        drive_sensors.pop("q_a")
        config = BSM1Config(
            drives=drives,
            drive_sensors=drive_sensors,
            measurement_sources=measurement_sources,
            observations=IDEAL,
            influent=CONSTANT_INFLUENT,
            modulators=(Modulator(("kla_3", "kla_4", "kla_5"), DutyCycle(24.0 / 60.0), Open("aerated_fraction", 0.3, 1.0)),),
            intervals_per_step=1,
            substeps=1,
        )
        reset, step = make_bsm1_benchmark(config)
        state, _ = reset(jax.random.key(0))
        state = dataclasses.replace(state, time=jnp.asarray(10.0 / 60.0))

        end, _, _, _, _ = step(state, jnp.array([0.3]), jax.random.key(1))

        for handle in ("kla_3", "kla_4", "kla_5"):
            assert end.controllers[handle].integral == state.controllers[handle].integral
            assert end.handles[handle] < state.handles[handle]

    def test_bsm1_assembles_with_a_toy_biology(self) -> None:
        """The BSM1 plant maps toy feed data and observes NOx summed from nitrate plus nitrite."""
        schema = ComponentSchema(
            names=("s_o", "s_nh", "s_no3", "s_no2"),
            particulate=(False, False, False, False),
            tss_factor=(0.0, 0.0, 0.0, 0.0),
            bases=(ASM1_SCHEMA.bases[7], ASM1_SCHEMA.bases[9], ASM1_SCHEMA.bases[8], ASM1_SCHEMA.bases[8]),
        )
        matrix = jnp.zeros((4, len(BIOLOGY_QUALITIES)))
        matrix = matrix.at[1, 5].set(1.0).at[2, 6].set(1.0).at[3, 6].set(1.0)
        biology = ActivatedSludgeBiology(schema, NoOpKinetics(), None, lambda _: matrix, "s_o", _toy_influent)
        layout = ActivatedSludgeLayout(
            volumes=BSM1_LAYOUT.volumes,
            biology=biology,
            aeration=BSM1_LAYOUT.aeration,
            aeration_params=BSM1_LAYOUT.aeration_params,
            context=BSM1_LAYOUT.context,
            projection=BSM1_LAYOUT.projection,
            settler=BSM1_LAYOUT.settler,
            particulates=BSM1_LAYOUT.particulates,
        )
        initial = tuple((2.0, 1.0, 3.0, 4.0) for _ in range(5))
        no_randomization = dataclasses.replace(NO_RANDOMIZATION, profile_weights=(1.0, 0.0, 0.0, 0.0))
        config = BSM1Config(
            initial_reactors=initial,
            initial_layer_tss=(0.0,) * 10,
            observations=(Observation("s_nox_2", 20.0),),
            influent=no_randomization,
            intervals_per_step=1,
            substeps=1,
        )

        reset, step = make_bsm1_benchmark_with_layout(config, layout)
        state, observation = reset(jax.random.key(0))
        end, next_observation, reward, _, _ = step(state, jnp.zeros(3), jax.random.key(1))

        assert jnp.allclose(observation, jnp.array([0.35]))
        assert state.plant["reactor_1"].shape == (4,)
        assert end.plant["settler"].shape == (10, 4)
        assert next_observation.shape == (1,)
        assert jnp.isfinite(reward)

    def test_needs_float64(self) -> None:
        """Building the benchmark in float32 is refused rather than silently stalling the slow states."""
        with jax.enable_x64(False), pytest.raises(RuntimeError, match="float64"):
            make_bsm1_benchmark(BSM1Config())


class TestTimeScales:
    def test_agent_steps_compose_control_intervals(self) -> None:
        """Fifteen one-interval agent steps advance the plant exactly like one fifteen-interval step."""
        action = jnp.array([[12.0, 4.0, Q_W]])
        fine = BSM1Config(observations=IDEAL, influent=CONSTANT_INFLUENT, intervals_per_step=1)
        coarse = dataclasses.replace(fine, intervals_per_step=15)

        fine_end, _ = _rollout(fine, action, steps=15)
        coarse_end, _ = _rollout(coarse, action, steps=1)

        assert all(jnp.allclose(fine_end.plant[name], coarse_end.plant[name], rtol=1e-9) for name in fine_end.plant)


class TestTemperature:
    def test_seasonal_episodes_start_at_random_times_of_year(self) -> None:
        """Seasonal episodes draw their phase per reset, so rollouts cover the annual range."""
        reset, _ = make_bsm1_benchmark(BSM1Config(temperature=SeasonalTemperature()))
        phases = jnp.array([reset(jax.random.key(seed))[0].temperature_phase for seed in range(8)])

        assert jnp.unique(phases).size == 8
        assert jnp.all((phases >= 0.0) & (phases < 1.0))

    def test_fixed_phase_sets_the_starting_temperature(self) -> None:
        """A configured phase starts every episode at the same point of the annual cycle."""
        reset, step = make_bsm1_benchmark(BSM1Config(temperature=SeasonalTemperature(phase=0.25)))
        state, _ = reset(jax.random.key(5))
        _, _, _, _, info = step(state, jnp.array([10.0, 3.5, Q_W]), jax.random.key(6))

        assert jnp.allclose(info["temperature"], 20.0, atol=1e-3)
