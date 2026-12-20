"""G7 fault mutations implemented through the build adapter."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import jax

from process_control.acceptance.adapter import Build, PyTree, Step
from process_control.acceptance.report import GateResult, Verdict, unavailable

GATE = "G7 fault injection"


@dataclass(frozen=True, slots=True)
class FaultMutation[BuildT]:
    """A named transform that returns a faulted build."""

    name: str
    transform: Callable[[BuildT], BuildT]


@dataclass(frozen=True, slots=True)
class FaultInput[ExogenousT]:
    """G7 mutations applied to the configured build and checked against its other gates."""

    mutations: Sequence[FaultMutation[Build[ExogenousT]]]


@dataclass(frozen=True, slots=True)
class _SensorBuild[ExogenousT]:
    build: Build[ExogenousT]
    sensor: str
    scale: float
    offset: float

    def __post_init__(self) -> None:
        if self.sensor not in self.build.sensor_units:
            raise ValueError(f"unknown fault sensor {self.sensor!r}")

    @property
    def sensor_units(self) -> Mapping[str, str]:
        return self.build.sensor_units

    @property
    def transfer_units(self) -> Mapping[str, str]:
        return self.build.transfer_units

    def initial_state(self, params: jax.Array, initial: Mapping[str, jax.Array]) -> PyTree:
        return self.build.initial_state(params, initial)

    def inventories(self, state: PyTree) -> Mapping[str, jax.Array]:
        return self.build.inventories(state)

    def _fault_sensors(self, sensors: Mapping[str, jax.Array]) -> dict[str, jax.Array]:
        return {
            **sensors,
            self.sensor: sensors[self.sensor] * self.scale + self.offset,
        }

    def sensors(self, state: PyTree) -> Mapping[str, jax.Array]:
        return self._fault_sensors(self.build.sensors(state))

    def compile(self, params: jax.Array) -> Callable[[PyTree, Mapping[str, jax.Array], ExogenousT, jax.Array], Step]:
        transition = self.build.compile(params)

        def faulted(state: PyTree, action: Mapping[str, jax.Array], exogenous: ExogenousT, key: jax.Array) -> Step:
            step = transition(state, action, exogenous, key)
            return Step(step.state, self._fault_sensors(step.sensors), step.transfers, step.status)

        return faulted


@dataclass(frozen=True, slots=True)
class _TransferBuild[ExogenousT]:
    build: Build[ExogenousT]
    transfer: str
    scale: float

    def __post_init__(self) -> None:
        if self.transfer not in self.build.transfer_units:
            raise ValueError(f"unknown fault transfer {self.transfer!r}")

    @property
    def sensor_units(self) -> Mapping[str, str]:
        return self.build.sensor_units

    @property
    def transfer_units(self) -> Mapping[str, str]:
        return self.build.transfer_units

    def initial_state(self, params: jax.Array, initial: Mapping[str, jax.Array]) -> PyTree:
        return self.build.initial_state(params, initial)

    def sensors(self, state: PyTree) -> Mapping[str, jax.Array]:
        return self.build.sensors(state)

    def inventories(self, state: PyTree) -> Mapping[str, jax.Array]:
        return self.build.inventories(state)

    def compile(self, params: jax.Array) -> Callable[[PyTree, Mapping[str, jax.Array], ExogenousT, jax.Array], Step]:
        transition = self.build.compile(params)

        def faulted(state: PyTree, action: Mapping[str, jax.Array], exogenous: ExogenousT, key: jax.Array) -> Step:
            step = transition(state, action, exogenous, key)
            return Step(step.state, step.sensors, {**step.transfers, self.transfer: step.transfers[self.transfer] * self.scale}, step.status)

        return faulted


@dataclass(frozen=True, slots=True)
class _FeedbackBuild[ExogenousT]:
    build: Build[ExogenousT]
    sensor: str
    action_name: str

    def __post_init__(self) -> None:
        if self.sensor not in self.build.sensor_units:
            raise ValueError(f"unknown fault sensor {self.sensor!r}")

    @property
    def sensor_units(self) -> Mapping[str, str]:
        return self.build.sensor_units

    @property
    def transfer_units(self) -> Mapping[str, str]:
        return self.build.transfer_units

    def initial_state(self, params: jax.Array, initial: Mapping[str, jax.Array]) -> PyTree:
        return self.build.initial_state(params, initial)

    def sensors(self, state: PyTree) -> Mapping[str, jax.Array]:
        return self.build.sensors(state)

    def inventories(self, state: PyTree) -> Mapping[str, jax.Array]:
        return self.build.inventories(state)

    def compile(self, params: jax.Array) -> Callable[[PyTree, Mapping[str, jax.Array], ExogenousT, jax.Array], Step]:
        transition = self.build.compile(params)

        def faulted(state: PyTree, action: Mapping[str, jax.Array], exogenous: ExogenousT, key: jax.Array) -> Step:
            if self.action_name not in action:
                raise ValueError(f"unknown fault action {self.action_name!r}")
            sensor_value = self.build.sensors(state)[self.sensor]
            if sensor_value.shape != action[self.action_name].shape:
                raise ValueError(f"fault sensor {self.sensor!r} and action {self.action_name!r} must have the same shape")
            faulted_action = {**action, self.action_name: sensor_value}
            return transition(state, faulted_action, exogenous, key)

        return faulted


@dataclass(frozen=True, slots=True)
class _ShiftedSensorBuild[ExogenousT]:
    build: Build[ExogenousT]
    sensor: str

    def __post_init__(self) -> None:
        if self.sensor not in self.build.sensor_units:
            raise ValueError(f"unknown fault sensor {self.sensor!r}")

    @property
    def sensor_units(self) -> Mapping[str, str]:
        return self.build.sensor_units

    @property
    def transfer_units(self) -> Mapping[str, str]:
        return self.build.transfer_units

    def initial_state(self, params: jax.Array, initial: Mapping[str, jax.Array]) -> tuple[PyTree, jax.Array]:
        state = self.build.initial_state(params, initial)
        return state, self.build.sensors(state)[self.sensor]

    def _fault_sensors(self, state: PyTree, delayed: jax.Array) -> dict[str, jax.Array]:
        return {**self.build.sensors(state), self.sensor: delayed}

    def sensors(self, state: tuple[PyTree, jax.Array]) -> Mapping[str, jax.Array]:
        return self._fault_sensors(*state)

    def inventories(self, state: tuple[PyTree, jax.Array]) -> Mapping[str, jax.Array]:
        return self.build.inventories(state[0])

    def compile(self, params: jax.Array) -> Callable[[tuple[PyTree, jax.Array], Mapping[str, jax.Array], ExogenousT, jax.Array], Step]:
        transition = self.build.compile(params)

        def faulted(
            state: tuple[PyTree, jax.Array],
            action: Mapping[str, jax.Array],
            exogenous: ExogenousT,
            key: jax.Array,
        ) -> Step:
            inner_state, delayed = state
            step = transition(inner_state, action, exogenous, key)
            sensors = {**step.sensors, self.sensor: delayed}
            return Step((step.state, step.sensors[self.sensor]), sensors, step.transfers, step.status)

        return faulted


def sensor_gain[ExogenousT](
    build: Build[ExogenousT], sensor: str, factor: float
) -> FaultMutation[Build[ExogenousT]]:
    """Scale one sensor reading by a gain."""
    if sensor not in build.sensor_units:
        raise ValueError(f"unknown fault sensor {sensor!r}")
    return FaultMutation(
        f"sensor gain {sensor} x {factor:g}", lambda candidate: _SensorBuild(candidate, sensor, factor, 0.0)
    )


def sensor_offset[ExogenousT](
    build: Build[ExogenousT], sensor: str, offset: float
) -> FaultMutation[Build[ExogenousT]]:
    """Add an offset to one sensor reading."""
    if sensor not in build.sensor_units:
        raise ValueError(f"unknown fault sensor {sensor!r}")
    return FaultMutation(
        f"sensor offset {sensor} by {offset:g}", lambda candidate: _SensorBuild(candidate, sensor, 1.0, offset)
    )


def transfer_sign[ExogenousT](
    build: Build[ExogenousT], transfer: str
) -> FaultMutation[Build[ExogenousT]]:
    """Reverse the sign of one integrated transfer."""
    if transfer not in build.transfer_units:
        raise ValueError(f"unknown fault transfer {transfer!r}")
    return FaultMutation(f"transfer sign flipped {transfer}", lambda candidate: _TransferBuild(candidate, transfer, -1.0))


def drop_spill[ExogenousT](
    build: Build[ExogenousT], transfer: str
) -> FaultMutation[Build[ExogenousT]]:
    """Drop one integrated spill transfer."""
    if transfer not in build.transfer_units:
        raise ValueError(f"unknown fault spill transfer {transfer!r}")
    return FaultMutation(f"spill dropped {transfer}", lambda candidate: _TransferBuild(candidate, transfer, 0.0))


def sensor_to_action[ExogenousT](
    build: Build[ExogenousT], sensor: str, action: str
) -> FaultMutation[Build[ExogenousT]]:
    """Feed a sensor reading into the named transition action."""
    if sensor not in build.sensor_units:
        raise ValueError(f"unknown fault sensor {sensor!r}")
    return FaultMutation(
        f"sensor {sensor} feeds action {action}", lambda candidate: _FeedbackBuild(candidate, sensor, action)
    )


def shift_sensor_boundary[ExogenousT](
    build: Build[ExogenousT], sensor: str
) -> FaultMutation[Build[ExogenousT]]:
    """Delay one sensor's reported boundary values by one interval."""
    if sensor not in build.sensor_units:
        raise ValueError(f"unknown fault sensor {sensor!r}")
    return FaultMutation(f"boundary shifted for {sensor}", lambda candidate: _ShiftedSensorBuild(candidate, sensor))


def fault_injection[BuildT](
    mutations: Sequence[FaultMutation[BuildT]],
    *,
    reference: Sequence[GateResult],
    outcomes: Mapping[str, Sequence[GateResult]],
) -> GateResult:
    """Require every mutation to fail a gate and available reference gates to pass."""
    if not mutations:
        return unavailable(GATE, "no faults were provided")
    names = [mutation.name for mutation in mutations]
    if len(set(names)) != len(names):
        raise ValueError("fault mutation names must be unique")

    available_reference = [
        result for result in reference if result.verdict not in (Verdict.UNAVAILABLE, Verdict.NOT_APPLICABLE)
    ]
    not_passing = [f"{result.gate} ({result.verdict})" for result in available_reference if result.verdict is not Verdict.PASS]
    undetected = [
        name
        for name in names
        if name not in outcomes or not any(result.verdict is Verdict.FAIL for result in outcomes[name])
    ]

    if not available_reference or not_passing:
        verdict = Verdict.FAIL
        reason = f"reference build does not pass: {', '.join(not_passing) or 'no available gate results'}"
    elif undetected:
        verdict = Verdict.FAIL
        reason = f"undetected faults: {', '.join(undetected)}"
    else:
        verdict = Verdict.PASS
        reason = f"all {len(mutations)} faults detected and the reference build passes"

    return GateResult(
        gate=GATE,
        verdict=verdict,
        reason=reason,
        evaluated=len(mutations),
        held=0,
        invalid=0,
        failed=0,
        threshold=None,
        worst_case=None,
    )
