"""Boundary node that emits one feed stream from a flow signal and a component signal."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

import jax
import jax.numpy as jnp

from process_control.actuators.calibrated_flow import CalibratedFlowActuator
from process_control.catalog_guidance import UnitGuidance
from process_control.components import ComponentSchema
from process_control.fields import EvaluationGroup, GroupResult, InputFieldSpec, LocalField, Phase, PortSpec, StreamField
from process_control.streams import Stream

CITATION_EXCEPTION: str = (
    "Boundary assembly: the node passes its flow and component signals through unchanged and fixes the "
    "temperature and pressure of the feed; no published rule applies."
)


@dataclass(frozen=True)
class FeedSource:
    """Emit the feed on `out` from the `flow` and `components` inputs at a fixed temperature and pressure."""

    CATALOG: ClassVar[UnitGuidance] = UnitGuidance(
        required_connections="Declare `flow` and `components` as equipment input signals.",
        port_configuration="No inlet ports; the fixed liquid outlet is `out`, with components and bases from `schema`.",
        example="FeedSource(schema=SCHEMA, temperature_k=293.15, pressure_pa=101325.0)",
        example_inlet_ports=(),
        example_outlet_ports=("out",),
    )

    schema: ComponentSchema
    temperature_k: float
    pressure_pa: float

    @property
    def inlet_ports(self) -> dict[str, PortSpec]:
        return {}

    @property
    def outlet_ports(self) -> dict[str, PortSpec]:
        return {"out": PortSpec(self.schema, Phase.LIQUID)}

    @property
    def evaluation_groups(self) -> tuple[EvaluationGroup, ...]:
        return (
            EvaluationGroup("flow", outputs=(LocalField("out", StreamField.FLOW),), reads=(), input_names=("flow",)),
            EvaluationGroup(
                "components", outputs=(LocalField("out", StreamField.COMPONENTS),), reads=(), input_names=("components",)
            ),
            EvaluationGroup(
                "context",
                outputs=(LocalField("out", StreamField.TEMPERATURE), LocalField("out", StreamField.PRESSURE)),
                reads=(),
            ),
        )

    @property
    def input_ports(self) -> tuple[str, ...]:
        return ("flow", "components")

    @property
    def input_fields(self) -> Mapping[str, InputFieldSpec]:
        return {
            "flow": InputFieldSpec((), "m3/h"),
            "components": InputFieldSpec((len(self.schema.names),), tuple(basis.unit for basis in self.schema.bases)),
        }

    @property
    def stateful(self) -> bool:
        return False

    def evaluate_group(
        self,
        group_name: str,
        state: None,
        reads: Mapping[LocalField, jax.Array],
        inputs: Mapping[str, jax.Array],
        params: None,
    ) -> GroupResult:
        del state, reads, params
        match group_name:
            case "flow":
                return GroupResult((inputs["flow"],))
            case "components":
                return GroupResult((jnp.atleast_1d(inputs["components"]),))
            case "context":
                return GroupResult((jnp.asarray(self.temperature_k), jnp.asarray(self.pressure_pa)))
            case _:
                raise ValueError(f"feed source has no group {group_name!r}")

    def derivatives(
        self,
        state: None,
        inlets: Mapping[str, Stream],
        inputs: Mapping[str, jax.Array],
        params: None,
        outlets: Mapping[str, Stream],
    ) -> None:
        del state, inlets, inputs, params, outlets
        return None

    def project(self, state: None, params: None) -> None:
        del params
        return state


@dataclass(frozen=True)
class CalibratedPumpSource:
    """Emit a liquid stream whose flow follows a named pump's command calibration curve."""

    schema: ComponentSchema
    curve: CalibratedFlowActuator
    device: str
    components: tuple[float, ...]
    temperature_k: float
    pressure_pa: float

    def __post_init__(self) -> None:
        if len(self.components) != len(self.schema.names):
            raise ValueError("pump source components must match its schema")
        self.curve.device_index(self.device)

    @property
    def inlet_ports(self) -> dict[str, PortSpec]:
        return {}

    @property
    def outlet_ports(self) -> dict[str, PortSpec]:
        return {"out": PortSpec(self.schema, Phase.LIQUID)}

    @property
    def evaluation_groups(self) -> tuple[EvaluationGroup, ...]:
        return (
            EvaluationGroup("flow", outputs=(LocalField("out", StreamField.FLOW),), reads=(), input_names=("command",)),
            EvaluationGroup("components", outputs=(LocalField("out", StreamField.COMPONENTS),), reads=()),
            EvaluationGroup(
                "context",
                outputs=(LocalField("out", StreamField.TEMPERATURE), LocalField("out", StreamField.PRESSURE)),
                reads=(),
            ),
        )

    @property
    def input_ports(self) -> tuple[str, ...]:
        return ("command",)

    @property
    def input_fields(self) -> Mapping[str, InputFieldSpec]:
        return {"command": InputFieldSpec((), "V")}

    @property
    def stateful(self) -> bool:
        return False

    def evaluate_group(
        self,
        group_name: str,
        state: None,
        reads: Mapping[LocalField, jax.Array],
        inputs: Mapping[str, jax.Array],
        params: None,
    ) -> GroupResult:
        del state, reads, params
        match group_name:
            case "flow":
                return GroupResult((self.curve.deliver(inputs["command"], self.curve.device_index(self.device)).flow,))
            case "components":
                return GroupResult((jnp.asarray(self.components),))
            case "context":
                return GroupResult((jnp.asarray(self.temperature_k), jnp.asarray(self.pressure_pa)))
            case _:
                raise ValueError(f"calibrated pump source has no group {group_name!r}")

    def derivatives(
        self,
        state: None,
        inlets: Mapping[str, Stream],
        inputs: Mapping[str, jax.Array],
        params: None,
        outlets: Mapping[str, Stream],
    ) -> None:
        del state, inlets, inputs, params, outlets
        return None

    def project(self, state: None, params: None) -> None:
        del params
        return state
