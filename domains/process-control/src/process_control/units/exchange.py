from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.binding import Binding, NamedAccess, Requirement
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import InputFieldSpec
from process_control.kinetics import ZERO_CELSIUS
from process_control.temperature.theta_correction import theta_correction

OXYGEN_BASIS = ComponentBasis("g/m3", Quantity.SPECIES, "O2")


class ExchangeModel[P](Protocol):
    """Volumetric exchange with an external reservoir, as concentration sources of the declared writes per hour.

    It reads its declared channels and named input signals; no reservoir outlet is resolved.
    """

    @property
    def access(self) -> NamedAccess: ...

    @property
    def signals(self) -> tuple[str, ...]: ...

    @property
    def signal_fields(self) -> Mapping[str, InputFieldSpec]: ...

    def rates(self, reads: jax.Array, signals: Mapping[str, jax.Array], temperature_k: jax.Array, params: P) -> jax.Array: ...


@jax_dataclass
class DissolvedGasExchangeParams:
    """Temperature correction of kLa as kLa · θ^(T − T_ref), with θ = 1.024 in BSM2 and T_ref in °C."""

    kla_theta: float | jax.Array = 1.024
    kla_reference_temperature: float | jax.Array = 15.0


@dataclass(frozen=True)
class DissolvedGasExchange:
    """Volumetric gas transfer from an infinite reservoir into a dissolved channel.

    The source is kLa · ratio · θ^(T − T_ref) · (S_sat(T) − S) for the oxygen kLa signal in h⁻¹.
    The configured minimum applies to the scaled gas kLa; its zero default is the identity for physical kLa signals.
    `saturation` takes °C and returns concentration in the declared component basis.
    """

    gas: str
    basis: ComponentBasis
    saturation: Callable[[jax.Array], jax.Array]
    kla_ratio: float = 1.0
    kla_minimum: float = 0.0

    @property
    def access(self) -> NamedAccess:
        channel = Requirement(self.gas, self.basis)
        return NamedAccess(reads=(channel,), writes=(channel,))

    @property
    def signals(self) -> tuple[str, ...]:
        return ("kla",)

    @property
    def signal_fields(self) -> Mapping[str, InputFieldSpec]:
        return {"kla": InputFieldSpec((), "h-1")}

    def rates(self, reads: jax.Array, signals: Mapping[str, jax.Array], temperature_k: jax.Array, params: DissolvedGasExchangeParams) -> jax.Array:
        temperature = temperature_k - ZERO_CELSIUS
        corrected = theta_correction(signals["kla"], params.kla_theta, temperature, params.kla_reference_temperature)
        gas_kla = jnp.maximum(corrected * self.kla_ratio, self.kla_minimum)
        return gas_kla * (self.saturation(temperature) - reads)


@dataclass(frozen=True)
class ExchangeSource[P]:
    """An exchange bound to a carrier schema, with its own parameters as the only pytree data."""

    model: ExchangeModel[P]
    schema: ComponentSchema
    binding: Binding
    params: P

    @classmethod
    def bind(cls, model: ExchangeModel[P], params: P, schema: ComponentSchema, channel_map: Mapping[str, str] | None = None) -> "ExchangeSource[P]":
        return cls(model, schema, Binding.resolve(model.access, schema, channel_map), params)

    @property
    def signals(self) -> tuple[str, ...]:
        return self.model.signals

    @property
    def signal_fields(self) -> Mapping[str, InputFieldSpec]:
        return self.model.signal_fields

    def add_to(
        self,
        total: jax.Array,
        state: jax.Array,
        signals: Mapping[str, jax.Array],
        temperature_k: jax.Array,
        flow_m3_per_h: jax.Array,
        volume_m3: jax.Array,
    ) -> jax.Array:
        del flow_m3_per_h, volume_m3
        return self.binding.scatter_add(total, self.model.rates(self.binding.gather(state), signals, temperature_k, self.params))


jax.tree_util.register_dataclass(ExchangeSource, data_fields=["params"], meta_fields=["model", "schema", "binding"])

CITATION_EXCEPTION: str = 'Applies a caller-supplied dissolved-gas saturation function and transfer coefficient; the correlations and source data belong to caller-bound models.'
