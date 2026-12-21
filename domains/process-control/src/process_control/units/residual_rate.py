"""Declared residual rates: an empirical rate along a stated stoichiometric vector, linear in features held at their fitted range.

The physical model is frozen before the residual is fitted; its weights default to zero, so an unfitted residual leaves a
unit unchanged. Holding each feature within its fitted range stops the correction from extrapolating, and a Monod factor
stops it from removing a channel that has run out.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.citations import Citation
from process_control.components import ComponentSchema
from process_control.fields import InputFieldSpec


@jax_dataclass
class ResidualRateParams:
    """Feature weights with the intercept last, and the lower and upper bounds each feature is held within."""

    weights: jax.Array
    lower: jax.Array
    upper: jax.Array

    def signals(self, rate: "ResidualRate") -> dict[str, jax.Array]:
        return {rate.weights_signal: self.weights, rate.lower_signal: self.lower, rate.upper_signal: self.upper}


def zero_residual(rate: "ResidualRate") -> ResidualRateParams:
    """Zero weights with unbounded features, so the rate adds nothing."""
    return ResidualRateParams(
        jnp.zeros(rate.n_features + 1),
        jnp.full(rate.n_features, -jnp.inf),
        jnp.full(rate.n_features, jnp.inf),
    )


def feature_ranges(features: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Per-feature minimum and maximum over every leading axis, ignoring NaN."""
    axes = tuple(range(features.ndim - 1))
    return jnp.nanmin(features, axis=axes), jnp.nanmax(features, axis=axes)


@dataclass(frozen=True)
class ResidualRate:
    """Rate along `stoichiometry` (per unit volume per hour, as for every source), linear in held features.

    Conservation holds only for the declared stoichiometry, so authors must declare a balanced reaction or exchange.
    The rate is scaled by c / (c + `half_saturation`) of the scarcest channel it removes, in the schema's concentration
    units, so it vanishes as that channel is depleted.
    """

    name: str
    schema: ComponentSchema
    stoichiometry: tuple[tuple[str, float], ...]
    concentration_features: tuple[str, ...] = ()
    signal_features: tuple[tuple[str, str], ...] = ()
    temperature_feature: bool = False
    half_saturation: float = 1.0

    def __post_init__(self) -> None:
        if not (isfinite(self.half_saturation) and self.half_saturation > 0.0):
            raise ValueError(f"residual {self.name!r} needs a positive finite half_saturation, got {self.half_saturation}")
        if not self.stoichiometry:
            raise ValueError(f"residual {self.name!r} needs a non-empty stoichiometric vector")
        channels = tuple(channel for channel, _ in self.stoichiometry)
        if len(set(channels)) != len(channels):
            raise ValueError(f"residual {self.name!r} repeats a stoichiometric channel: {channels}")
        unknown = [channel for channel in (*channels, *self.concentration_features) if channel not in self.schema.names]
        if unknown:
            raise ValueError(f"residual {self.name!r} names channels not in its schema: {unknown}")
        features = (*self.concentration_features, *(name for name, _ in self.signal_features))
        if len(set(features)) != len(features):
            raise ValueError(f"residual {self.name!r} repeats a feature name: {features}")

    @property
    def n_features(self) -> int:
        return len(self.concentration_features) + len(self.signal_features) + int(self.temperature_feature)

    @property
    def weights_signal(self) -> str:
        return f"{self.name}_residual_weights"

    @property
    def lower_signal(self) -> str:
        return f"{self.name}_residual_lower"

    @property
    def upper_signal(self) -> str:
        return f"{self.name}_residual_upper"

    @property
    def signals(self) -> tuple[str, ...]:
        return (self.weights_signal, self.lower_signal, self.upper_signal, *(name for name, _ in self.signal_features))

    @property
    def signal_fields(self) -> Mapping[str, InputFieldSpec]:
        n = self.n_features
        fields = {
            self.weights_signal: InputFieldSpec((n + 1,), "dimensionless"),
            self.lower_signal: InputFieldSpec((n,), "dimensionless"),
            self.upper_signal: InputFieldSpec((n,), "dimensionless"),
        }
        fields.update({name: InputFieldSpec((), unit) for name, unit in self.signal_features})
        return fields

    def features(self, state: jax.Array, signals: Mapping[str, jax.Array], temperature_k: jax.Array) -> jax.Array:
        """Concentration, signal, then temperature features, stacked on the last axis."""
        parts = [state[..., self.schema.index(channel)] for channel in self.concentration_features]
        parts += [jnp.asarray(signals[name]) for name, _ in self.signal_features]
        if self.temperature_feature:
            parts.append(jnp.asarray(temperature_k))
        if not parts:
            return jnp.zeros((*state.shape[:-1], 0), dtype=state.dtype)
        return jnp.stack(jnp.broadcast_arrays(*parts), axis=-1)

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
        weights = signals[self.weights_signal]
        held = jnp.clip(
            self.features(state, signals, temperature_k),
            signals[self.lower_signal],
            signals[self.upper_signal],
        )
        rate = jnp.sum(weights[:-1] * held, axis=-1) + weights[-1]
        rate = rate * self._availability(state, rate)
        for channel, coefficient in self.stoichiometry:
            total = total.at[..., self.schema.index(channel)].add(coefficient * rate)
        return total

    def _availability(self, state: jax.Array, rate: jax.Array) -> jax.Array:
        factor = jnp.ones_like(rate)
        for channel, coefficient in self.stoichiometry:
            available = jnp.maximum(state[..., self.schema.index(channel)], 0.0)
            saturation = available / (available + self.half_saturation)
            factor = jnp.where(coefficient * rate < 0.0, jnp.minimum(factor, saturation), factor)
        return factor


CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('D. C. Psichogios', 'L. H. Ungar'),
        year=1992,
        title='A hybrid neural network-first principles approach to process modeling',
        venue='AIChE Journal 38(10), 1499–1511',
        doi='10.1002/aic.690381003',
    ),
    Citation(
        authors=('M. L. Thompson', 'M. A. Kramer'),
        year=1994,
        title='Modeling chemical processes using prior knowledge and neural networks',
        venue='AIChE Journal 40(8), 1328–1340',
        doi='10.1002/aic.690400806',
    ),
    Citation(
        authors=('J. Monod',),
        year=1949,
        title='The growth of bacterial cultures',
        venue='Annual Review of Microbiology 3, 371–394',
        doi='10.1146/annurev.mi.03.100149.002103',
    ),
)
