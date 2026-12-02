"""Activated-sludge composition totals follow the BSM1 quality definitions in Alex et al. (2008), Sec. 6."""

from collections.abc import Callable
from dataclasses import dataclass

import jax
import numpy as np

from process_control.components import ComponentSchema
from process_control.kinetics import KineticsModel

BIOLOGY_QUALITIES = ("cod", "tkn", "n_tot", "tss", "bod5", "s_nh", "s_nox")

type CompositionMatrix[P] = Callable[[P], jax.Array]
type InfluentMapping = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class ActivatedSludgeBiology[P]:
    schema: ComponentSchema
    kinetics: KineticsModel[P]
    kinetics_params: P
    composition_matrix: CompositionMatrix[P]
    oxygen_channel: str
    influent_mapping: InfluentMapping

    def __post_init__(self) -> None:
        if self.oxygen_channel not in self.schema.names:
            raise ValueError(f"oxygen channel {self.oxygen_channel!r} is not in the biology schema")
        matrix = self.composition_matrix(self.kinetics_params)
        if matrix.shape != (len(self.schema.names), len(BIOLOGY_QUALITIES)):
            raise ValueError(
                f"composition matrix must have shape {(len(self.schema.names), len(BIOLOGY_QUALITIES))}, got {matrix.shape}"
            )
