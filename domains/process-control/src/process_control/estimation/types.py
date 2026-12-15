from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

import jax
import numpy as np

from process_control._jax_dataclass import jax_dataclass
from process_control.model import Handle, Params, StepStatus


class UpdateTransform(StrEnum):
    IDENTITY = "identity"
    LOG = "log"


@dataclass(frozen=True)
class EstimatorConfig:
    coordinates: tuple[str, ...]
    process_noise_covariance: jax.Array
    measurement_covariance: jax.Array
    transforms: Mapping[str, UpdateTransform] = field(default_factory=dict)
    rank_tolerance: float = 1e-6

    def __post_init__(self) -> None:
        if not self.coordinates or len(set(self.coordinates)) != len(self.coordinates):
            raise ValueError("estimation coordinates must be nonempty and unique")
        if not np.isfinite(self.rank_tolerance) or self.rank_tolerance <= 0.0:
            raise ValueError("rank tolerance must be positive")
        for label, covariance in (
            ("process-noise", self.process_noise_covariance),
            ("measurement", self.measurement_covariance),
        ):
            if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
                raise ValueError(f"{label} covariance must be a square matrix")
            values = np.asarray(covariance)
            if not np.all(np.isfinite(values)) or not np.allclose(values, values.T, rtol=1e-6, atol=0.0):
                raise ValueError(f"{label} covariance must be finite and symmetric")
            eigenvalues = np.linalg.eigvalsh(values)
            epsilon = np.finfo(np.result_type(values.dtype, np.float32)).eps
            tolerance = epsilon * float(np.max(np.abs(eigenvalues))) * len(eigenvalues)
            if label == "process-noise" and np.min(eigenvalues) < -tolerance:
                raise ValueError("process-noise covariance must be positive semidefinite")
            if label == "measurement" and np.min(eigenvalues) <= tolerance:
                raise ValueError("measurement covariance must be positive definite")


@dataclass(frozen=True)
class CoordinateBlock:
    name: str
    shape: tuple[int, ...]
    start: int
    stop: int
    transform: UpdateTransform


@dataclass(frozen=True)
class EstimationLayout:
    blocks: tuple[CoordinateBlock, ...]
    dimension: int


@jax_dataclass
class Ensemble:
    handles: Handle
    params: Params
    transformed_state: jax.Array
    sensors: dict[str, jax.Array]
    statuses: StepStatus


@dataclass(frozen=True)
class IdentifiabilityReport:
    coordinate_names: tuple[str, ...]
    rank: jax.Array
    singular_values: jax.Array
    nullspace_participation: jax.Array
    unobservable: jax.Array


jax.tree_util.register_dataclass(
    IdentifiabilityReport,
    data_fields=["rank", "singular_values", "nullspace_participation", "unobservable"],
    meta_fields=["coordinate_names"],
)
