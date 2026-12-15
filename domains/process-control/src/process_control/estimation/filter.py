from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control.estimation.types import (
    CoordinateBlock,
    Ensemble,
    EstimationLayout,
    EstimatorConfig,
    IdentifiabilityReport,
    UpdateTransform,
)
from process_control.model import (
    EstimationValue,
    Handle,
    Model,
    Params,
    StateEstimationModel,
    StepStatus,
)


@dataclass(frozen=True)
class AnalysisResult:
    ensemble: Ensemble
    innovations: jax.Array
    identifiability: IdentifiabilityReport


jax.tree_util.register_dataclass(
    AnalysisResult,
    data_fields=["ensemble", "innovations", "identifiability"],
    meta_fields=[],
)


def make_ensemble(
    state_model: StateEstimationModel,
    handles: Sequence[Handle],
    params: Sequence[Params],
    sensors: Sequence[Mapping[str, jax.Array]],
    statuses: Sequence[StepStatus],
    config: EstimatorConfig,
) -> tuple[Ensemble, EstimationLayout]:
    if len(handles) < 2 or len(params) != len(handles) or len(sensors) != len(handles) or len(statuses) != len(handles):
        raise ValueError("an ensemble needs at least two aligned handles, Params, sensors, and statuses")
    first_values = state_model.estimation_values(handles[0], params[0])
    unknown = sorted(set(config.coordinates) - set(first_values))
    if unknown:
        raise ValueError(f"unknown estimation coordinates: {unknown}")
    if set(config.transforms) - set(config.coordinates):
        raise ValueError("transforms must name selected estimation coordinates")

    blocks: list[CoordinateBlock] = []
    offset = 0
    for name in config.coordinates:
        value = first_values[name]
        transform = config.transforms.get(name, UpdateTransform.IDENTITY)
        size = value.value.size
        blocks.append(CoordinateBlock(name, value.value.shape, offset, offset + size, transform))
        offset += size
    layout = EstimationLayout(tuple(blocks), offset)
    if config.process_noise_covariance.shape != (offset, offset):
        raise ValueError(f"process-noise covariance must have shape {(offset, offset)}")

    handles_batch = _stack_pytrees(handles)
    params_batch = _stack_pytrees(params)
    def pack_member(handle: Handle, member_params: Params) -> jax.Array:
        return _pack_state(state_model.estimation_values(handle, member_params), layout)

    transformed_state = jax.vmap(pack_member)(handles_batch, params_batch)
    if any(block.transform is UpdateTransform.LOG for block in blocks) and not bool(jnp.all(jnp.isfinite(transformed_state))):
        raise ValueError("log-transformed estimation coordinates must be positive")
    sensor_names = set(sensors[0])
    if any(set(member_sensors) != sensor_names for member_sensors in sensors):
        raise ValueError("ensemble members must expose the same sensor names")

    ensemble = Ensemble(
        handles=handles_batch,
        params=params_batch,
        transformed_state=transformed_state,
        sensors={name: jnp.stack([member[name] for member in sensors]) for name in sensors[0]},
        statuses=_stack_pytrees(statuses),
    )
    return ensemble, layout


def forecast(
    model: Model,
    state_model: StateEstimationModel,
    ensemble: Ensemble,
    layout: EstimationLayout,
    config: EstimatorConfig,
    action: Mapping[str, jax.Array],
    exogenous: Mapping[str, object],
    key: jax.Array,
) -> Ensemble:
    ensemble_size = ensemble.transformed_state.shape[0]
    noise_key, step_key = jax.random.split(key)
    noise = _draw_noise(noise_key, config.process_noise_covariance, ensemble_size)
    drifted_state = ensemble.transformed_state + noise

    def replace_member_state(
        handle: Handle, params: Params, values: jax.Array
    ) -> tuple[Handle, Params]:
        return state_model.replace_estimation_values(handle, params, _unpack_state(values, layout))

    drifted_handles, drifted_params = jax.vmap(replace_member_state)(
        ensemble.handles, ensemble.params, drifted_state
    )
    keys = jax.random.split(step_key, ensemble_size)

    def step_member(
        handle: Handle, params: Params, member_key: jax.Array
    ) -> tuple[Handle, dict[str, jax.Array], StepStatus]:
        return model.step(handle, action, exogenous, member_key, params)

    handles, sensors, statuses = jax.vmap(
        step_member
    )(drifted_handles, drifted_params, keys)

    def pack_forecast(handle: Handle, params: Params) -> jax.Array:
        return _pack_state(state_model.estimation_values(handle, params), layout)

    transformed_state = jax.vmap(pack_forecast)(handles, drifted_params)
    return Ensemble(handles, drifted_params, transformed_state, sensors, statuses)


def assimilate(
    model: Model,
    state_model: StateEstimationModel,
    ensemble: Ensemble,
    layout: EstimationLayout,
    config: EstimatorConfig,
    observed_sensors: Mapping[str, jax.Array],
) -> AnalysisResult:
    """Apply a deterministic square-root ensemble update in state space.

    The dense state-space eigendecompositions make the analysis cubic in the number
    of estimated coordinates.
    """
    sensor_names = tuple(spec.name for spec in model.specs.sensors)
    if not sensor_names:
        raise ValueError("state estimation requires at least one declared sensor")
    if set(observed_sensors) != set(sensor_names):
        raise ValueError(f"observed sensors must be exactly {sorted(sensor_names)}")
    for spec in model.specs.sensors:
        if observed_sensors[spec.name].shape != spec.shape:
            raise ValueError(f"observed sensor {spec.name!r} must have shape {spec.shape}")
    observations = jnp.concatenate([jnp.ravel(observed_sensors[name]) for name in sensor_names])
    predicted = jnp.concatenate(
        [ensemble.sensors[name].reshape((ensemble.transformed_state.shape[0], -1)) for name in sensor_names],
        axis=1,
    )
    for spec in model.specs.sensors:
        expected_shape = (ensemble.transformed_state.shape[0], *spec.shape)
        if ensemble.sensors[spec.name].shape != expected_shape:
            raise ValueError(f"predicted sensor {spec.name!r} must have batched shape {expected_shape}")
    if config.measurement_covariance.shape != (observations.size, observations.size):
        raise ValueError(f"measurement covariance must have shape {(observations.size, observations.size)}")
    analyzed_state = _etkf_update(
        ensemble.transformed_state,
        predicted,
        observations,
        config.measurement_covariance,
    )
    def replace_analysis(
        handle: Handle, member_params: Params, values: jax.Array
    ) -> tuple[Handle, Params]:
        return state_model.replace_estimation_values(handle, member_params, _unpack_state(values, layout))

    handles, params = jax.vmap(replace_analysis)(ensemble.handles, ensemble.params, analyzed_state)
    analyzed = Ensemble(handles, params, analyzed_state, ensemble.sensors, ensemble.statuses)
    report = identifiability_report(
        ensemble.transformed_state,
        predicted,
        _coordinate_labels(layout),
        config.rank_tolerance,
    )
    return AnalysisResult(analyzed, observations - jnp.mean(predicted, axis=0), report)


def identifiability_report(
    state_ensemble: jax.Array,
    sensor_ensemble: jax.Array,
    coordinate_names: tuple[str, ...],
    rank_tolerance: float = 1e-6,
) -> IdentifiabilityReport:
    state_anomalies = state_ensemble - jnp.mean(state_ensemble, axis=0)
    sensor_anomalies = sensor_ensemble - jnp.mean(sensor_ensemble, axis=0)
    sensitivity = (jnp.linalg.pinv(state_anomalies) @ sensor_anomalies).T
    _, singular_values, right_vectors = jnp.linalg.svd(sensitivity, full_matrices=True)
    leading = singular_values[0] if singular_values.shape[0] else jnp.asarray(0.0)
    rank = jnp.sum(singular_values > rank_tolerance * leading)
    nullspace = jnp.arange(len(coordinate_names)) >= rank
    participation = jnp.sum(jnp.where(nullspace[:, None], right_vectors**2, 0.0), axis=0)
    return IdentifiabilityReport(
        coordinate_names,
        rank,
        singular_values,
        participation,
        participation > rank_tolerance,
    )


def _etkf_update(
    state_ensemble: jax.Array,
    sensor_ensemble: jax.Array,
    observation: jax.Array,
    measurement_covariance: jax.Array,
) -> jax.Array:
    ensemble_size = state_ensemble.shape[0]
    state_mean = jnp.mean(state_ensemble, axis=0)
    sensor_mean = jnp.mean(sensor_ensemble, axis=0)
    state_anomalies = state_ensemble - state_mean
    sensor_anomalies = sensor_ensemble - sensor_mean
    denominator = ensemble_size - 1
    innovation_covariance = sensor_anomalies.T @ sensor_anomalies / denominator + measurement_covariance
    cross_covariance = state_anomalies.T @ sensor_anomalies / denominator
    analysis_mean = state_mean + cross_covariance @ jnp.linalg.solve(innovation_covariance, observation - sensor_mean)
    state_covariance = state_anomalies.T @ state_anomalies / denominator
    posterior_covariance = state_covariance - cross_covariance @ jnp.linalg.solve(innovation_covariance, cross_covariance.T)
    posterior_covariance = (posterior_covariance + posterior_covariance.T) / 2.0
    prior_values, prior_vectors = jnp.linalg.eigh(state_covariance)
    posterior_values, posterior_vectors = jnp.linalg.eigh(posterior_covariance)
    tolerance = jnp.finfo(state_covariance.dtype).eps * jnp.max(prior_values) * state_covariance.shape[0]
    inverse_root = (prior_vectors * jnp.where(prior_values > tolerance, jax.lax.rsqrt(prior_values), 0.0)) @ prior_vectors.T
    posterior_root = (posterior_vectors * jnp.sqrt(jnp.maximum(posterior_values, 0.0))) @ posterior_vectors.T
    transform = posterior_root @ inverse_root
    analysis_anomalies = state_anomalies @ transform.T
    return analysis_mean + analysis_anomalies


def _pack_state(values: Mapping[str, EstimationValue], layout: EstimationLayout) -> jax.Array:
    parts: list[jax.Array] = []
    for block in layout.blocks:
        value = jnp.asarray(values[block.name].value)
        if value.shape != block.shape:
            raise ValueError(f"estimation coordinate {block.name!r} changed shape")
        if block.transform is UpdateTransform.LOG:
            value = jnp.log(value)
        parts.append(jnp.ravel(value))
    return jnp.concatenate(parts)


def _unpack_state(values: jax.Array, layout: EstimationLayout) -> dict[str, jax.Array]:
    updates: dict[str, jax.Array] = {}
    for block in layout.blocks:
        value = values[block.start : block.stop].reshape(block.shape)
        updates[block.name] = jnp.exp(value) if block.transform is UpdateTransform.LOG else value
    return updates


def _coordinate_labels(layout: EstimationLayout) -> tuple[str, ...]:
    labels = []
    for block in layout.blocks:
        if not block.shape:
            labels.append(block.name)
        else:
            labels.extend(f"{block.name}[{index}]" for index in range(block.stop - block.start))
    return tuple(labels)


def _draw_noise(key: jax.Array, covariance: jax.Array, ensemble_size: int) -> jax.Array:
    eigenvalues, eigenvectors = jnp.linalg.eigh(covariance)
    root = (eigenvectors * jnp.sqrt(jnp.maximum(eigenvalues, 0.0))) @ eigenvectors.T
    standard = jax.random.normal(key, (ensemble_size, covariance.shape[0]))
    return standard @ root.T


def _stack_pytrees[T](values: Sequence[T]) -> T:
    def stack_leaves(*leaves: jax.Array) -> jax.Array:
        return jnp.stack(leaves)

    return jax.tree_util.tree_map(stack_leaves, *values)
