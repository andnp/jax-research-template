"""Calibrate finite-ensemble error against a two-state Kalman reference."""

import json

import numpy as np

TRANSITION = np.asarray([[0.92, 0.12], [0.0, 1.0]])
OBSERVATION = np.asarray([[1.0, 0.7]])
PROCESS = np.asarray([[0.025, 0.0], [0.0, 0.008]])
MEASUREMENT = np.asarray([[0.04]])
INITIAL_MEAN = np.asarray([4.0, 1.5])
INITIAL_COVARIANCE = np.asarray([[0.45, 0.08], [0.08, 0.16]])
OBSERVATIONS = []
TRUE_STATE = np.asarray([4.3, 1.65])
for _ in range(8):
    TRUE_STATE = TRANSITION @ TRUE_STATE
    OBSERVATIONS.append((OBSERVATION @ TRUE_STATE)[0])


def exact_filter() -> list[tuple[np.ndarray, np.ndarray]]:
    mean = INITIAL_MEAN.copy()
    covariance = INITIAL_COVARIANCE.copy()
    values = []
    for observed in OBSERVATIONS:
        mean = TRANSITION @ mean
        covariance = TRANSITION @ covariance @ TRANSITION.T + PROCESS
        innovation = OBSERVATION @ covariance @ OBSERVATION.T + MEASUREMENT
        gain = covariance @ OBSERVATION.T @ np.linalg.inv(innovation)
        mean = mean + (gain @ (np.asarray([observed]) - OBSERVATION @ mean)).ravel()
        covariance = covariance - gain @ OBSERVATION @ covariance
        covariance = (covariance + covariance.T) / 2
        values.append((mean.copy(), covariance.copy()))
    return values


def ensemble_filter(seed: int, size: int, reference: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    rng = np.random.default_rng(seed)
    members = rng.multivariate_normal(INITIAL_MEAN, INITIAL_COVARIANCE, size=size)
    errors = []
    for observed, (expected_mean, expected_covariance) in zip(OBSERVATIONS, reference, strict=True):
        members = members @ TRANSITION.T + rng.multivariate_normal(np.zeros(2), PROCESS, size=size)
        mean = np.mean(members, axis=0)
        anomalies = members - mean
        predicted = members @ OBSERVATION.T
        predicted_mean = np.mean(predicted, axis=0)
        sensor_anomalies = predicted - predicted_mean
        denominator = size - 1
        prior_covariance = anomalies.T @ anomalies / denominator
        cross = anomalies.T @ sensor_anomalies / denominator
        innovation = sensor_anomalies.T @ sensor_anomalies / denominator + MEASUREMENT
        analysis_mean = mean + cross @ np.linalg.solve(innovation, np.asarray([observed]) - predicted_mean)
        posterior_covariance = prior_covariance - cross @ np.linalg.solve(innovation, cross.T)
        posterior_covariance = (posterior_covariance + posterior_covariance.T) / 2
        prior_values, prior_vectors = np.linalg.eigh(prior_covariance)
        post_values, post_vectors = np.linalg.eigh(posterior_covariance)
        tolerance = np.finfo(float).eps * np.max(prior_values) * len(prior_values)
        inverse_root = (prior_vectors * np.where(prior_values > tolerance, 1 / np.sqrt(np.maximum(prior_values, 1e-300)), 0)) @ prior_vectors.T
        posterior_root = (post_vectors * np.sqrt(np.maximum(post_values, 0))) @ post_vectors.T
        members = analysis_mean + anomalies @ (posterior_root @ inverse_root).T
        analyzed_mean = np.mean(members, axis=0)
        analyzed_anomalies = members - analyzed_mean
        analyzed_covariance = analyzed_anomalies.T @ analyzed_anomalies / denominator
        errors.append(
            (
                np.linalg.norm(analyzed_mean - expected_mean),
                np.linalg.norm(analyzed_covariance - expected_covariance),
            )
        )
    return np.asarray(errors)


def main() -> None:
    reference = exact_filter()
    results = {size: np.stack([ensemble_filter(seed, size, reference) for seed in range(128)]) for size in (1_024, 4_096)}
    totals = {size: values[:, :, 0] + values[:, :, 1] for size, values in results.items()}
    ratios = totals[4_096].mean(axis=1) / totals[1_024].mean(axis=1)
    print(json.dumps({
        "seed_count": 128,
        "steps": len(OBSERVATIONS),
        "sizes": {
            str(size): {
                "mean_error_p99": float(np.quantile(values[:, :, 0].max(axis=1), 0.99)),
                "covariance_error_p99": float(np.quantile(values[:, :, 1].max(axis=1), 0.99)),
            }
            for size, values in results.items()
        },
        "large_to_small_mean_total_error_ratio_q05_median_q95": [float(value) for value in np.quantile(ratios, (0.05, 0.5, 0.95))],
        "sqrt_n_ratio": 0.5,
    }, indent=2))


if __name__ == "__main__":
    main()
