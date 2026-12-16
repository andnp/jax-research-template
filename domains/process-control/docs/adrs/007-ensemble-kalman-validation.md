# ADR 007: Ensemble Kalman validation

## Status

Accepted

## Context

ADR 005 defines the ensemble state-estimation surface and its square-root update.
Its acceptance check compares with the Kalman update for the realized finite-sample
forecast moments. That checks the analysis algebra but does not establish that the
filter converges to the exact linear-Gaussian filter as the ensemble grows.

## Decision

Validate the ETKF against a closed-form Kalman filter on a deterministic, multistep
linear-Gaussian trajectory. The augmented state includes a drifting parameter
coordinate. Compare posterior mean and covariance at two ensemble sizes, require
coordinate-wise errors to fall with N, and check their aggregate ratio against the
expected `1/sqrt(N)` scaling using a band calibrated over repeated seeds. Freeze
absolute tolerances at the calibrated 99th-percentile error with a stated rounding
margin. Keep the calibration program tracked beside the package so the tolerance is
reproducible.

## Consequences

The existing finite-sample-moment check remains useful for detecting square-root
algebra errors, while the exact-filter test covers Monte Carlo convergence across a
trajectory. The statistical tolerance is tied to the model, ensemble sizes and
calibration seed distribution; it is not a general error guarantee for nonlinear
plants. H₂S validation remains a separate simulation-to-simulation experiment.
