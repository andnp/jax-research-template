# ADR 005: Ensemble State Estimation

## Status

Accepted

## Context

M7 adds an ensemble Kalman filter (EnKF) that forecasts a bound process model on
explicit exogenous inputs and assimilates declared sensors. Slowly drifting physical
parameters are estimated with the plant state. Every coordinate uses the identity
transform unless estimator configuration declares another transform, such as log space.
The filter reports hidden
states and parameters that the available sensors cannot recover.

The SPEC makes sensors the bound model's only ordinary output. Its `Handle` is opaque;
internal state is available through the separate, explicit `inspect` operation. Agents
and rewards must not receive internal state through the default step or observation
path. The same boundary rules out using `inspect` as an EnKF state update mechanism:
diagnostic visibility is not a supported way to write a posterior estimate back into
the running model.

State estimation nevertheless needs to carry its posterior into the next forecast.
Without an explicit model operation for applying selected estimates, an estimator can
only depend on private `Handle` layout or maintain state outside the model with no
generic way to advance the coupled plant and instrumentation consistently.

## Decision

Add a separate `StateEstimationModel` protocol alongside the minimal `Model` protocol;
`BoundModel` implements both. Its pure operations enumerate the plant state using the
same `plant.*` names as `inspect` and enumerate all leaves of `Params`. They extract
values and apply selected replacements
without a hand-written coordinate list per model. The estimator selects the subset it
uses. Replacement is limited to plant state and `Params`; sensor, actuator, controller,
input, stream, context, and step-count state remain unchanged.

The capability is distinct from both `step` and `inspect`. `step` continues to expose
only declared sensors and status. `inspect` remains read-only diagnostics. Merely
adding the estimation capability does not add hidden values to observations, rewards,
or agent inputs; a caller must explicitly run an estimator and choose whether to
provide any of its results to a consumer. The filter updates only paths selected from
the model's estimation values and never reads internal state through `inspect`.

The estimator selects plant-state and Params paths through its configuration. Every
selected coordinate uses identity unless `EstimatorConfig.transforms` declares another
transform, such as log. Process-noise and measurement covariances belong to estimator
configuration, not the model. `process_control.estimation` implements a deterministic
square-root ensemble update in state space. It forecasts each ensemble member through
`Model` operations using the supplied exogenous inputs, action, key, and augmented
`Params`, then applies the posterior through `StateEstimationModel`. The dense update
costs cubic time in the number of estimated coordinates. Its observability report is a
one-step ensemble regression of sensors on the augmented state at forecast time. This
is a local linear assessment, not sensor-history sensitivity along a trajectory or a
claim of global identifiability.

## Alternative: filter-owned state vector

The filter could own a plain vector of estimated state and parameters, and require each
model to provide a pure function that converts that vector into a `Handle`. This keeps
the filter's ensemble independent of handle pytrees, but the conversion must also
construct or reconcile all unestimated runtime state: sensor clocks and readings,
actuators, controllers, streams, integration context, and interval count. A model-specific
reconstructor would duplicate handle construction rules and could create combinations
that the model's own `init` and `step` never produce. Supplying a template handle does
not remove the problem; the reconstructor still needs private knowledge of which parts
to replace while preserving consistency.

The explicit estimation capability is chosen because the model owns its handle layout
and can update only selected plant-state and Params leaves while preserving the rest.
It gives the estimator a typed vector of named values for numerical work without making
the filter responsible for rebuilding model state.

## Consequences

The ordinary sensor-only contract remains intact. State estimation is an opt-in
capability separate from `Model`, and the filter configuration supplies its coordinate
allowlist, transforms, and covariances. `BoundModel` derives candidate paths from its
plant state and Params; unsupported structures are not guessed from diagnostic values.
The capability writes only plant state and Params, leaving every instrumentation and
runtime field in the handle untouched.

The exact linear-Gaussian acceptance test compares analyzed ensemble mean and covariance
with the Kalman update computed from the forecast ensemble's sample mean and covariance.
It includes a forecast with realized process noise on a drifting parameter. In the
linear case, the deterministic square-root update reproduces those sample moments up to
floating-point error; tolerance scales machine precision by the measured covariance
condition numbers rather than allowing a sampling-distribution deviation.
