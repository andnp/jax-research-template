from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.estimation.filter import (
    _etkf_update,
    assimilate,
    forecast,
    identifiability_report,
    make_ensemble,
)
from process_control.estimation.types import Ensemble, EstimatorConfig, UpdateTransform
from process_control.fields import ConstantContext
from process_control.flowsheet import FlowsheetReport, Node, Port, build_flowsheet
from process_control.instrumentation import Instrumentation, SensorBinding
from process_control.integration_policy import finite_only_policy
from process_control.model import (
    BoundModel,
    ExogenousSpec,
    FieldSpec,
    Interface,
    Params,
    SensorSpec,
    bind,
)
from process_control.units.reactive_cstr import ReactiveCSTR, ReactiveCSTRParams


class _IdentitySensor:
    def reset(self, initial: jax.Array, key: jax.Array, params: None) -> jax.Array:
        del key, params
        return initial

    def reading(self, state: jax.Array) -> jax.Array:
        return state

    def sample(
        self, state: jax.Array, value: jax.Array, params: None, dt: float | jax.Array, key: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        del state, params, dt, key
        return value, value


def _array(value: object) -> jax.Array:
    if not isinstance(value, jax.Array):
        raise TypeError(f"expected an array, got {type(value).__name__}")
    return value


def _model(initial_concentration: float = 1.0) -> BoundModel:
    schema = ComponentSchema(
        names=("solute",),
        particulate=(False,),
        tss_factor=(0.0,),
        bases=(ComponentBasis("kg/m3", Quantity.SPECIES, "solute"),),
    )
    unit = ReactiveCSTR(schema, temperature_input=False, context=ConstantContext(293.15, 101_325.0))
    flowsheet = build_flowsheet(
        {"reactor": Node(unit, ReactiveCSTRParams(1.0), policy=finite_only_policy())},
        [],
        {"feed": Port("reactor", "in")},
        {"product": Port("reactor", "out")},
    )

    def read_concentration(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del inlets, inputs, report
        return jnp.asarray(plant["reactor"])

    instrumentation = Instrumentation(
        sensors={
            "concentration": SensorBinding(
                _IdentitySensor(), "reactor.state", "passthrough", (1,), "kg/m3", read_concentration
            )
        },
        actuators={},
        loops={},
        signals={},
        default_params={"passthrough": None},
    )
    interface = Interface(
        actions=(),
        exogenous=(
            ExogenousSpec(
                "feed",
                "feed",
                fields={
                    "flow": FieldSpec((), "m3/h", 0.0, 10.0),
                    "components": FieldSpec((1,), ("kg/m3",), (0.0,), (10.0,)),
                    "temperature_k": FieldSpec((), "K", 273.0, 330.0),
                    "pressure_pa": FieldSpec((), "Pa", 80_000.0, 120_000.0),
                },
            ),
        ),
        sensors=(SensorSpec("concentration", (1,), "kg/m3", 0.0, 10.0, "concentration"),),
    )

    def initial_state(params: Params, inlets: Mapping[str, object]) -> Mapping[str, object]:
        del params, inlets
        return {"reactor": jnp.asarray([initial_concentration])}

    return bind(flowsheet, instrumentation, interface, 0.1, 1, initial_state, {})


def _feed(flow: float = 1.0) -> dict[str, object]:
    return {
        "feed": {
            "flow": jnp.asarray(flow),
            "components": jnp.asarray([1.0]),
            "temperature_k": jnp.asarray(293.15),
            "pressure_pa": jnp.asarray(101_325.0),
        }
    }


def test_bound_model_estimation_surface_selects_only_plant_and_params():
    """BoundModel derives estimable paths from state and Params leaves.

    Replacements update only selected plant and Params values while preserving the
    opaque handle's instrument state and the original values.
    """
    model = _model()
    params = model.default_params()
    handle, sensors, status = model.init(jax.random.key(0), params, _feed())
    values = model.estimation_values(handle, params)
    volume_name = next(name for name in values if name.startswith("params.nodes"))

    assert values["plant.reactor"].shape == (1,)
    assert volume_name == "params.nodes['reactor'].volume"
    updated_handle, updated_params = model.replace_estimation_values(
        handle,
        params,
        {"plant.reactor": jnp.asarray([2.0]), volume_name: jnp.asarray(3.0)},
    )

    assert jnp.array_equal(_array(model.inspect(updated_handle)["plant.reactor"].value), jnp.asarray([2.0]))
    assert jnp.array_equal(_array(model.inspect(handle)["plant.reactor"].value), jnp.asarray([1.0]))
    node_params = updated_params.nodes["reactor"]
    assert isinstance(node_params, ReactiveCSTRParams)
    assert node_params.volume == 3.0
    assert jnp.array_equal(
        _array(model.inspect(updated_handle)["sensor.concentration.state"].value), sensors["concentration"]
    )
    assert not bool(status.held_last_good)


def test_ensemble_defaults_to_identity_and_applies_configured_transforms():
    """Every coordinate uses identity unless the estimator declares a transform.

    Transform and covariance policy both belong to estimator configuration.
    """
    model = _model()
    params = model.default_params()
    handle, sensors, status = model.init(jax.random.key(1), params, _feed())
    second_handle, _ = model.replace_estimation_values(handle, params, {"plant.reactor": jnp.asarray([2.0])})
    config = EstimatorConfig(
        coordinates=("plant.reactor",),
        process_noise_covariance=jnp.zeros((1, 1)),
        measurement_covariance=jnp.asarray([[0.1]]),
        transforms={"plant.reactor": UpdateTransform.LOG},
    )

    ensemble, layout = make_ensemble(
        model,
        [handle, second_handle],
        [params, params],
        [sensors, sensors],
        [status, status],
        config,
    )

    assert layout.blocks[0].transform is UpdateTransform.LOG
    np.testing.assert_allclose(ensemble.transformed_state[:, 0], jnp.log(jnp.asarray([1.0, 2.0])))

    identity_config = EstimatorConfig(
        coordinates=("plant.reactor",),
        process_noise_covariance=jnp.zeros((1, 1)),
        measurement_covariance=jnp.asarray([[0.1]]),
    )
    identity_ensemble, identity_layout = make_ensemble(
        model,
        [handle, second_handle],
        [params, params],
        [sensors, sensors],
        [status, status],
        identity_config,
    )
    assert identity_layout.blocks[0].transform is UpdateTransform.IDENTITY
    np.testing.assert_allclose(identity_ensemble.transformed_state[:, 0], jnp.asarray([1.0, 2.0]))


def test_forecast_uses_bound_model_step_and_returns_sensors_and_status():
    """The ensemble forecast advances every opaque handle through Model.step.

    Each member retains its declared reading and accepted status after a zero-flow
    control interval.
    """
    model = _model()
    params = model.default_params()
    first, first_sensors, first_status = model.init(jax.random.key(2), params, _feed())
    second, _ = model.replace_estimation_values(first, params, {"plant.reactor": jnp.asarray([2.0])})
    volume_name = next(name for name in model.estimation_values(first, params) if name.startswith("params.nodes"))
    config = EstimatorConfig(
        coordinates=("plant.reactor", volume_name),
        process_noise_covariance=jnp.diag(jnp.asarray([0.0, 0.01])),
        measurement_covariance=jnp.asarray([[0.1]]),
    )
    ensemble, layout = make_ensemble(
        model,
        [first, second],
        [params, params],
        [first_sensors, first_sensors],
        [first_status, first_status],
        config,
    )

    def run_forecast(current: Ensemble) -> Ensemble:
        return forecast(model, model, current, layout, config, {}, _feed(0.0), jax.random.key(3))

    predicted = jax.jit(run_forecast)(ensemble)

    assert jnp.all(predicted.statuses.integration_status == first_status.integration_status)
    assert jnp.allclose(predicted.sensors["concentration"][:, 0], jnp.asarray([1.0, 2.0]), atol=1e-6)
    assert not jnp.allclose(predicted.params.nodes["reactor"].volume, jnp.ones((2,)))


def test_sqrt_ensemble_update_matches_sample_moment_kalman_step():
    """The state-space square-root update matches the finite-sample Kalman step.

    The forecast includes realized process noise on the drifting volume parameter;
    comparison uses its sampled prior moments. Tolerance scales float32 precision by
    the measured condition numbers of the prior and innovation covariances.
    """
    ensemble_size = 512
    prior_mean = jnp.asarray([5.0, 2.0])
    prior_covariance = jnp.diag(jnp.asarray([1.0, 0.25]))
    measurement_covariance = jnp.asarray([[0.4]])
    observation = jnp.asarray([5.4])
    prior_values = jax.random.multivariate_normal(
        jax.random.key(13), prior_mean, prior_covariance, shape=(ensemble_size,)
    )
    model = _model(float(prior_mean[0]))
    params = model.default_params()
    initial_handle, _, initial_status = model.init(jax.random.key(14), params, _feed())
    volume_name = next(name for name in model.estimation_values(initial_handle, params) if name.startswith("params.nodes"))
    member_pairs = [
        model.replace_estimation_values(
            initial_handle,
            params,
            {"plant.reactor": value[0:1], volume_name: value[1]},
        )
        for value in prior_values
    ]
    handles = [handle for handle, _ in member_pairs]
    member_params = [member_params for _, member_params in member_pairs]
    sensors = [{"concentration": value[0:1]} for value in prior_values]
    config = EstimatorConfig(
        coordinates=("plant.reactor", volume_name),
        process_noise_covariance=jnp.diag(jnp.asarray([0.0, 0.04])),
        measurement_covariance=measurement_covariance,
    )
    ensemble, layout = make_ensemble(
        model,
        handles,
        member_params,
        sensors,
        [initial_status] * ensemble_size,
        config,
    )
    forecast_key = jax.random.key(15)

    def run_forecast(current: Ensemble):
        return forecast(model, model, current, layout, config, {}, _feed(0.0), forecast_key)

    forecasted = jax.jit(run_forecast)(ensemble)
    noise_key, _ = jax.random.split(forecast_key)
    eigenvalues, eigenvectors = jnp.linalg.eigh(config.process_noise_covariance)
    noise_root = (eigenvectors * jnp.sqrt(jnp.maximum(eigenvalues, 0.0))) @ eigenvectors.T
    drawn_noise = jax.random.normal(noise_key, (ensemble_size, 2)) @ noise_root.T
    assert jnp.allclose(
        forecasted.transformed_state,
        ensemble.transformed_state + drawn_noise,
        rtol=2e-5,
        atol=2e-5,
    )
    assert jnp.var(drawn_noise[:, 1]) > 0.0

    prior = forecasted.transformed_state
    predicted_sensors = forecasted.sensors["concentration"].reshape((ensemble_size, 1))
    prior_mean = jnp.mean(prior, axis=0)
    sensor_mean = jnp.mean(predicted_sensors, axis=0)
    prior_anomalies = prior - prior_mean
    sensor_anomalies = predicted_sensors - sensor_mean
    prior_covariance = prior_anomalies.T @ prior_anomalies / (ensemble_size - 1)
    cross_covariance = prior_anomalies.T @ sensor_anomalies / (ensemble_size - 1)
    innovation_covariance = (
        sensor_anomalies.T @ sensor_anomalies / (ensemble_size - 1) + measurement_covariance
    )
    expected_mean = prior_mean + cross_covariance @ jnp.linalg.solve(
        innovation_covariance, observation - sensor_mean
    )
    expected_covariance = prior_covariance - cross_covariance @ jnp.linalg.solve(
        innovation_covariance, cross_covariance.T
    )

    def run_assimilation(current: Ensemble):
        return assimilate(model, model, current, layout, config, {"concentration": observation})

    result = jax.jit(run_assimilation)(forecasted)
    analyzed = result.ensemble.transformed_state
    sample_mean = jnp.mean(analyzed, axis=0)
    analyzed_anomalies = analyzed - sample_mean
    sample_covariance = analyzed_anomalies.T @ analyzed_anomalies / (ensemble_size - 1)
    condition = jnp.maximum(
        jnp.linalg.cond(prior_covariance), jnp.linalg.cond(innovation_covariance)
    )
    tolerance = 64.0 * jnp.finfo(analyzed.dtype).eps * condition

    assert jnp.allclose(sample_mean, expected_mean, rtol=tolerance, atol=tolerance * jnp.max(jnp.abs(expected_mean)))
    assert jnp.allclose(
        sample_covariance,
        expected_covariance,
        rtol=tolerance,
        atol=tolerance * jnp.max(jnp.abs(expected_covariance)),
    )
    assert result.identifiability.nullspace_participation[1] > 0.9


def test_identifiability_report_names_unobserved_state_direction():
    """A sensor map that omits one state marks that coordinate unobservable.

    The report retains singular values and nullspace participation beside its mask so
    callers can inspect weak as well as exactly absent sensor information.
    """
    first = jnp.linspace(-1.0, 1.0, 64)
    second = jnp.cos(jnp.linspace(0.0, 2.0 * jnp.pi, 64))
    second = second - (second @ first / (first @ first)) * first
    states = jnp.stack((first, second), axis=1)
    sensors = first[:, None]

    report = identifiability_report(states, sensors, ("state.x", "params.k"))

    assert report.coordinate_names == ("state.x", "params.k")
    assert int(report.rank) == 1
    assert jnp.array_equal(report.unobservable, jnp.asarray([False, True]))


def test_ensemble_update_converges_to_multistep_augmented_kalman_filter():
    """The ETKF approaches the exact filter for state plus drifting parameter.

    The tolerance and expected N scaling are calibrated by the tracked script
    `domains/process-control/scripts/calibrate_estimation_kf.py`: its 128-seed
    5th–95th percentile error ratio is 0.206–1.140 around the expected 0.5.
    """
    transition = jnp.asarray([[0.92, 0.12], [0.0, 1.0]])
    observation_matrix = jnp.asarray([[1.0, 0.7]])
    process_covariance = jnp.asarray([[0.025, 0.0], [0.0, 0.008]])
    measurement_covariance = jnp.asarray([[0.04]])
    initial_mean = jnp.asarray([4.0, 1.5])
    initial_covariance = jnp.asarray([[0.45, 0.08], [0.08, 0.16]])
    true_state = jnp.asarray([4.3, 1.65])
    observations = []
    for index in range(8):
        true_state = transition @ true_state
        observations.append((observation_matrix @ true_state)[0] + 0.03 * jnp.sin(index + 0.4))

    mean = np.asarray(initial_mean)
    covariance = np.asarray(initial_covariance)
    reference: list[tuple[np.ndarray, np.ndarray]] = []
    for observation in observations:
        mean = np.asarray(transition) @ mean
        covariance = np.asarray(transition) @ covariance @ np.asarray(transition).T + np.asarray(process_covariance)
        innovation_variance = (
            np.asarray(observation_matrix) @ covariance @ np.asarray(observation_matrix).T
            + np.asarray(measurement_covariance)
        )
        gain = covariance @ np.asarray(observation_matrix).T @ np.linalg.inv(innovation_variance)
        mean = mean + (gain @ (np.asarray([observation]) - np.asarray(observation_matrix) @ mean)).ravel()
        covariance = covariance - gain @ np.asarray(observation_matrix) @ covariance
        covariance = (covariance + covariance.T) / 2.0
        reference.append((mean.copy(), covariance.copy()))

    def run(ensemble_size: int) -> tuple[np.ndarray, np.ndarray]:
        members = jax.random.multivariate_normal(
            jax.random.key(13), initial_mean, initial_covariance, shape=(ensemble_size,)
        )
        errors = []
        for observation, (expected_mean, expected_covariance) in zip(observations, reference, strict=True):
            members = members @ transition.T + jax.random.multivariate_normal(
                jax.random.fold_in(jax.random.key(13), len(errors) + 100),
                jnp.zeros((2,)),
                process_covariance,
                shape=(ensemble_size,),
            )
            predicted = members @ observation_matrix.T
            members = _etkf_update(members, predicted, jnp.asarray([observation]), measurement_covariance)
            sample_mean = jnp.mean(members, axis=0)
            anomalies = members - sample_mean
            sample_covariance = anomalies.T @ anomalies / (ensemble_size - 1)
            errors.append(
                (
                    np.linalg.norm(np.asarray(sample_mean) - expected_mean),
                    np.linalg.norm(np.asarray(sample_covariance) - expected_covariance),
                )
            )
        return np.asarray(errors), np.asarray([value[0] + value[1] for value in errors])

    small_errors, small_total = run(1_024)
    large_errors, large_total = run(4_096)
    np.testing.assert_array_less(large_errors, small_errors)
    ratio = np.mean(large_total) / np.mean(small_total)

    assert 0.20 < ratio < 1.15
    assert np.max(large_errors[:, 0]) < 0.04
    assert np.max(large_errors[:, 1]) < 0.02
