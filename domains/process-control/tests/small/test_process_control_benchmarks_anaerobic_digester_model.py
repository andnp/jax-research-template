import jax
import jax.numpy as jnp
from process_control.integration_records import AdvanceStatus
from process_control_benchmarks.anaerobic_digester.config import AnaerobicDigesterConfig
from process_control_benchmarks.anaerobic_digester.model import build_anaerobic_digester_model


def test_model_declares_feed_temperature_actions_and_sensor_contract() -> None:
    """Expose the two legacy control actions and seven measured observation channels."""
    model = build_anaerobic_digester_model(AnaerobicDigesterConfig())

    assert tuple(spec.name for spec in model.specs.actions) == ("feed_flow", "temperature_setpoint")
    assert tuple(spec.name for spec in model.specs.sensors) == (
        "feed_flow",
        "temperature",
        "feed_cod",
        "biogas_flow",
        "biogas_flow_ideal",
        "methane_fraction",
        "vfa",
        "vfa_ideal",
        "ph",
        "ph_ideal",
        "alkalinity",
    )
    assert tuple(spec.name for spec in model.specs.exogenous) == ("feed_cod",)
    biogas = next(ledger for ledger in model.flowsheet.ledgers if ledger.name == "digester.biogas")
    assert biogas.units == {"moles": "mol/h", "methane": "mol/h", "carbon_dioxide": "mol/h"}


def test_model_initializes_with_declared_ideal_process_sensors() -> None:
    """Initialize from the feed-COD scenario and expose finite ideal process readings."""
    model = build_anaerobic_digester_model(AnaerobicDigesterConfig())
    handle, sensors, status = model.init(
        jax.random.PRNGKey(0), model.default_params(), {"feed_cod": jnp.asarray(30_000.0)}
    )
    del handle

    assert status.integration_status == AdvanceStatus.SUCCESS
    assert not status.held_last_good
    assert jnp.all(jnp.isfinite(jnp.stack(tuple(sensors.values()))))
    assert sensors["feed_flow"] == AnaerobicDigesterConfig().q_feed_min
    assert sensors["biogas_flow_ideal"] > 0.0
    assert 0.0 <= sensors["methane_fraction"] <= 1.0
