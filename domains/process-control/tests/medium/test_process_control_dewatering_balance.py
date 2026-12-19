"""Check independent water and solids balances for the dewatering press."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from process_control.conservation.balance import check_conservation
from process_control.instrumentation import RampPumpParams
from process_control.integration_records import AdvanceStatus
from process_control.inventory import HoldupState
from process_control.streams import Stream
from process_control_benchmarks.dewatering.config import DewateringConfig
from process_control_benchmarks.dewatering.environment import make_dewatering_environment
from process_control_benchmarks.dewatering.scenario import exogenous


def test_dewatering_step_closes_tank_water_and_solids() -> None:
    """A constant feed reaches the crest during a press interval.

    Initial and incoming TSS match, so cake and filtrate rates are constant.
    Only spill needs a partial-interval integral. Convert grams to kg once.
    """
    config = DewateringConfig(tank_init_fraction=0.995, q_in_mean=45.0)
    environment = make_dewatering_environment(config)
    params = environment.default_params().model_params
    instruments = dict(params.instruments)
    for pump_name in ("press.polymer_dose", "press.belt_flow"):
        pump_params = instruments[pump_name]
        assert isinstance(pump_params, RampPumpParams)
        instruments[pump_name] = replace(pump_params, ramp_rate=jnp.asarray(1e9))
    params = replace(params, instruments=instruments)
    feed = exogenous(jnp.asarray(config.feed_tss_mean), jnp.asarray(config.q_in_mean), jnp.asarray(1.0))
    handle, _, initial_status = environment.model.init(jax.random.key(4), params, feed)
    action = {"polymer_dose": jnp.asarray(75.0), "belt_flow": jnp.asarray(30.0)}
    next_handle, sensors, status = environment.model.step(handle, action, feed, jax.random.key(5), params)
    assert initial_status.integration_status == AdvanceStatus.SUCCESS
    assert status.integration_status == AdvanceStatus.SUCCESS
    assert not status.held_last_good
    valid = (status.plant_valid & status.sensors_valid & status.exogenous_valid)[None]

    before = environment.model.inspect(handle)
    after = environment.model.inspect(next_handle)
    before_tank = before["plant.tank"].value
    after_tank = after["plant.tank"].value
    assert isinstance(before_tank, HoldupState)
    assert isinstance(after_tank, HoldupState)
    dt = jnp.asarray(config.dt_h)
    feed_volume = jnp.asarray(config.q_in_mean) * dt
    feed_solids = feed_volume * jnp.asarray(config.feed_tss_mean) / 1000.0
    press_stream = after["stream.press.filtrate"].value
    cake_stream = after["stream.press.cake"].value
    assert isinstance(press_stream, Stream)
    assert isinstance(cake_stream, Stream)
    press_volume = sensors["cake_volume"] + press_stream.flow * dt
    spill = sensors["overflow_volume"]
    assert float(spill) == pytest.approx(0.45, abs=2e-5)
    assert float(press_volume) == pytest.approx(30.0 * config.dt_h, abs=2e-5)
    assert float(sensors["polymer_mass"]) == pytest.approx(75.0 * 30.0 * config.dt_h / 1000.0, abs=2e-6)
    inventory = jnp.stack([before_tank.volume_m3, after_tank.volume_m3])
    flows = {"feed": feed_volume[None], "press": -press_volume[None]}
    assert not check_conservation(inventory, flows, valid=valid, atol=2e-5).passed[0]
    water = check_conservation(inventory, {**flows, "spill": -spill[None]}, valid=valid, atol=2e-5)
    assert water.passed[0]

    cake_solids = cake_stream.flow * cake_stream.components[0] * dt / 1000.0
    solids = check_conservation(
        jnp.stack([before_tank.amount_coordinates[0], after_tank.amount_coordinates[0]]) / 1000.0,
        {
            "feed": feed_solids[None],
            "cake": -cake_solids[None],
            "filtrate": -sensors["filtrate_solids_kg"][None],
            "overflow": -(spill * config.feed_tss_mean / 1000.0)[None],
        },
        valid=valid,
        atol=2e-4,
    )
    assert solids.passed[0]
