"""Small contracts for historian loading onto the canonical trace."""

from datetime import UTC, datetime

import jax.numpy as jnp
import polars as pl
from process_control.historian import HistorianMap, TagBinding, load_historian
from process_control.model import ExogenousSpec, Interface


def test_loader_resamples_and_maps_exogenous_values() -> None:
    """Aggregate half-open UTC bins and bind the mapped signal to the interface."""
    frame = pl.DataFrame(
        {
            "time": [
                datetime(2024, 1, 1, 0, 0, 10, tzinfo=UTC),
                datetime(2024, 1, 1, 0, 0, 40, tzinfo=UTC),
                datetime(2024, 1, 1, 0, 1, 10, tzinfo=UTC),
            ],
            "feed": [1.0, 3.0, 6.0],
        }
    )
    mapping = HistorianMap(
        "time",
        60.0,
        (TagBinding("feed", "m3/h", "exogenous.feed", "m3/h"),),
    )
    interface = Interface(
        actions=(),
        exogenous=(ExogenousSpec("feed", "signal.feed", shape=(), unit="m3/h", low=0.0, high=10.0),),
        sensors=(),
    )

    trace = load_historian(frame, mapping, interface)

    assert jnp.array_equal(trace.arrays.exogenous["feed"], jnp.array([2.0, 6.0]))
    assert trace.n_steps == 2


def test_loader_fills_gaps_and_flags_out_of_bounds_values() -> None:
    """Fill internal gaps while preserving observation and validity provenance."""
    frame = pl.DataFrame(
        {
            "time": [
                datetime(2024, 1, 1, 0, 0, 10, tzinfo=UTC),
                datetime(2024, 1, 1, 0, 2, 10, tzinfo=UTC),
            ],
            "feed": [1.0, 6.0],
        }
    )
    mapping = HistorianMap(
        "time",
        60.0,
        (TagBinding("feed", "m3/h", "exogenous.feed", "m3/h", scale=2.0),),
    )
    interface = Interface(
        actions=(),
        exogenous=(ExogenousSpec("feed", "signal.feed", shape=(), unit="m3/h", low=0.0, high=10.0),),
        sensors=(),
    )

    trace = load_historian(frame, mapping, interface)

    feed = trace.arrays.exogenous["feed"]
    assert isinstance(feed, jax.Array)
    assert jnp.array_equal(feed, jnp.array([2.0, 2.0, 12.0]))
    assert jnp.array_equal(trace.arrays.masks["observed:feed"], jnp.array([True, False, True]))
    assert jnp.array_equal(trace.arrays.in_bounds[:, 0], jnp.array([True, True, False]))
