"""Small contracts for historian resampling, masks, and UTC alignment."""

import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest
from process_control.historian import (
    HistorianMap,
    MaskPredicate,
    TagBinding,
    evaluate_masks,
    load_historian,
)
from process_control.model import ExogenousSpec, Interface, SensorSpec
from process_control.sysid.resampling import ResamplingMethod
from process_control.sysid.trace import SamplingKind


def _interface() -> Interface:
    return Interface(
        actions=(),
        exogenous=(
            ExogenousSpec(
                "feed",
                "signal.feed",
                "mol/m3",
                shape=(),
                unit="mol/m3",
                low=0.0,
                high=10.0,
            ),
        ),
        sensors=(),
    )


def _mapping() -> HistorianMap:
    return HistorianMap(
        "time",
        60.0,
        (
            TagBinding("feed", "mol/s", "exogenous.feed", "mol/m3", scale=2.0),
            TagBinding("fan", "ratio", mode=True),
        ),
    )


def test_loader_aligns_utc_bins_converts_units_and_retains_observation_masks() -> None:
    """Aggregate half-open bins and preserve observation provenance.

    Converted exogenous values are filled while their original masks remain available.
    """
    frame = pl.DataFrame(
        {
            "time": [
                datetime(2024, 1, 1, 0, 0, 10, tzinfo=UTC),
                datetime(2024, 1, 1, 0, 0, 40, tzinfo=UTC),
                datetime(2024, 1, 1, 0, 2, 5, tzinfo=UTC),
            ],
            "feed": [1.0, 3.0, 6.0],
            "fan": [0.0, 1.0, 1.0],
        }
    )

    trace = load_historian(
        frame,
        _mapping(),
        _interface(),
        (
            MaskPredicate("fan_running", "gt", "fan", threshold=0.5),
            MaskPredicate("mode_ok", "not_in", "fan", values=(4.0, 2.0, 0.0)),
            MaskPredicate("scored", "and", operands=("observed:feed", "fan_running", "mode_ok")),
        ),
    )

    feed = trace.arrays.exogenous["feed"]
    assert isinstance(feed, jax.Array)
    assert feed.shape == (3,)
    assert jnp.allclose(feed, jnp.array([4.0, 4.0, 12.0]))
    assert jnp.array_equal(trace.arrays.valid, jnp.array([[True, True], [False, False], [True, True]]))
    assert jnp.array_equal(trace.arrays.masks["observed:feed"], jnp.array([True, False, True]))
    assert jnp.array_equal(~trace.arrays.masks["observed:feed"], jnp.array([False, True, False]))
    assert "gap:feed" not in trace.arrays.masks
    assert jnp.array_equal(trace.arrays.masks["fan_running"], jnp.array([False, False, True]))
    assert jnp.array_equal(trace.modes["fan"], jnp.array([0, 0, 1], dtype=jnp.int32))
    assert jnp.array_equal(trace.arrays.masks["mode_ok"], jnp.array([False, False, True]))
    assert jnp.array_equal(trace.arrays.masks["scored"], jnp.array([False, False, True]))
    assert trace.time_ns is not None
    assert np.array_equal(
        trace.time_ns,
        np.asarray([1_704_067_200_000_000_000 + minute * 60_000_000_000 for minute in range(3)]),
    )


def test_loader_carries_measurement_sampling_kind_into_trace_schema() -> None:
    """Keep point-versus-bucket semantics attached to historian measurements."""
    start = datetime(2024, 1, 1, tzinfo=UTC)
    frame = pl.DataFrame(
        {"time": [start, start + timedelta(seconds=60)], "level": [1.0, 2.0]}
    )
    mapping = HistorianMap(
        "time",
        60.0,
        (TagBinding("level", "m", "sensor.level", "m", sampling_kind=SamplingKind.BUCKET),),
    )
    interface = Interface((), (), (SensorSpec("level", (), "m", 0.0, 3.0, "tank.level"),))

    trace = load_historian(frame, mapping, interface)

    assert trace.schema.measurements[0].sampling_kind is SamplingKind.BUCKET


def test_mode_membership_uses_rounded_integer_mode_after_bucket_mean() -> None:
    """Membership masks use the trace's integer encoding for declared modes.

    A raw bucket mean of 3.6 rounds to the shutdown code 4.
    """
    frame = pl.DataFrame(
        {
            "time": [
                datetime(2024, 1, 1, tzinfo=UTC),
                datetime(2024, 1, 1, 0, 0, 30, tzinfo=UTC),
            ],
            "mode": [3.2, 4.0],
        }
    )
    mapping = HistorianMap("time", 60.0, (TagBinding("mode", "dimensionless", mode=True),))

    trace = load_historian(
        frame,
        mapping,
        Interface((), (), ()),
        (MaskPredicate("shutdown", "in", "mode", values=(4.0,)),),
    )

    assert jnp.allclose(trace.channels["mode"], jnp.array([3.6]))
    assert jnp.array_equal(trace.modes["mode"], jnp.array([4], dtype=jnp.int32))
    assert jnp.array_equal(trace.arrays.masks["shutdown"], jnp.array([True]))


def test_empty_and_nonfinite_membership_predicates_follow_boolean_semantics() -> None:
    """Empty sets and non-finite channel values have defined membership results."""
    channels = {"mode": jnp.array([1.0, jnp.nan, 2.0])}
    modes = {"mode": jnp.array([1, 0, 2], dtype=jnp.int32)}
    source_masks = {"observed:mode": jnp.ones((3,), dtype=jnp.bool_)}

    masks = evaluate_masks(
        (
            MaskPredicate("in_empty", "in", "mode"),
            MaskPredicate("not_in_empty", "not_in", "mode"),
            MaskPredicate("not_in_mode", "not_in", "mode", values=(1.0,)),
        ),
        channels,
        modes,
        source_masks,
    )

    assert jnp.array_equal(masks["in_empty"], jnp.array([False, False, False]))
    assert jnp.array_equal(masks["not_in_empty"], jnp.array([True, False, True]))
    assert jnp.array_equal(masks["not_in_mode"], jnp.array([False, False, True]))


def test_historian_bins_use_integer_nanoseconds_across_long_float32_grids() -> None:
    """Keep a sample just before a year-scale edge in the earlier UTC bucket."""
    period_ns = 300_000_000_000
    start_ns = np.datetime64("2020-01-01T00:00:00", "ns").astype(np.int64)
    edge_ns = start_ns + 105_120 * period_ns
    frame = pl.DataFrame(
        {
            "time": pl.Series(
                "time",
                np.asarray([start_ns, edge_ns - 1_000_000_000], dtype="datetime64[ns]"),
                dtype=pl.Datetime("ns", "UTC"),
            ),
            "value": [1.0, 9.0],
        }
    )
    mapping = HistorianMap("time", 300.0, (TagBinding("value", "dimensionless"),))

    with jax.enable_x64(False):
        trace = load_historian(frame, mapping, Interface((), (), ()))

    assert trace.n_steps == 105_120
    assert trace.time_ns is not None
    assert trace.time_ns[-1] == edge_ns - period_ns
    assert trace.channels["value"][-1] == 9.0


def test_historian_bins_one_nanosecond_before_a_two_year_edge_under_x64() -> None:
    """Use exact integer bins even when float seconds lose a nanosecond."""
    period_ns = 300_000_000_000
    start_ns = np.datetime64("2020-01-01T00:00:00", "ns").astype(np.int64)
    edge_ns = start_ns + 210_240 * period_ns
    frame = pl.DataFrame(
        {
            "time": pl.Series(
                "time",
                np.asarray([start_ns, edge_ns - 1], dtype="datetime64[ns]"),
                dtype=pl.Datetime("ns", "UTC"),
            ),
            "value": [1.0, 9.0],
        }
    )
    mapping = HistorianMap("time", 300.0, (TagBinding("value", "dimensionless"),))

    with jax.enable_x64(True):
        trace = load_historian(frame, mapping, Interface((), (), ()))
        assert trace.n_steps == 210_240
        assert trace.channels["value"][-1] == 9.0


def test_historian_supports_exact_tenth_second_bucket_last() -> None:
    """Bucket-last uses integer nanoseconds for a 0.1-second period."""
    start_ns = np.datetime64("2024-01-01T00:00:00", "ns").astype(np.int64)
    frame = pl.DataFrame(
        {
            "time": pl.Series(
                "time",
                np.asarray(
                    [start_ns, start_ns + 99_999_999, start_ns + 100_000_000],
                    dtype="datetime64[ns]",
                ),
                dtype=pl.Datetime("ns", "UTC"),
            ),
            "mode": [1.0, 2.0, 3.0],
        }
    )
    mapping = HistorianMap(
        "time",
        0.1,
        (TagBinding("mode", "dimensionless", aggregation=ResamplingMethod.BUCKET_LAST),),
    )

    trace = load_historian(frame, mapping, Interface((), (), ()))

    assert trace.n_steps == 2
    assert jnp.array_equal(trace.channels["mode"], jnp.array([2.0, 3.0]))


@pytest.mark.parametrize("use_x64", [False, True])
def test_loader_preserves_caller_selected_trace_dtype(use_x64: bool) -> None:
    """Follow the caller's JAX precision setting.

    Loading must not change the process-wide precision configuration.
    """
    frame = pl.DataFrame(
        {
            "time": [datetime(2024, 1, 1, tzinfo=UTC)],
            "feed": [2.0],
            "fan": [1.0],
        }
    )
    initial = jax.config.jax_enable_x64

    with jax.enable_x64(use_x64):
        trace = load_historian(frame, _mapping(), _interface())
        expected = jnp.float64 if use_x64 else jnp.float32
        assert trace.arrays.disturbances.dtype == expected
        feed = trace.arrays.exogenous["feed"]
        assert isinstance(feed, jax.Array)
        assert feed.dtype == expected

    assert jax.config.jax_enable_x64 == initial


def test_loader_rejects_ambiguous_naive_local_time() -> None:
    """Reject ambiguous local timestamps during daylight-saving fallback.

    Callers must provide an unambiguous timezone-aware instant.
    """
    frame = pl.DataFrame(
        {
            "time": [datetime(2024, 11, 3, 1, 30)],
            "feed": [2.0],
            "fan": [1.0],
        }
    )
    mapping = HistorianMap(
        "time",
        60.0,
        (
            TagBinding("feed", "mol/m3", "exogenous.feed", "mol/m3"),
            TagBinding("fan", "ratio"),
        ),
        source_timezone="America/Edmonton",
    )

    with pytest.raises(ValueError, match="timestamps are ambiguous or nonexistent"):
        load_historian(frame, mapping, _interface())


def test_loader_requires_a_timezone_for_naive_timestamps() -> None:
    """Reject naive local timestamps without an explicit source timezone.

    The loader must not guess whether a wall-clock value means UTC.
    """
    frame = pl.DataFrame(
        {
            "time": [datetime(2024, 1, 1)],
            "feed": [2.0],
            "fan": [1.0],
        }
    )

    with pytest.raises(ValueError, match="explicit source_timezone"):
        load_historian(frame, _mapping(), _interface())


def test_mask_predicate_rejects_undefined_operations() -> None:
    """Reject predicates outside the declared language.

    The mask interface accepts only threshold, membership, and boolean operations.
    """
    with pytest.raises(ValueError, match="unsupported"):
        MaskPredicate("bad", "callback")


def test_package_import_does_not_require_polars() -> None:
    """Keep Polars optional until historian loading is invoked.

    Importing the core package must work while Polars imports are blocked.
    """
    script = """
import builtins
import sys

real_import = builtins.__import__
def blocked_import(name, *args, **kwargs):
    if name == 'polars' or name.startswith('polars.'):
        raise ModuleNotFoundError("No module named 'polars'")
    return real_import(name, *args, **kwargs)

builtins.__import__ = blocked_import
import process_control
assert 'polars' not in sys.modules
from process_control.historian import load_historian
try:
    load_historian(None, None, None)
except ImportError as error:
    assert 'optional process-control historian extra' in str(error)
else:
    raise AssertionError('historian loading should require the optional extra')
"""
    source = Path(__file__).parents[2] / "src"
    environment = os.environ | {"PYTHONPATH": str(source)}

    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert result.returncode == 0, result.stderr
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
        exogenous=(ExogenousSpec("feed", "signal.feed", "m3/h", shape=(), unit="m3/h", low=0.0, high=10.0),),
        sensors=(),
    )

    trace = load_historian(frame, mapping, interface)

    feed = trace.arrays.exogenous["feed"]
    assert isinstance(feed, jax.Array)
    assert jnp.array_equal(feed, jnp.array([2.0, 2.0, 12.0]))
    assert jnp.array_equal(trace.arrays.masks["observed:feed"], jnp.array([True, False, True]))
    assert jnp.array_equal(trace.arrays.in_bounds[:, 0], jnp.array([True, True, False]))
