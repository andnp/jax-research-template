"""Contracts for selecting valid historian windows."""

import jax.numpy as jnp
from process_control.sysid.resampling import canonicalize
from process_control.sysid.trace import SignalRole, SignalSeries, SignalSpec
from process_control.sysid.windows import WindowSpec, select_windows


def test_select_windows_respects_validity_masks_and_coverage() -> None:
    """Select only windows satisfying both measured and operating masks."""
    time = jnp.arange(5.0)
    trace = canonicalize(
        (
            SignalSeries(
                time,
                jnp.arange(5.0),
                SignalSpec("y", SignalRole.MEASUREMENT, "dimensionless"),
                valid=jnp.array([True, True, False, True, True]),
            ),
        ),
        time,
        1.0,
    )
    trace.arrays.masks["operating"] = jnp.array([True, True, True, False, True])

    windows = select_windows(trace, WindowSpec(2, 1, 0.5), ("y",), ("operating",))

    assert [(window.start, window.stop, window.valid_count) for window in windows] == [
        (0, 2, 2),
        (1, 3, 1),
        (3, 5, 1),
    ]
