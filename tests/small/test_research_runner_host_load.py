"""The host's CPU load is read from the aggregate ``/proc/stat`` line and averaged over a run."""

import pytest
from research_runner.host_load import CpuTimes, mean_busy_cores, parse_cpu_times

PROC_STAT = """\
cpu  100 20 30 800 10 5 5 2 7 3
cpu0 50 10 15 400 5 2 3 1 3 1
cpu1 50 10 15 400 5 3 2 1 4 2
intr 12345 0 0
ctxt 99999
"""


def test_busy_time_excludes_idle_and_iowait_from_the_aggregate_line() -> None:
    """Idle and iowait are not busy; user, nice, system, irq, softirq and steal are."""
    times = parse_cpu_times(PROC_STAT)

    assert times == CpuTimes(busy=162, total=972)


def test_guest_time_is_not_counted_twice() -> None:
    """Guest columns are already included in user and nice, so they add nothing to the total."""
    with_guest = parse_cpu_times("cpu  100 20 30 800 10 5 5 2 7 3\n")
    without_guest = parse_cpu_times("cpu  100 20 30 800 10 5 5 2 0 0\n")

    assert with_guest == without_guest


def test_a_stat_without_an_aggregate_line_is_rejected() -> None:
    """Per-CPU lines alone do not describe the host, so parsing fails loudly."""
    with pytest.raises(ValueError, match="cpu"):
        parse_cpu_times("cpu0 50 10 15 400 5 2 3 1 0 0\nintr 1 0\n")


def test_a_half_busy_four_cpu_interval_averages_two_busy_cores() -> None:
    """Half of the time spent busy across four CPUs is two cores' worth of load."""
    start = CpuTimes(busy=100, total=1000)
    end = CpuTimes(busy=300, total=1400)

    assert mean_busy_cores(start, end, cpus=4) == 2.0


def test_an_interval_with_no_elapsed_ticks_has_no_mean_load() -> None:
    """Two identical readings cover no time, so the load is undefined."""
    reading = CpuTimes(busy=100, total=1000)

    assert mean_busy_cores(reading, reading, cpus=4) is None
