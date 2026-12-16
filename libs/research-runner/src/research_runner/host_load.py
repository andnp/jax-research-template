from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

_PROC_STAT = Path("/proc/stat")


@dataclass(frozen=True, slots=True)
class CpuTimes:
    """Busy and total jiffies summed over every CPU since boot."""

    busy: int
    total: int


def parse_cpu_times(stat: str) -> CpuTimes:
    """Read the aggregate ``cpu`` line of ``/proc/stat``; idle and iowait are not busy."""
    for line in stat.splitlines():
        fields = line.split()
        if fields and fields[0] == "cpu":
            # Guest time is already counted in user and nice, so only the first eight columns are summed.
            user, nice, system, idle, iowait, irq, softirq, steal = (int(value) for value in fields[1:9])
            total = user + nice + system + idle + iowait + irq + softirq + steal
            return CpuTimes(busy=total - idle - iowait, total=total)
    raise ValueError("no aggregate 'cpu' line in /proc/stat")


def read_cpu_times() -> CpuTimes | None:
    """Return the host's CPU times, or None where ``/proc/stat`` cannot be read."""
    try:
        return parse_cpu_times(_PROC_STAT.read_text())
    except OSError:
        return None


def mean_busy_cores(start: CpuTimes, end: CpuTimes, cpus: int) -> float | None:
    """Average number of busy cores between two readings, or None when no time passed."""
    delta_total = end.total - start.total
    if delta_total <= 0:
        return None
    return (end.busy - start.busy) / delta_total * cpus
