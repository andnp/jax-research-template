#!/usr/bin/env bash
# Count user-space instructions per env step for each named benchmark (thousands, per lane-step).
#
# Wall-clock throughput on a shared machine varies twofold between identical runs; instruction counts do not.
# Each benchmark runs twice under `perf stat` with one and with eleven warm repeats of the same compiled rollout,
# and the difference is divided by the extra lane-steps, which cancels compilation and start-up.
# Each run is pinned to one core (CORE, default the last) and killed after LIMIT (default 30m): NPROC alone does
# not stop XLA from spreading over every core, and an unbounded run once held the shared machine for seven hours.
# Usage, from the package directory: scripts/count_env_instructions.sh chlorine reject_water ...
set -euo pipefail

seeds=4
steps=600
core=${CORE:-$(($(nproc) - 1))}
limit=${LIMIT:-30m}

count() {
    NPROC=1 timeout "$limit" taskset -c "$core" perf stat -e instructions:u -x, \
        uv run python scripts/benchmark_env_throughput.py --lanes "$seeds" --steps "$steps" --repeats "$2" "$1" \
        2>&1 >/dev/null | grep instructions | cut -d, -f1
}

for name in "$@"; do
    once=$(count "$name" 1)
    many=$(count "$name" 11)
    python3 -c "print(f'$name {($many - $once) / (10 * $seeds * $steps) / 1e3:.1f} k-instructions per lane-step')"
done
