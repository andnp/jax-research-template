# Technical Specification: Parallel local experiment runs

- **Status:** Implemented (2026-09-29); decision recorded in ADR 013. Device balancing (4.6) proposed 2026-12-15, ADR 019;
  runtime estimator (4.7) proposed 2026-12-15
- **Owner:** Andy
- **Created:** 2026-09-29
- **Touches:** `cli/` (`research experiment run`), `libs/research-runner`, `libs/experiment-definition`
- **Replaces:** `projects/actor-free-qrc/scripts/run_parallel.py`, and the affinity-based `RESEARCH_MAX_CPUS`

## 1. Problem

`research experiment run` is one process that executes its batches one after another. Using a many-core machine
today means hand-slicing a sweep into several processes, and that has failed in practice:

- **No core control that holds.** `RESEARCH_MAX_CPUS` narrows the process's CPU affinity while JAX starts up
  (`cli/src/research_cli/cpu_cap.py`), to the *lowest-numbered* N CPUs, then restores full affinity. It sizes XLA's
  thread pool but assigns no cores. The only thing that stops parallel processes oversubscribing the machine is a
  project-local launcher that pins each slice with `taskset`.
- **Concurrent reclaims crash each other.** The start-time reclaim (since removed) selected stale executions inside a transaction
  but updated them after it closed, so two runners can both fail the same execution, and the second crashes with
  `Illegal execution transition: FAILED -> FAILED` (`_execution_repository.py`).
- **Nothing knows about memory.** Two sweeps in one day were stopped by the host for low memory, with no way to
  size the number of concurrent processes to fit.
- **A kill loses whole slices.** A static group is one vmapped batch by default, and a tracked command is stopped at
  two hours, so a long group is lost whole unless `--max-runs` is set by hand.
- **Cancelling leaks processes.** Killing the launcher does not reliably stop its children.
- **A hard-killed batch blocks its runs.** A worker killed by SIGKILL or the OOM killer never reaches the handler
  that marks its execution FAILED, so the execution stays `RUNNING` and its runs are not replanned until a
  stale-reclaim threshold passes.

## 2. Goal

One command:

```bash
uv run research experiment run SPEC --spec NAME --workers W
```

`W` is the sweep's **thread budget**: the sum of the XLA CPU threads (`NPROC`) of all running workers never exceeds
`W`. The runner decides how many processes run at once and how many threads each gets, and admits a process only
when the available memory fits it. Example: with `W = 8` and two pending groups, it runs 2 processes of 4 threads.

`W` is a soft budget, not a core reservation. `NPROC` caps a worker's thread pool but does not choose which cores its
threads run on; the OS scheduler places them. To leave room for other jobs on a shared machine, pick `W` below the
free physical cores.

With `--devices cpu,gpu`, the same supervisor also runs one GPU worker beside the CPU workers and keeps both busy
(4.6).

Non-goals: Slurm and multi-node runs (`research-cluster`), more than one GPU, checkpointing inside a batch, choosing
how many seeds an experiment should have, and more than one supervisor per experiment at a time.

## 3. Verified facts the design rests on

- **`NPROC` caps XLA's CPU pool without affinity** (JAX 0.11.1, measured 2026-09-29: a jitted 512×512 matmul scan
  allowed 8 CPUs used 6.45 cores unset, 1.00 with `NPROC=1` and 3.83 with `NPROC=4`). `XLA_FLAGS` settings,
  `intra_op_parallelism_threads` and `OMP`/`MKL`/`OPENBLAS_NUM_THREADS` do not cap it.
- **Planning already supports many workers.** `plan_next_execution_batch` claims the next unsatisfied batch inside
  `BEGIN IMMEDIATE`, so concurrent runners on one `experiments.sqlite` never claim the same runs.
- **A group is more than its static values.** `list_unsatisfied_run_batches` groups pending runs by algorithm
  version, environment version, ablation, static config and vmap zone. `--only` matches hyperparameters, seed and
  ablation, so it cannot pin a worker to exactly one group.
- **A worker's batch cap is fixed for its life.** `run_experiment` passes one `max_runs_per_batch` to every
  planning call, and every distinct vmap width is a separate XLA compile. The persistent compile cache does not make
  different shapes equivalent.
- **Loading a spec imports JAX.** Project spec modules import code that imports `jax`. Importing JAX does not
  initialise a backend; only the first array operation does.

## 4. Design

### 4.1 Supervisor and workers

`--workers W` turns `run` into a **supervisor**. The supervisor loads the spec and syncs the experiment, but never
initialises a JAX backend (no array operation, no device query). It:

1. syncs the experiment, then reclaims the executions of dead owners **once**, before any worker starts;
2. lists the pending groups, each identified by a stable **group key** (4.5);
3. whenever a worker slot is free, **plans one batch** from the group with the most pending runs, at the width of
   the slot's device (`--max-runs b`, `--only`; 4.6), owned by the supervisor, and starts one **worker** for it: a
   subprocess running `research experiment execute-batch` with that batch's execution id, with the environment
   `NPROC=c` and `JAX_PLATFORMS=cpu`. Nothing is planned before a slot can run it, so nothing is left `PENDING`;
4. keeps the sum of running workers' `c` at or below `W` (4.2), and admits a worker only when its projected memory
   fits (4.3);
5. starts each worker in its own process group with the parent-death signal set to SIGTERM (`PR_SET_PDEATHSIG`), so
   the kernel stops the workers if the supervisor dies for any reason, including SIGKILL;
6. on SIGINT or SIGTERM, terminates every worker's process group and waits for it;
7. when a worker exits nonzero, is killed by a signal, or fails to start, marks FAILED those of its planned executions
   that are still `PENDING` or `RUNNING`; finished executions are untouched. Its runs are then retried by the next
   launch without a reclaim threshold. The same applies to every running worker on SIGINT or SIGTERM. A supervisor
   killed outright leaves its executions to the ownership reclaim on the next launch;
8. exits nonzero if any worker failed.

A worker runs one batch and exits; the persistent compile cache (4.4) serves later workers' compiles of the same
program. A worker that fails, or receives SIGTERM or SIGINT, fails its own execution before it exits. Workers never
reclaim.

Without `--workers`, `run` behaves as it does today.

### 4.2 Threads per worker (c) and seeds per batch (b)

**Threads.** A worker's `c` is set when it starts, from the budget not yet in use:
`c = clamp(ceil(W_free / G_waiting), 1, min(C_MAX, W_free))`, where `W_free` is `W` minus the running workers' `c`
and `G_waiting` is the number of groups not yet started. A worker starts only when `W_free ≥ 1`. This spreads the
whole budget: `W = 8` over three groups gives 3, 3 and 2. With many groups every worker gets one thread, which
profiling found gives the best sweep throughput. `C_MAX` defaults to 8, a tuning value measured on this machine (one
CCD's physical cores), not a topology guarantee. Running workers keep their `c`, because the pool size is fixed when
JAX starts. `--cores-per-worker C` sets `c` for every worker instead.

**Seeds per batch.** `b` is fixed for the sweep: `--max-runs` if given, else the spec's `max_runs_per_batch`, else the
whole group (today's default). With `--strategy auto`, the runtime estimator chooses it (4.7).

**Order.** A free slot takes the group with the most pending runs. This is a heuristic; run count is not cost.

**Telemetry.** Every execution records, in its metadata, `runtime.nproc`, `runtime.batch_runs`,
`runtime.wall_seconds` and `runtime.peak_rss_bytes` (the worker process's `ru_maxrss`). This is the data a later
automatic sizing policy needs.

### 4.3 Memory admission

Before starting each worker the supervisor re-reads `MemAvailable` from `/proc/meminfo`, so memory used by other
jobs since the sweep started is seen. A worker is admitted if

`MemAvailable − reserve ≥ projection(new) + Σ_running max(0, projection(w) − current RSS(w))`,

the second term being the growth still to come from running workers. The reserve is 4 GiB;
`--memory-reserve GB` overrides it. A worker's **projection** is the largest peak RSS any completed worker of this
sweep has reported (from telemetry), else `--worker-memory GB` (default 4). This is a heuristic, not a bound.

If a worker does not fit, the supervisor waits, whether for one of its own workers to finish or for other jobs to free
memory; it logs once when it is waiting on other jobs alone. Only when none of its workers is running and the projection
exceeds total memory above the reserve, which waiting cannot fix, does it exit with an error naming the projection and
the machine's memory.

### 4.4 Compile cache

The runner configures JAX's persistent compilation cache before loading an experiment spec or compiling a batch.
`RESEARCH_JAX_CACHE_DIR` selects its directory; when unset, the runner uses `$XDG_CACHE_HOME/research-runner/jax`,
or `~/.cache/research-runner/jax` when XDG is unset. Setting `RESEARCH_JAX_CACHE_DIR` to the empty string disables
the cache, including for tests. Plain runs and supervisor workers use the same policy and directory.

The runner stores every compile (`jax_persistent_cache_min_compile_time_secs=0` and
`jax_persistent_cache_min_entry_size_bytes=-1`) and caps the cache at 20 GiB with JAX's bounded LRU cache. The
`filelock` dependency serializes reads, writes and eviction across worker processes. Reusing a cache skips compiling
the same executable across processes when its shapes and static program structure match; runtime traced values may
change, but a different vmap batch size requires a distinct executable.

### 4.5 Changes to planning and the database

- **Group key.** `RunBatch` carries `group_key`: a short stable hash of its grouping tuple (algorithm version,
  environment version, ablation, static config JSON, vmap zone JSON). `list_unsatisfied_run_batches`
  and `plan_experiment_execution_batches` take `group: str | None`, restricting planning to that group; the latter
  also takes `only`. The supervisor plans each batch with it, from the group a slot is on.
- **Atomic reclaim.** `reclaim_dead_executions` transitions inside one `BEGIN IMMEDIATE` transaction, only the rows
  whose status and owner are unchanged since the probe, so a concurrent reclaim is a no-op rather than a crash.
- **Busy timeout.** `DatabaseManager.connect` sets `PRAGMA busy_timeout` to 30 s, matching `metrics.sqlite`, so many
  workers finishing at once wait for the write lock instead of failing after Python's 5 s default.
- **No affinity cap.** `RESEARCH_MAX_CPUS` and `cpu_cap.py` are removed. A single-process run is capped with `NPROC`,
  and the docs say so.

### 4.6 Devices

`--devices` names the devices a sweep runs on: `cpu` (the default), `gpu`, or `cpu,gpu`.

- **`gpu` alone** is a serial run on the GPU, as `--gpu` was: one process, no supervisor, no `--workers`.
- **`cpu,gpu`** needs `--workers W`. The supervisor runs CPU slots under the thread budget (4.2) and one **GPU slot**.
  A GPU worker is `execute-batch --device gpu`, launched through `scripts/rocm-run.sh` so it gets the ROCm overlay
  without changing the shared environment, with `NPROC=1`: its host thread is counted against `W`.
- **Batch width per device.** CPU slots plan `--max-runs b` runs per batch; the GPU slot plans `--gpu-max-runs B`,
  default the whole group, because a GPU's cost per call grows slowly with width.
- **Balance.** Every slot claims a batch only when it is free (4.1), so a faster device claims more, but only while
  batches outnumber slots. At launch every slot claims at once: with 12 CPU slots, 16 ten-run batches and a GPU five
  times faster, the CPU holds 12 batches and the sweep waits on them. With `cpu,gpu`, keep CPU batches small
  (`--max-runs` 1 or 2) so the GPU's share can follow its speed; choosing widths from measured speed is 4.7.
- **GPU failure.** If a GPU worker exits nonzero, the supervisor fails its execution as for any worker, closes the
  GPU slot for the rest of the sweep, and plans that batch's runs again on CPU slots, once. A CPU worker's failure is
  not retried within the sweep, so a deterministic crash cannot loop.
- **Memory.** A GPU worker is admitted by the same host-memory rule (4.3), with its own projection. GPU memory is not
  checked; one GPU worker at a time is the guard, since concurrent GPU jobs fail.

### 4.7 Runtime estimator and strategy choice

Pulling (4.6) balances devices only while batches outnumber slots, and not how a sweep is split: in a 160-run
MinAtar sweep each CPU worker took over two hours for a batch the GPU ran in 17 minutes, so the sweep could not
finish before the slowest CPU batch did. Choosing devices and batch widths well needs a prediction of each batch's
time before it runs.
`--strategy auto` makes that choice from a **runtime model** fitted to real measurements; `--strategy pull`, the
default, is 4.6 unchanged.

**Model.** The wall time of one call of `steps` steps at width `w` on device `d`, excluding compilation, is

`T = steps · s(job, d) · g_d(w) · h_d(L)`

- `s(job, d)`: the **job's own cost**, seconds per step of one run on `d`. A job is a hash of its algorithm's and
  environment's code snapshots, its ablation and its static config: the group key (4.5) hashes database ids, which
  mean nothing outside one results root.
- `g_d(w)`: the device's **width curve**, shared by every job: the cost of `w` runs in one call relative to one run.
  Near `w` on a CPU; well below `w` on a GPU, whose cost per call grows slowly with width.
- `h_d(L)`: the device's **contention curve**, shared by every job: the slowdown when `L` cores of the host are busy,
  with `h_d(1) = 1`. On this machine a MinAtar worker ran at least 2.3× slower beside eleven others than alone, so
  `h_cpu(L) ≈ 1 + βL` with `β` near 0.12 is a plausible first form. `L` counts the sweep's own workers and other load
  (`/proc/loadavg`).

The model is fitted by least squares on `log T`, which makes the job, width and contention terms additive. The shared
curves are fitted from every job's measurements, so a new job needs only its own `s` per device. Until it has one,
it takes the mean `s` of jobs with the same algorithm version, and its projections are marked as borrowed.

**Measurements.** Every completed execution adds one observation: its group key, algorithm version, device, width,
steps, `NPROC`, the mean `L` while it ran, its wall time, its compile time, the host and the JAX and ROCm versions. The
telemetry (4.2) gains `runtime.device`, `runtime.compile_seconds` and `runtime.mean_load` to supply them.
Observations live in one SQLite file beside the compile cache (`$XDG_CACHE_HOME/research-runner/runtime.sqlite`),
shared by every results root, because a network costs the same in every experiment. The file stores observations,
not fitted values, so every fit uses all the data; observations from another host or another JAX version are not
used.

**Probe.** For each pending job and device with no observation, `--strategy auto` first runs a **probe**: one chunk of
the real program, at the width the device would use, on all devices at once so that contention is measured as it
will occur. The probe times a window after compilation and after the agent starts learning (a window inside a
warm-up of pure acting would underestimate the cost). Probe results are observations like any other, so a job is
probed once per host and device, ever.

**Choosing a strategy.** With every job's `T` predicted, the supervisor simulates the queue (slots pulling batches,
`L` following the number of busy slots) under each candidate: CPU only, GPU only, and both, with CPU widths 1, 2, 5
and the whole group. It runs the candidate that minimizes the objective and prints every candidate's projection, so
the choice can be checked. `--objective time` (default) minimizes the projected finish; `--objective cores`
minimizes CPU core-hours among the candidates within 10% of the fastest finish.

**Checking the model.** Each execution records its predicted time beside its measured one, and
`research experiment estimate SPEC --spec NAME` prints the candidates' projections, the model's median error over
recent executions, and which jobs are borrowed, without running anything. While the median error exceeds a factor of
1.5, `--strategy auto` warns and falls back to `pull`.

Not modelled: how a job's own memory traffic changes its contention (one curve per device for now), GPU memory, and
more than one host.

## 5. CLI

```
research experiment run SPEC --spec NAME
    [--workers W]                  # thread budget; enables the supervisor
    [--cores-per-worker C]         # fixed c for every worker
    [--max-runs B]                 # seeds per batch (existing flag)
    [--worker-memory GB]           # projection before any worker has reported (default 4)
    [--memory-reserve GB]          # memory kept free (default 4)
    [--only key=value ...]         # restricts which groups the supervisor schedules
    [--devices cpu|gpu|cpu,gpu]    # default cpu; cpu,gpu needs --workers (4.6)
    [--gpu-max-runs B]             # GPU batch width with cpu,gpu (default: whole group)
    [--strategy pull|auto]         # auto: devices and widths from the runtime model (4.7)
    [--objective time|cores]       # with auto: soonest finish, or fewest CPU core-hours near it

research experiment estimate SPEC --spec NAME   # projections and model error, without running
```

`--devices` replaces `--gpu`; `--devices gpu` is the old `--gpu`.

## 6. Testing

- **small:**
  - thread allocation: whole budget spread with remainders, `W_free` respected with workers already running,
    `C_MAX` and `--cores-per-worker`, invalid `W`/`C`;
  - memory admission: fits, waits while others run, errors when nothing runs and nothing fits, running workers'
    remaining growth counted;
  - group keys: stable across calls, distinct for groups that differ only in component version or ablation,
    `group` filter plans only that group;
  - reclaim with two connections to one database;
  - dispatch: a free slot takes the group with the most pending runs and plans at its own device's width; a GPU
    failure closes the GPU slot and replans its runs once on CPU; a CPU failure is not replanned;
  - `--devices` validation: `cpu,gpu` without `--workers`, `gpu` with `--workers`, and an unknown device all fail;
  - telemetry keys present in a completed execution's metadata, including device, compile time and mean load;
  - runtime model: a fit on synthetic observations recovers known job costs and width and contention curves; a job
    with no observation borrows its algorithm's mean and is marked; other hosts' and JAX versions' observations are
    ignored;
  - the queue simulation matches hand-computed finishes; strategy choice picks GPU only when the CPU is far slower,
    both when they are comparable, and the cheapest in core-hours within 10% under `--objective cores`;
- **medium:** the supervisor end to end, on a toy spec (a dataclass config and a `train` function) with three groups:
  - every run completes, each worker saw its `NPROC` (the toy `train` records `os.environ`), and the sum of running
    workers' `NPROC` never exceeds `W`;
  - SIGTERM to the supervisor leaves no child process;
  - SIGKILL to the supervisor leaves no child process (parent-death signal);
  - a worker that SIGKILLs itself mid-batch: the supervisor exits nonzero, that execution and its unstarted batches
    are FAILED, and a relaunch completes its runs;
  - SIGTERM with groups not yet admitted leaves no `PENDING` execution for them;
  - an admission larger than the machine can hold exits without planning anything;
  - two devices on the toy spec, the second a CPU process standing in for the GPU (its launch command is injectable)
    whose `train` runs faster: every run completes, and the faster device completes more batches;
  - `--strategy auto` on the toy spec probes each job once, records the probes, and does not probe on a second
    launch.
- **performance (targeted, not a PR gate):** `NPROC` caps a real critic update under concurrent load, measured as
  CPU time over wall time per worker.

## 7. Migration

- Delete `projects/actor-free-qrc/scripts/run_parallel.py` and its tests, and point its users at `--workers`.
- Update `docs/workflow.md`, and the monorepo's `run-experiments` skill: one tracked command,
  `research experiment run … --workers W`.
- Record the decision as an ADR (local parallel execution).
- Devices (4.6): replace `--gpu` with `--devices` in the CLI, `main.py`'s backend choice and `docs/workflow.md`, and
  record the decision as ADR 019.
- Runtime estimator (4.7): add `runtime.sqlite` and `research experiment estimate`, seed it from existing
  executions' telemetry where the fields exist, and record the decision as an ADR.

## 8. Deferred

1. **Growing running workers.** When groups finish, the last workers keep their small `c`. Restarting a worker
   between batches with a larger `NPROC` costs a process start and a (cached) compile. Revisit if telemetry shows
   the tail underusing the budget.
2. **Long-lived workers.** One process per batch costs a process start and a cache-served compile per batch, which
   is negligible for long batches but not for batches of a few seconds. A worker that reads batch ids from a pipe
   would remove it, at the cost of a protocol between supervisor and worker.
3. **Liveness beyond one supervisor.** Fail-on-death (4.1) covers workers the supervisor started. A killed
   supervisor's in-flight executions are failed by the ownership reclaim on the next launch, once their owner process is
   gone; a supervisor on another host is UNKNOWN and needs `invalidate`.
