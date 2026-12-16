# ADR 020: A Runtime Model Fitted to Observations

## Status
Proposed. Supplies the predictions that spec 4.7 needs to choose devices and batch widths for ADR 019's supervisor.

## Context
Pulling batches balances devices only while batches outnumber slots. Choosing how to split a sweep, and whether the
CPU helps at all (in the MinAtar suite each CPU batch took over two hours against the GPU's 17 minutes), needs a
prediction of each batch's time before it runs. Runtimes depend on the program, the device, the batch width and how
busy the host is. Every finished batch already measures them, and before this change the runner kept only its total
wall time, compilation included.

## Decision
- **Measure every chunk.** A `ChunkedTrain` returns to Python after each chunk, so the runner times compilation and
  every chunk separately, records the device and the mean busy cores (from `/proc/stat`) in the telemetry, and appends
  a progress line per chunk to the execution's `progress.jsonl`. A plain train reports one span and no progress.
  Readers treat a missing progress file as no information.
- **Keep observations, not fits.** Each finished batch appends one observation to
  `$XDG_CACHE_HOME/research-runner/runtime.sqlite`, shared by every results root. `RESEARCH_RUNTIME_DB` overrides the
  path, and an empty value turns recording off. A failure to record only warns. Fits read the observations of this
  host and JAX version.
- **Name jobs by their code.** A job is a hash of its algorithm's and environment's code snapshots, its ablation and
  its static config. The planner's group key hashes database ids, which mean nothing outside one results root.
- **One model, fitted per device.** The steady time per step of one call is `s[job, d] · w^α_d · (1 + β_d (L − 1))`,
  fitted on its log. Every parameter belongs to one device, so each device is fitted alone: for a fixed β the model
  is linear, so a grid over β with least squares finds the best β exactly, with no optimizer or new dependency. The
  first chunk is left out as warm-up. Weak priors (α toward 1, β toward 0.1 on the CPU and 0 elsewhere) decide what
  the data cannot separate, such as a device seen at one width and one load.
- **Borrow, and say so.** A job never measured on a device takes the geometric mean cost of the jobs that share its
  algorithm, and its projection is marked as borrowed. A job without such jobs has no projection.
- **Choose by simulation.** A pure simulator replays the supervisor's queue with predicted batch times, with load
  following the busy slots. It compares candidate strategies by finish time, or by CPU core-hours among those within
  10% of the fastest. `research experiment estimate` prints the comparison, the model's typical error and its
  coverage, and runs nothing.

## Consequences
- **Pros:** a job is measured once per host and device, ever; any experiment's batches improve every other's
  projections; the model's terms read directly (α: how well a device batches, β: slowdown per busy core); the
  estimate can be checked against the runs that follow.
- **Cons:** only chunked trains give usable observations; one contention curve per device ignores how a job's own
  memory traffic changes its sensitivity to load; a job's run length is read from its static config, so a traced
  parameter that changes the length is mispredicted; specs without an algorithm component pool every job when
  borrowing. Acting on the projections (probes, `--strategy auto`, falling back when predictions miss) is the next
  step.
