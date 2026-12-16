# ADR 019: Device-Balanced Dispatch

## Status
Proposed. Extends ADR 013's supervisor with a GPU slot.

## Context
A sweep can use the CPU and an AMD GPU at once: the runner claims batches atomically, so a `--gpu` run and a
`--workers` supervisor can share one spec and results root. In practice the split came out wrong. In a 160-run
MinAtar sweep (16 batches of 10 runs, a million steps each), the supervisor's 12 CPU workers each claimed a batch at
launch. The GPU run finished each of the remaining four in about 16 minutes, several times a CPU worker's pace, and
then idled while the CPU workers were still on their first batch two hours later.

The supervisor already plans one batch per worker as slots free. What went wrong is granularity: at launch every slot
claims at once, so with long CPU batches the CPU holds most of the sweep whatever the devices' speeds. Two separate
commands also cannot share a policy: neither knows the other's speed or width.

## Decision
- **One supervisor over both devices.** The CPU slots and one GPU slot draw from one queue of groups; a free slot
  plans one batch from the group with the most pending runs. A faster device claims more batches, as long as batches
  outnumber slots.
- **One flag for devices.** `--devices cpu|gpu|cpu,gpu` replaces `--gpu`. CPU stays the default, so nothing assumes a
  GPU. `gpu` alone is the old serial GPU run; `cpu,gpu` adds one GPU slot to the `--workers` supervisor.
- **Per-device width.** Each claim is sized by the claiming device: CPU slots plan `--max-runs` runs per batch, the
  GPU slot `--gpu-max-runs`, the whole group by default, since a GPU's cost per call grows slowly with width. Small CPU
  batches keep the GPU's share in step with its speed.
- **The overlay launches the GPU worker.** It runs through `scripts/rocm-run.sh`, so the shared environment stays
  CPU-only.
- **A GPU failure costs time, not the sweep.** The GPU slot closes and its batch's runs are planned again on CPU slots,
  once. CPU failures are not retried within a sweep.

Ownership is unchanged from ADR 014: the supervisor plans every batch, so it owns every execution and fails a dead
worker's ids itself.

## Consequences
- **Pros:** one command uses every device; faster devices take more work without a speed model when CPU batches are
  small; the default stays CPU-only.
- **Cons:** a worker per batch pays a process start and a cache-served compile each batch, which matters only for
  batches of a few seconds; long-lived workers are deferred (spec 8.2). Pulling alone does not balance the tail:
  the last batch can land on a slow CPU worker while the GPU idles, which the runtime estimator (spec 4.7) addresses.
  One GPU only.
