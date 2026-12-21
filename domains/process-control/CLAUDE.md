# process-control

Read [SPEC.md](SPEC.md) before changing this package. It defines what belongs here and what does not, and
every change must move the package toward it:

- Generic SDK only; plant-specific code lives in projects, except published benchmarks (below).
- Pure JAX past bulk loading; polars only for loading historian data.
- Units show their state; a bound model exposes sensors only, with internal state behind explicit inspection.
- Every module cites a published source; exceptions are marked.
- The library must stand alone: tests, docs and data live in this directory, and it imports nothing else from
  the monorepo.
- No RL, no ML beyond white-box system identification and declared residual rates (SPEC capability 4), no
  controllers beyond PI and PID in the SDK.
- Benchmarks are a separate package here that consumes the SDK and is never imported by it. Each builds the model
  from the datasheet, applies identified constants, and configures noise, drift, exogenous streams and periodic
  disturbances into a gymnax-compatible environment. RL framework adapters belong in `domains/rl/envs`.
