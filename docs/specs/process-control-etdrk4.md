# Colored diagonal ETDRK4

## Contract

`etdrk4` advances a guarded system with Cox–Matthews ETDRK4 over the requested
substeps. At the start of each `advance`, it estimates the full RHS Jacobian
diagonal with colored JVPs and freezes that diagonal for the advance. Systems
provide a flat-index-to-color map; coordinates sharing a color are perturbed
together. Flowsheets may assign a color from the species position within each
unit state.

Color-sharing units contaminate the estimate with same-species inter-unit
coupling. This is a linearisation choice, not an exact diagonal. ETDRK4 uses
the guarded driver's checks, retry and event handling, projection, and commit
rules. Ledger rates use the same four-stage RK4 quadrature weights. The
integrator remains opt-in; default RK4 behavior is unchanged.

Acceptance requires diagonal linear exactness, fourth-order convergence on a
stiff nonlinear ODE, batched parity, and a BSM1AvN interval comparison against
RK4-1024 within the B5 tolerance. Project-level adoption remains gated by the
full 020 accuracy and clipping tests.
