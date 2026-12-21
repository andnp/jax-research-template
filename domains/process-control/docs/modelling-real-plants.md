# Modelling a real plant from its historian

This playbook is for an agent building a model of an operating plant from its documents (P&IDs, control narrative,
datasheets) and its historian. Follow the steps in order. Each step names the SDK tools to use.

## 1. Decide what the model is for

Write down the use before choosing a structure, because it decides how the model is judged:

- **Supervisory control** (an RL agent or operator moving loop setpoints): the model must reproduce each loop's
  closed-loop response to setpoint moves, including moves outside the historical range. Judge it on setpoint
  steps (step 5), not on open-loop forecast error.
- **Short-horizon forecasting**: persistence is hard to beat on controlled variables, because the plant's loops hold
  them near setpoint. A model driven open loop by logged actuator outputs accumulates small gain errors over the
  horizon.

A model that fits one use well can fail the other.

## 2. Build the structure from cited units

Assemble the plant from the SDK's units: holdups, contactors, chemistry, analyzers, pumps and loops. Use the
detailed units even when the historian cannot identify every parameter in them. Structure is what lets the model
answer counterfactual questions (a setpoint the plant never ran, a pump change), which empirical maps cannot.
Add or extend an SDK module when a unit is missing; write empirical dynamics only for parts with no physical
description, and say so.

## 3. Classify every parameter before fitting

| Class | Source | Treatment |
|---|---|---|
| Design | P&ID, datasheet, drawings (geometry, pump curves, stock strengths) | Fix; cite the document. |
| Prior | Literature or the unit's cited range (rate constants, transfer coefficients) | Fix at the cited value, or search within the cited range only. |
| Identifiable | The historian excites it | Search. |

Decide which parameters are identifiable with `sysid.identifiability.parameter_sensitivities` and
`weakly_identified_parameters` at several reference points. Fix a weakly identified parameter at its design or prior
value; do not let the search wander it. A value the data cannot see is not wrong because it is unfitted: record its
source and plausible range.

## 4. Identify in blocks, forced

Identify one block at a time (hydraulics and level, then instruments, then chemistry), each in a replay forced by
the plant's logged actuator outputs, with loops in manual. Forcing isolates the process from controller
interaction. Use `ParameterSpace` with `sysid.search` (`sobol_candidates`, `score_candidates`) and
`sysid.search_refine` (`cross_entropy_search`, `near_optimal_parameters`). Freeze each block before the next.
Hold out the most recent data; fit before the cutoff only.

## 5. Check the dynamics with setpoint steps

Follow [diagnosing-dynamics.md](diagnosing-dynamics.md). Find logged setpoint steps (`sysid.step_tests`), compare
plant and model responses in forced and closed-loop replays, and separate analyzer lag from process speed. If no
parameter within its range fixes a response-shape error (`sysid.bound_sensitivity`), the structure is wrong:
change the structure, for example a non-ideal mixing zone (`SumpReserveParams` in the scrubber sump), before
reaching for a residual.

## 6. Add declared residual rates last

When the frozen physical model still drifts in a way the data shows and no structural change explains, add a
declared residual rate (`units.residual_rate.ResidualRate`) to the unit where the gap sits:

- **Stoichiometry.** Declare the reaction or exchange the residual moves, balanced, for example extra CO2 uptake
  as total carbonate. The residual can only move along that vector, so conservation holds for it.
- **Features.** Choose few: concentrations of the unit's own channels, plant inputs, temperature. Each needs a
  physical reason to affect the rate.
- **Fit.** Keep the physical parameters frozen. Fit the residual weights with a penalty toward zero, before the
  cutoff only.
- **Bounds.** Set each feature's `lower`/`upper` from its range in the training replay (`feature_ranges`). The
  residual is held at the bound outside that range, so the correction cannot extrapolate. A controller exploring
  new setpoints then sees the physics, not an extrapolated correction.
- **Depletion.** Bounds do not stop a held rate from emptying a channel. Removal is scaled by c / (c +
  `half_saturation`); set that small against the channel's normal range. Replay an outage (pumps off, fan on) before
  using the model, and check each weight's sign against the physics it stands for.
- **Report.** Report the residual's size beside the physical rates it corrects. A residual that dominates them
  signals a structural gap, not a small correction.

Sensor offsets that the dynamics already explain belong in `estimation.output_bias`, not in a residual rate.

## 7. Validate once

Validate on data the fit never saw: if a pre-cutoff check gates the held-out score, its windows must lie after the
fit span (for example fit through one month, validate on the following ones), or it measures fit, not transfer.
Declare the validation before looking at held-out data, score it once, and record the result whatever it is. A
failed validation is evidence about the structure; fix the structure and declare a new candidate, rather than
tuning against the held-out rows.

## Traps

- Gains fitted from actuator to measurement on closed-loop data are biased; use setpoint steps.
- Editing a configuration that calibrated parameters override changes nothing; edit the parameters.
- A missing document value (a stock strength, a volume) is a prior with uncertainty, not a reason to drop the
  physics.
- Improving the step response does not guarantee better open-loop forecasts, and the reverse; judge by the use
  from step 1.
