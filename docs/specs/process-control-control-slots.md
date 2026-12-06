# Process-control control slots

Status: agreed 2026-12-05; migration steps 1–5 implemented 2026-12-05; step 6 not started.

## Goal

Every manipulated variable in every benchmark is driven by one declared **slot**.
- A slot is either filled by a built-in controller (fixed value, schedule, or a PI/PID loop) or left **open** for a plug-in controller, which may be RL or hand-designed.
- Wherever a built-in loop exists, the plug-in controller can instead choose the loop's setpoint, or add a **residual** to the loop's output (feedforward/residual RL), without replacing it.
- The plug-in action space is derived from the open slots, never hand-listed.

## Why: three mechanisms today

| Mechanism | Where | Modes | Gaps |
|---|---|---|---|
| `BSM1Handles` (`Fixed`, `Agent`, `PIControl` with `AgentSetpoint`) | `benchmarks/bsm1.py:89-176`, used by BSM1 and AvN | fixed, direct, setpoint | no residual, no schedule; the duty cycle and carbon dose bypass it (`DutyCycleControl`, `additional_action_bounds`) |
| `dosing_system.control_mode` (`DIRECT`/`SUPERVISORY`/`FEEDFORWARD`) | `actuators/dosing_system.py:4-60`, used by chlorine and H₂S scrubber | direct, setpoint, residual | dosing pumps only; an int flag, so the PI runs in every mode |
| Hand-built action vectors plus registry bounds (`action_low`, `action_high_config`, `action_space_fn`, …) | the other 9 benchmarks, `benchmarks/registry.py:20-35` | direct only | internal controllers, where present, are hard-wired |

The idea of setpoint versus direct versus residual is already implemented twice, with different semantics. The slot design replaces both, plus the registry's bound plumbing, with one path.

## Concepts

### Source: where a scalar input comes from

```python
Source = Fixed(value) | Schedule(fn) | Open(action, low, high)
```

- `Fixed`: a constant.
- `Schedule`: a traced function of `(time, context)`, e.g. a seasonal wastage rate or a diurnal setpoint.
- `Open`: a plug-in action. Several open sources may share one action name only if their bounds match, as `action_space` enforces today.

### Drive: how a handle is commanded

```python
Drive = Source | Loop(controller, measurement, setpoint: Source, residual: Open | None = None)
```

- `Loop` runs a built-in controller at every control interval: PI, PID, bounded PI, hysteresis, ratio, or cascade, from `controllers/`.
- `setpoint` is a `Source`, or `Offset(base: Source, delta: Open)`.
  - Fixed: the plant's own loop.
  - `Open`: supervisory control.
  - `Schedule`: a programmed setpoint.
  - `Offset`: a fixed or scheduled setpoint plus a plug-in delta.
- `residual`, when given, is added to the controller output before the handle limits: `u = clip(controller(...) + r, low, high)`. Anti-windup back-calculates on the applied `u`, so the integral does not fight the residual.
- Measurement goes through the plant's declared sensor, so loops see noisy, lagged readings as they do today.

### Handle: the manipulated variable

A handle has:
- a name;
- limits;
- optional actuator dynamics: kLa lag, pump ramp;
- one `Drive`.

The benchmark declares its handles and their physical limits; the config chooses each handle's drive.

### Modulators: group transforms

Some controls act on a group of handles rather than one, for example AvN's aerated fraction, which gates kLa 3–5 on and off in a 24-min cycle.
- These become `Modulator(handles, kind, input: Source)`.
- The fraction is itself a `Source` (fixed, scheduled or open), and could later be a `Loop`, which is what the Regmi AvN controller is.

### Action space

`ActionSpace` is collected from every `Open` source in declaration order: handle drives, setpoints, residuals and modulator inputs. It gives:
- the bounds;
- `encode` and `decode` between a named dict and the flat vector RL wrappers use.

The registry's `action_low`, `action_high_config`, `action_dim`, `scalar_action` and control-mode fields are deleted. Every entry gets its bounds from the config's action space.

## Timing

Built-in `Loop`s and modulators are part of the plant. They step every control interval (1 min in AvN).

Each `Open` source has its own **decision period**, `Open(action, low, high, period=k)`: the source takes a new value every `k` control intervals and holds it in between. The natural cadence depends on the kind of action:
- a supervisory setpoint might be decided hourly (`k=60`);
- a direct actuator command or a residual might be decided every minute (`k=1`).

**Config:** the period is set per open source in config. A benchmark-level default applies when it is omitted, and the default is the current `intervals_per_step`.

**Env step:** the environment steps at the finest period among the open sources, `g = gcd` of all periods.
- At each env step, a source updates only when its period has elapsed. Otherwise its action entry is ignored and the held value stays.
- The observation includes, for each open source, its held value and the steps until its next decision. Slower decisions are then visible to the policy, rather than silently dropped.
- Reward and metrics accumulate over each env step.

**Interface:** plug-in controllers, RL or hand-designed, share the interface `policy(observation, state) -> (actions: dict, state)`, the existing `Strategy` signature, and they see the same per-source periods. A comparison therefore runs every controller under the same timing configuration.

**Shape rules:**
- All periods are positive integer multiples of the control interval.
- Equal names share one period; a mismatch is rejected, as mismatched bounds are.
- Static structure stays plain Python.

**Cost:** a shorter finest period means more env steps per simulated hour, and so more decisions and per-step overhead.

## Example: AvN

**Today:** DO is a PI loop with an agent setpoint; Qa is a fixed PI loop; Qr and Qw are fixed; duty and carbon are bolted on.

```python
handles = dict(
    kla_3=Loop(PI_DO, "oxygen_5", setpoint=Open("do_setpoint", 0.3, 3.0)),   # shared with kla_4, kla_5
    q_a=Loop(PI_NITRATE, "s_nox_2", setpoint=Fixed(1.0)),
    q_r=Fixed(18446 / 24),
    q_w=Fixed(385 / 24),
    carbon=Open("carbon_flow", 0.0, 5 / 24),
)
modulators = (Modulator(("kla_3", "kla_4", "kla_5"), DutyCycle(24 / 60), Open("aerated_fraction", 0.3, 1.0)),)
```

Variants become config only:
- **Wastage as an action:** `q_w=Open("q_w", low, high)`.
- **Seasonal wastage:** `q_w=Schedule(seasonal_q_w)`.
- **Residual RL on DO:** `kla_3=Loop(PI_DO, "oxygen_5", setpoint=Fixed(2.0), residual=Open("kla_residual", -r, r))`.

## Logging and observations

Each `Loop` records:
- mode;
- setpoint;
- raw controller output;
- residual;
- applied command;
- saturation flag.

This reuses `controllers/loop_mode.py`'s mode codes.

Observations stay declared per benchmark. A loop's setpoint and applied output are available as named signals, so an observation can include them without bespoke plumbing.

## Migration: one canonical path, no compatibility layer

1. Add `Source`, `Drive`, `Loop`, `Modulator` and `ActionSpace` in core, with tests. Behaviour is generic, not BSM1-specific.
2. Move BSM1 and AvN onto it. Delete `BSM1Handles`, `Agent`, `AgentSetpoint`, `PIControl`, `DutyCycleControl` and `additional_action_bounds`. Reference closed-loop BSM1 results must stay bit-identical, and the AvN gate must stay bit-identical.
3. Move chlorine and the H₂S scrubber onto it. Delete `control_mode` and `DIRECT`/`SUPERVISORY`/`FEEDFORWARD` from `dosing_system`; the dosing actuator keeps only its sensor, pump and ramp.
4. Derive registry bounds from the action space everywhere, and delete the registry's bound fields.
5. Move the remaining 9 benchmarks. Expose their existing internal controllers as `Loop`s, e.g. the equalization tank's PI.
6. Express `strategies/` controllers through the same policy signature. Where useful, express them also as plant `Loop`s.

Each benchmark's move re-versions its component; experiments in flight finish on the old version first.

## Decisions (2026-12-05)

1. **Residual bounds:** absolute units per handle, set in config, with no default.
2. **Setpoint offsets:** included now, as `setpoint=Offset(base: Source, delta: Open)`, where the delta is a plug-in action.
3. **Timing:** there is no separate fast layer for baselines.
   - Every open source has a configurable decision period, e.g. setpoints hourly and direct commands each minute.
   - The env steps at the finest period, and slower sources hold.
   - RL and hand-designed controllers run under the same timing config.
4. **Scope:** all 11 benchmarks.
