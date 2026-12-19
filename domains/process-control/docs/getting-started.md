# Build and calibrate an actuated tank

This guide uses a compact T-101 style tank to show the SDK's equipment authoring path. Geometry, pump
curve and the observed level trace below are synthetic; replace them with cited plant evidence before a
study. The `Fitted` declaration gives the discharge coefficient's initial value and calibration bounds.
Those bounds describe a search range, not equipment operating limits.

```python
import jax
import jax.numpy as jnp
import process_control as pc
from process_control.actuators.calibrated_flow import CalibratedFlowActuator
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import PrescribedContext
from process_control.integration_policy import finite_only_policy
from process_control.units.feed_source import CalibratedPumpSource
from process_control.units.holdup import HoldupParams, OrificeDraw, OrificeDrawParams, VariableHoldup, holdup_policy
from process_control.units.hydraulics import PrismaticGeometry

schema = ComponentSchema(("marker",), (False,), (0.0,), (ComponentBasis("g/m3", Quantity.PROXY, "marker"),))
area_m2 = 0.00155
curve = CalibratedFlowActuator(
    names=("P101",), command_knots=jnp.array(((0.0, 7.0),)), flow_knots=jnp.array(((0.0, 0.08316),)),
    min_command=jnp.array((0.0,)), max_command=jnp.array((7.0,)), command_unit="V", flow_unit="m3/h",
)
pump = CalibratedPumpSource(schema, curve, "P101", (0.0,), temperature_k=293.15, pressure_pa=101325.0)
tank = VariableHoldup(
    schema, inlets=("inlet",), draws=("drain",), draw_laws={"drain": OrificeDraw()},
    context=PrescribedContext(pressure_pa=101325.0),
)
draw = OrificeDrawParams(pc.Fitted(0.62, (0.3, 1.0), unit="dimensionless", source="T-101 synthetic trace"), 0.0048)
tank_params = HoldupParams(0.0, PrismaticGeometry(area_m2), draw_law_params={"drain": draw})
pump_unit = pc.Equipment("P101", pump, None, finite_only_policy(), {"command": pc.Action("P101_V", "V", 0.0, 7.0)})
tank_unit = pc.Equipment("T101", tank, tank_params, holdup_policy(tank), {"temperature_k": pc.Setting(293.15, "K")})
plant = pc.Plant(
    (pump_unit, tank_unit), (pc.Transfer(pc.EquipmentPort("P101", "out"), pc.EquipmentPort("T101", "inlet")),), {},
    {"drain": pc.EquipmentPort("T101", "drain")},
    (pc.Measurement(
        "LT101", pc.ScaleReference(pc.StateReference("T101", ("volume_m3",)), 1 / area_m2), "m", 0.0, 1.0
    ),),
)
def initial_state(params, inlets):
    del params, inlets
    return {"T101": tank.initial_state(area_m2 * 0.1, jnp.zeros((1,)))}

model = plant.bind((2.0, "s"), 8, initial_state)
base = model.default_params()
space = plant.parameter_space()
initial_fit = space.encode(base)
fit_commands = jnp.array((4.0, 6.0, 3.0))
def levels(cd, commands):
    params = space.decode(base, jnp.array((cd,)))
    state, sensor, _ = model.init(jax.random.key(0), params, {})
    def advance(state, command):
        state, sensors, _ = model.step(state, {"P101_V": command}, {}, jax.random.key(1), params)
        return state, sensors["LT101"]
    _, predictions = jax.lax.scan(advance, state, commands)
    return jnp.concatenate((sensor["LT101"][None], predictions))

true_cd = 0.67
observed = levels(true_cd, fit_commands)
low, high = space.bounds
candidates = jnp.linspace(low[0], high[0], 71)
predictions = jax.jit(jax.vmap(lambda cd: levels(cd, fit_commands)))(candidates)
fitted_cd = candidates[jnp.argmin(jnp.mean((predictions - observed) ** 2, axis=1))]
assert initial_fit.shape == (1,) and bool(jnp.isclose(fitted_cd, true_cd, atol=0.01))
batched_commands = jnp.array(((4.0, 4.0, 4.0), (6.0, 6.0, 6.0)))
batched_levels = jax.jit(jax.vmap(lambda commands: levels(fitted_cd, commands)))(batched_commands)
```

`Plant.parameter_space()` collects each `Fitted` value with its bounds and source. The grid fit uses
`ParameterSpace.encode` and `decode` against a short level trace, then checks recovery of the synthetic
coefficient. The batched rollout starts each command sequence from the same tank state.

## Historian replay and fidelity notes

The historian extra is installed with `uv run --extra historian python path/to/your_script.py` (or
`python -m pip install 'process-control[historian]'`). `load_historian` keeps point readings at their
timestamps; replay interval i uses the exogenous row at boundary i and predicts its sensor at the next
boundary. Rule 1 aligns that prediction to recorded row i + 1 and drops the unmatched last prediction.
For bucket-averaged sensor data, use `SamplingKind.BUCKET`; Rule 1 compares the bucket mean to the
composite trapezoid over nominal-substep readings. The initial model sensor reading supplies the first
interval's start. The method and substep count are recorded in the fidelity result. Set Rule 1 limits
from the acceptance basis agreed for the plant.

The generic inventory balance is documented by the `CITATION_EXCEPTION` in `process_control.units.holdup`.
The spill and draw diagnostics record integrated amounts in m³. A mid-interval overflow or pump
interlock changes the delivered volume. Use the accepted integral even when the endpoint rate looks
plausible. Balance tolerances should reflect single-precision rounding at the scale of the tank.

Use normalized RMSE to rank calibration candidates. For multiple sensors, stack normalized errors and
matching masks as columns. The score sums the per-sensor RMSEs. Any failed replay step, missing sensor
coverage across the entire window, or nonfinite scored error yields NaN. Cross-entropy search excludes
those candidates from elite updates. A finite score still requires a separate acceptance check.

`Rule 1: PASS` means every compared sensor block has valid measured rows within its predeclared limits;
`FAIL` means at least one block has no valid rows or exceeds a limit. A failed row means the model did
not commit a valid step: it held the last good state, produced an invalid sensor, or received invalid
exogenous input. Overflow itself is expected plant behavior and does not count as a failed row. Inspect
`replay.arrays.status.reason`, `event_index`, `retries`, `completed_time_h`, `plant_valid`,
`sensors_valid`, and `exogenous_valid` to find the cause. Exogenous rows outside their declared bounds
are invalid and appear in `replay.arrays.status.exogenous_valid`; the inlet bound must cover the cited
inlet envelope, not the pump's separate operating range.

In a separate 96 m², 3.6 m overflow reproduction, same-row comparison peaked at 0.5396 m. Aligning
point samples to the next boundary while leaving the recorded balance clipped at zero still left a
0.5 m error because the bound model enforces the declared 0.5 m minimum level. Clipping the explicit-
Euler balance to both the minimum operating volume and overflow capacity, then aligning point samples,
reduced the maximum error to 3.8 × 10⁻⁶ m with zero replay failures. The historian interval is in
seconds and the model period is converted to hours, so this reproduction had no seconds-to-hours slip.

`Rule1Tolerance(signal, absolute, relative)` allows an error of `absolute + relative × |recorded|` in
the signal's units. Choose an agreed instrument accuracy or commissioning limit before comparing real
measurements. `TagBinding` maps historian columns to interface signals. Mark a tag as point-sampled
unless source documentation says the value is an average over its row's half-open time bucket. Declared
exogenous bounds validate historian values during replay; out-of-bound rows are marked invalid.

For a bucket-mean sensor, use `sampling_kind=SamplingKind.BUCKET`. Replay captures sensor readings at
nominal substep boundaries and Rule 1 applies the composite trapezoid. The replay's initial sensor
reading supplies the start for row zero. `BlockCheckResult.averaging_method` records the method and
substep count. If the replay has no initial sensor reading, row zero is masked. Record the choice and
its linear-signal assumption with the archived provenance.

For real work, use historian data, cite each datasheet value, set Rule 1 tolerances from the acceptance
basis before replay, and record the actual core revision. Provenance should include the data hash,
installed package versions, supplied revision, and named decisions; attach it to the archived fidelity
artifact. `capacity_m3` is overflow level × tank area; maximum level only bounds the sensor span.
`LevelSensorParams` uses response time `t90`, reporting limits `low` and `high`, and `noise_std`. The
`initial_modes` keys name the holdup's overflow and draw-interlock states. `substeps` is the number of
internal integration steps within each control period.
