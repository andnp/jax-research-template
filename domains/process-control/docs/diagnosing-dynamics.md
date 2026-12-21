# Diagnosing dynamics errors from setpoint steps

Use this playbook when a model's responses to plant data disagree in gain, speed, delay or shape. Each step
names the SDK function to use. Run the steps in order; stop when the cause is found.

1. Find setpoint steps with `setpoint_steps`. Require loops in automatic and data valid across each step's
   windows. Do not estimate actuator-to-PV gains from closed-loop data: the controller reacts to the PV, so the
   gain is biased. Logged setpoint steps are external excitation and give clean comparisons.

2. Compare plant and model step responses with `median_step_response`, using two replays:
   - Forced replay: drive the model with the plant's logged actuator outputs, with loops in manual. This
     isolates process error.
   - Closed-loop replay: run the model's own controllers on the logged setpoints. This shows controller
     interaction.
   How to force or release loops depends on the plant's loop bindings (modes and manual outputs). Describe the
   forcing in the project's own configuration, not in the SDK.

3. Separate sensor lag from process speed. Repeat the comparison with analyzer response times near zero. If the
   mismatch disappears, the error is in the sensor model, not the process.

4. Fit first-order-plus-dead-time to the plant and model responses with `fit_first_order_dead_time`. Compare
   gain, time constant and dead time. The difference in each parameter points at the part of the model to
   change.

5. If the shape is wrong after steps 2 to 4, run `bound_sensitivity` on a response-shape metric, for example the
   ratio of the response at a late lag to the response at an early lag. Move each calibrated parameter to its
   lower and upper bound in turn. If no setting within the declared ranges matches the plant, the error is
   structural: change the model's structure, for example add a non-ideal mixing reserve, not its parameters.

6. Before refitting, declare the change and the fit objective. Refit on data before the evaluation cutoff only.
   Score held-out data once.

Traps:
- Closed-loop actuator-to-PV gains are biased; use setpoint steps (step 1).
- Overshoot at long lags after shrinking a volume signals two mixing zones, not a gain error.
- Editing a config that calibrated parameters override does nothing; edit the parameters themselves.
