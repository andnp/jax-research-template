# Process Control

Process Control is a JAX-native SDK for building reusable simulators of real process plants from published unit models and plant data. Its direction is first-principles fidelity, explicit uncertainty, and pure JAX execution that can fit into compiled learning loops without prescribing how a consumer uses the model.

## Install

From this package directory:

```sh
python -m pip install .
```

Install the optional historian dependencies with `python -m pip install '.[historian]'`.

## Build and step a benchmark

This example builds the equalization-tank benchmark and advances it once:

```python
import jax
import jax.numpy as jnp
from process_control_benchmarks.equalization_tank import EqualizationTankConfig, make_equalization_environment
environment = make_equalization_environment(EqualizationTankConfig())
params = environment.default_params()
key = jax.random.key(0)
observation, state = environment.reset(key, params)
action = jnp.array([75.0])
observation, state, reward, done, info = environment.step(jax.random.key(1), state, action, params)
print(observation, reward, done)
print(info["true_level"])
```

See the [product specification](SPEC.md) for the SDK vision and the [roadmap](docs/roadmap.md) for accepted decisions and milestones.

See the [policy screening example](docs/policy-screening.md) for matched
incumbent-versus-candidate evaluation across model vectors and regimes.

## H₂S policy-screening caveat

The packed-contact model switches its stripping branch when free chlorine is
strictly positive. In a verified fixture at 10,000 m³/h gas, 14.12 ppmv inlet
H₂S, 36 m³/h recirculation, 20 °C gas and liquid, pH 8, carbonate 100/44.01
mol/m³, and no dissolved sulfide, default contactor parameters give 9.7%
removal at zero free chlorine and 48.2% at 1e-12 mol/m³. Treat policy gains
near this boundary as a model-sensitivity result until the transition is
validated against plant evidence.

Logged actuator replay validates response to historical inputs. It does not
validate closed-loop controller behaviour or establish counterfactual policy
credibility. Report those evidence types separately when screening policies.
