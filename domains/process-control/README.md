# Process Control

Process Control is a JAX-native SDK for building reusable simulators of real process plants from published unit models and plant data. Its direction is first-principles fidelity, explicit uncertainty, and pure JAX execution that can fit into compiled learning loops without prescribing how a consumer uses the model.

## Install

From this package directory:

```sh
python -m pip install .
```

Install the optional historian dependencies with `python -m pip install '.[historian]'`.

## Build and step a benchmark

This 10-line example builds the equalization-tank benchmark and advances it once:

```python
import jax
import jax.numpy as jnp
from process_control.benchmarks.equalization_tank import EqualizationTankBenchmarkConfig, make_equalization_tank_benchmark
reset, step = make_equalization_tank_benchmark(EqualizationTankBenchmarkConfig())
key = jax.random.key(0)
state, observation = reset(key)
action = jnp.array(75.0)
state, observation, reward, done, info = step(state, action, jax.random.key(1))
print(observation, reward, done)
print(info["true_level"])
```

See the [product specification](SPEC.md) for the SDK vision and the [roadmap](docs/roadmap.md) for accepted decisions and milestones.
