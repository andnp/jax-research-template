"""Runner startup cache setup before an experiment performs eager JAX work."""

import json
import os
import subprocess
import sys
from pathlib import Path


def test_runner_import_configures_cache_before_eager_and_batch_compiles(tmp_path: Path) -> None:
    """Importing the runner configures the shared directory before spec-like eager work.

    A later runner batch compile uses the same initialized cache.
    """
    cache_dir = tmp_path / "cache"
    script = """
from dataclasses import dataclass
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
from experiment_definition.metric import MetricSpec, MetricType
import research_runner.runner
from research_runner.batch import _run_batch

expected = os.environ["RESEARCH_JAX_CACHE_DIR"]
assert jax.config.values["jax_compilation_cache_dir"] == expected
assert jax.config.values["jax_compilation_cache_max_size"] == 20 * 1024**3
eager = jax.jit(lambda value: jnp.sin(value) + 1.0)(jnp.asarray(1.0))
jax.block_until_ready(eager)

@dataclass(frozen=True)
class Config:
    pass

def train(config, key):
    del config
    return None, {"score": jax.random.uniform(key)}

result, _ = _run_batch(train, [MetricSpec(name="score", type=MetricType.FLOAT)], [Config()], [0])
assert result["score"].shape == (1,)
entries = list(Path(expected).glob("*-cache"))
assert entries
print(json.dumps({"cache_dir": expected, "entries": len(entries)}))
"""
    environment = {
        **os.environ,
        "RESEARCH_JAX_CACHE_DIR": str(cache_dir),
        "JAX_COMPILATION_CACHE_DIR": str(tmp_path / "old-supervisor-cache"),
    }

    result = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )

    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["cache_dir"] == str(cache_dir)
    assert report["entries"] > 0
