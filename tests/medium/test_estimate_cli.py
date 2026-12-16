from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
from research_cli.main import app
from typer.testing import CliRunner

runner = CliRunner()


def _write_chunked_spec_file(tmp_path: Path, results_root: Path) -> Path:
    spec_file = tmp_path / "estimate_spec.py"
    spec_file.write_text(
        textwrap.dedent(f"""\
            from dataclasses import dataclass
            from pathlib import Path
            import jax.numpy as jnp
            from research_runner.registry import spec
            from research_runner.types import ChunkedTrain, ExperimentSpec
            from experiment_definition.component import Component, ComponentType
            from experiment_definition.experiment import Experiment

            @dataclass(frozen=True)
            class Toy:
                learning_rate: float = 0.01

            def _start(config, key):
                return jnp.zeros((), jnp.float32)

            def _advance(config, state, first_step):
                return state, {{}}

            @spec
            def my_spec() -> ExperimentSpec:
                experiment = Experiment("estimate-experiment", description="Estimate")
                with experiment.for_component(Component(name="test-algo", path=Path("algo.py"), type=ComponentType.ALGO)):
                    experiment.add_parameter("learning_rate", [0.01, 0.1])
                with experiment.for_component(Component(name="test-env", path=Path("env.py"), type=ComponentType.ENV)):
                    pass
                experiment.add_parameter("seed", [0, 1])

                return ExperimentSpec(
                    experiment,
                    config=Toy(),
                    train=ChunkedTrain(start=_start, advance=_advance, steps=lambda config: 4, chunk=2),
                    results_root=Path("{results_root}"),
                    capture_git=False,
                )
        """),
    )
    return spec_file


def test_estimate_projects_cpu_strategies_from_a_measured_batch_and_leaves_gpu_unmeasured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A batch run for real records an observation, so estimate projects the CPU strategies from it; nothing has run on a GPU."""
    runtime_db = tmp_path / "runtime.sqlite"
    monkeypatch.setenv("RESEARCH_RUNTIME_DB", str(runtime_db))
    spec_file = _write_chunked_spec_file(tmp_path, tmp_path / "results")
    measured = runner.invoke(app, ["experiment", "run", str(spec_file), "--only", "learning_rate=0.01"])
    assert measured.exit_code == 0, measured.output
    assert runtime_db.exists()

    result = runner.invoke(app, ["experiment", "estimate", str(spec_file), "--workers", "2"])

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert "Spec 'my_spec': 1 group(s), 2 pending run(s)" in lines[0]
    cpu_rows = [line for line in lines if "cpu 2×" in line and "gpu" not in line and "best" not in line]
    gpu_rows = [line for line in lines if "gpu w" in line]
    assert len(cpu_rows) == 4
    assert all(row.endswith("borrowed") and "unmeasured" not in row for row in cpu_rows)
    assert all(row.endswith("unmeasured") for row in gpu_rows)
    assert any(line.startswith("* best (time): cpu 2×") for line in lines)
    assert any(line.startswith("  model: cpu ×") and "from 1 observations" in line for line in lines)
    assert "  cpu: 1 borrowed, 0 unmeasured group(s)" in lines
