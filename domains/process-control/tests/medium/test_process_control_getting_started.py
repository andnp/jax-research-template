import re
from pathlib import Path

import jax.numpy as jnp
import pytest
from jax import Array
from process_control import AcceptanceReport, BoundModelBuild, Verdict
from process_control.sysid.parameter_space import ParameterSpace


def test_getting_started_neutral_vessel_example_executes() -> None:
    """The short neutral vessel example constructs, fits, and batches the public authoring model.

    Its code block is the example engineers can copy from the guide.
    """
    guide = Path(__file__).parents[2] / "docs" / "getting-started.md"
    code = re.search(r"```python\n(.*?)\n```", guide.read_text(), re.DOTALL)
    assert code is not None
    assert len(code.group(1).splitlines()) <= 60

    namespace: dict[str, object] = {}
    exec(compile(code.group(1), str(guide), "exec"), namespace)

    fit = namespace["space"]
    fitted_cd = namespace["fitted_coefficient"]
    levels = namespace["batched_levels"]
    assert isinstance(fit, ParameterSpace)
    assert fit.names == ("Vessel.draw_law_params.outflow.coefficient",)
    assert isinstance(fitted_cd, Array)
    assert float(fitted_cd) == pytest.approx(0.83, abs=0.01)
    assert isinstance(levels, Array)
    assert levels.shape == (2, 5)
    assert bool(jnp.all(jnp.isfinite(levels)))


def test_getting_started_sensor_lag_example_trails_and_exposes_delay_coordinate() -> None:
    """The guide's lagged level trails the passthrough level, and G6 accepts its lag coordinate on a Plant.bind model."""
    guide = Path(__file__).parents[2] / "docs" / "getting-started.md"
    blocks = re.findall(r"```python\n(.*?)\n```", guide.read_text(), re.DOTALL)

    namespace: dict[str, object] = {}
    exec(compile(blocks[1], str(guide), "exec"), namespace)

    space = namespace["space"]
    values = namespace["values"]
    sensors = namespace["sensors"]
    report = namespace["report"]
    assert isinstance(space, ParameterSpace)
    assert "lagged_level.t90" in space.names
    assert isinstance(values, dict)
    assert isinstance(sensors, dict)
    assert float(values["level"]) < float(values["lagged_level"]) < float(sensors["level"])
    assert isinstance(report, AcceptanceReport)
    delay = next(result for result in report.results if result.gate.startswith("G6"))
    assert delay.verdict is Verdict.PASS, delay.reason


def test_getting_started_guide_is_neutral_to_reference_trials() -> None:
    """The public guide contains no identifiers or exact values from the reference trials."""
    guide = Path(__file__).parents[2] / "docs" / "getting-started.md"
    text = guide.read_text()
    forbidden = ("T-101", "T101", "P101", "LT101", "R-2", "0.62", "0.00155", "0.0048", "0.08316")

    assert all(term not in text for term in forbidden)


def test_getting_started_gravity_drain_example_drains_without_command() -> None:
    """The guide's uncommanded orifice drain lowers the level in one interval with no draw action."""
    guide = Path(__file__).parents[2] / "docs" / "getting-started.md"
    blocks = re.findall(r"```python\n(.*?)\n```", guide.read_text(), re.DOTALL)

    namespace: dict[str, object] = {}
    exec(compile(blocks[2], str(guide), "exec"), namespace)

    before = namespace["drain_sensors"]
    after = namespace["drain_values"]
    assert isinstance(before, dict)
    assert isinstance(after, dict)
    assert float(after["level"]) < float(before["level"])


def test_getting_started_recycle_example_reports_derived_holdup_closure() -> None:
    """The guide's alternate recycle layout closes its automatically derived holdup scopes.

    The example intentionally configures only the inventory-closure gate.
    """
    guide = Path(__file__).parents[2] / "docs" / "getting-started.md"
    blocks = re.findall(r"```python\n(.*?)\n```", guide.read_text(), re.DOTALL)
    assert len(blocks) == 4

    namespace: dict[str, object] = {}
    exec(compile(blocks[3], str(guide), "exec"), namespace)

    build = namespace["build"]
    report = namespace["report"]
    assert isinstance(build, BoundModelBuild)
    assert isinstance(report, AcceptanceReport)
    assert {"North.water", "North.tracer", "South.water", "South.tracer"} <= set(build.closure_scopes)
    assert any("spill" in key for key in build.closure_scopes["North.water"])
    closure = next(result for result in report.results if result.gate.startswith("G4"))
    assert closure.verdict is Verdict.PASS, closure.reason
    assert report.verdict is Verdict.UNAVAILABLE
