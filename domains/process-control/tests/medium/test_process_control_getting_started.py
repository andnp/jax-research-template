import re
from pathlib import Path

import jax.numpy as jnp
import pytest
from jax import Array
from process_control import AcceptanceReport, BoundModelBuild, Verdict
from process_control.sysid.parameter_space import ParameterSpace


def test_getting_started_tank_example_executes() -> None:
    """The short T-101 guide constructs, fits, and batches the public authoring model.

    Its code block is the example engineers can copy from the guide.
    """
    guide = Path(__file__).parents[2] / "docs" / "getting-started.md"
    code = re.search(r"```python\n(.*?)\n```", guide.read_text(), re.DOTALL)
    assert code is not None
    assert len(code.group(1).splitlines()) <= 60

    namespace: dict[str, object] = {}
    exec(compile(code.group(1), str(guide), "exec"), namespace)

    fit = namespace["space"]
    fitted_cd = namespace["fitted_cd"]
    levels = namespace["batched_levels"]
    assert isinstance(fit, ParameterSpace)
    assert fit.names == ("T101.draw_law_params.drain.cd",)
    assert isinstance(fitted_cd, Array)
    assert float(fitted_cd) == pytest.approx(0.67, abs=0.01)
    assert isinstance(levels, Array)
    assert levels.shape == (2, 4)
    assert bool(jnp.all(jnp.isfinite(levels)))


def test_getting_started_r2_example_reports_derived_holdup_closure() -> None:
    """The R-2 docs execute and close the automatically derived holdup scopes.

    The example intentionally configures only the inventory-closure gate.
    """
    guide = Path(__file__).parents[2] / "docs" / "getting-started.md"
    blocks = re.findall(r"```python\n(.*?)\n```", guide.read_text(), re.DOTALL)
    assert len(blocks) == 2

    namespace: dict[str, object] = {}
    exec(compile(blocks[1], str(guide), "exec"), namespace)

    build = namespace["build"]
    report = namespace["report"]
    assert isinstance(build, BoundModelBuild)
    assert isinstance(report, AcceptanceReport)
    assert {"A.water", "A.tracer", "B.water", "B.tracer"} <= set(build.closure_scopes)
    assert any("spill" in key for key in build.closure_scopes["A.water"])
    closure = next(result for result in report.results if result.gate.startswith("G4"))
    assert closure.verdict is Verdict.PASS, closure.reason
    assert report.verdict is Verdict.UNAVAILABLE
