import re
from pathlib import Path

import jax.numpy as jnp
import pytest
from jax import Array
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
