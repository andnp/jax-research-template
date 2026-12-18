import math
import re
from pathlib import Path

import pytest


@pytest.mark.parametrize("sampling", ["POINT", "BUCKET"])
def test_getting_started_code_block_executes(capsys: pytest.CaptureFixture[str], sampling: str) -> None:
    """Exercise both historian sampling conventions in the guide.

    The synthetic tank should yield a finite score with all eligible readings aligned.
    """
    guide = Path(__file__).parents[2] / "docs" / "getting-started.md"
    code = re.search(r"```python\n(.*?)\n```", guide.read_text(), re.DOTALL)
    assert code is not None

    executable = code.group(1).replace(
        "TODO: document title, revision, page or table", "synthetic fixture, revision 1"
    )
    executable = executable.replace("replace-with-output-of-git-rev-parse-HEAD", "a" * 40)
    executable = executable.replace("sampling_kind=SamplingKind.POINT", f"sampling_kind=SamplingKind.{sampling}")
    exec(compile(executable, str(guide), "exec"), {})
    output = capsys.readouterr().out
    assert "Water balance failures: 0" in output.splitlines()
    score = re.search(r"Normalized replay RMSE: (\S+)", output)
    assert score is not None and math.isfinite(float(score.group(1)))
    if sampling == "POINT":
        assert "Rule 1: PASS" in output
        assert "| recorded_level | point | point-at-end | 287 |" in output
    else:
        assert re.search(r"recorded_level \| bucket \| composite-trapezoid \(\d+ substeps\) \| 288 \|", output)
    report_count = re.search(r"Replay failures: (\d+)", output)
    metric_count = re.search(r"\| replay_failures \| ([\d.]+) \| rows \|", output)
    assert report_count is not None
    assert metric_count is not None
    assert float(report_count.group(1)) == float(metric_count.group(1))
