import re
from pathlib import Path

import pytest


def test_getting_started_code_block_executes(capsys: pytest.CaptureFixture[str]) -> None:
    """The guide runs and renders the replay failure count consistently."""
    guide = Path(__file__).parents[2] / "docs" / "getting-started.md"
    code = re.search(r"```python\n(.*?)\n```", guide.read_text(), re.DOTALL)
    assert code is not None

    executable = code.group(1).replace(
        "TODO: document title, revision, page or table", "synthetic fixture, revision 1"
    )
    executable = executable.replace("replace-with-output-of-git-rev-parse-HEAD", "a" * 40)
    exec(compile(executable, str(guide), "exec"), {})
    output = capsys.readouterr().out
    assert "Rule 1: PASS" in output
    assert "| recorded_level | point | point-at-end | 287 |" in output
    report_count = re.search(r"Replay failures: (\d+)", output)
    metric_count = re.search(r"\| replay_failures \| ([\d.]+) \| rows \|", output)
    assert report_count is not None
    assert metric_count is not None
    assert float(report_count.group(1)) == float(metric_count.group(1))
