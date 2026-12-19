"""The acceptance quickstart in docs/acceptance.md runs as written and passes every gate."""

import re
from pathlib import Path

from process_control.acceptance import AcceptanceReport, Verdict, faults

DOC = Path(__file__).resolve().parents[2] / "docs" / "acceptance.md"


def _run_documented_example() -> dict[str, object]:
    blocks = re.findall(r"```python\n(.*?)```", DOC.read_text(encoding="utf-8"), flags=re.DOTALL)
    namespace: dict[str, object] = {}
    for block in blocks:
        exec(block, namespace)
    return namespace


def test_documented_example_passes_every_gate() -> None:
    """All eight gates pass on the reference tank, and the three documented faults are each detected."""
    report = _run_documented_example()["report"]
    assert isinstance(report, AcceptanceReport)

    assert len(report.results) == 8
    assert [result.verdict for result in report.results] == [Verdict.PASS] * 8
    assert report.verdict is Verdict.PASS
    fault_result = next(result for result in report.results if result.gate == faults.GATE)
    assert fault_result.reason == "all 3 faults detected and the reference build passes"
