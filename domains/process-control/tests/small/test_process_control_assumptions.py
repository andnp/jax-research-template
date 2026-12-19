"""Contracts for the host-side assumption record."""

import pytest
from process_control.assumptions import Assumption, EvidenceKind


def _assumption(**overrides: object) -> Assumption:
    fields: dict[str, object] = {
        "path": ".nodes['scrubber'].liquid.caustic_mass_fraction",
        "unit": "fraction",
        "evidence": EvidenceKind.DATASHEET,
        "source": "vendor datasheet p.3",
        "reason": "nominal caustic strength from the supplier",
        "varies": False,
        "decision_if_wrong": "sizing of the caustic dosing pump",
    }
    fields.update(overrides)
    return Assumption(**fields)  # type: ignore[arg-type]


def test_assumption_keeps_its_stable_path_unit_and_evidence() -> None:
    """A registered unit and a datasheet source make a complete record without a range."""
    item = _assumption()

    assert item.path == ".nodes['scrubber'].liquid.caustic_mass_fraction"
    assert item.unit == "fraction"
    assert item.evidence is EvidenceKind.DATASHEET
    assert item.range_basis is None


def test_unknown_unit_error_names_the_assumption_path() -> None:
    """A mistyped unit label is reported against the parameter it belongs to."""
    with pytest.raises(ValueError, match=r"scrubber.*unknown unit"):
        _assumption(unit="fractoin")



@pytest.mark.parametrize(
    "overrides",
    [{"varies": True}, {"evidence": EvidenceKind.ASSUMED}, {"evidence": EvidenceKind.UNKNOWN}],
)
def test_uncertain_assumption_requires_a_range_basis(overrides: dict[str, object]) -> None:
    """A value that varies or is assumed must say why its range is what it is."""
    with pytest.raises(ValueError, match="range_basis"):
        _assumption(**overrides)

    assert _assumption(range_basis="plus or minus 20% across two vendor sheets", **overrides).range_basis


@pytest.mark.parametrize("field", ["source", "reason", "decision_if_wrong"])
def test_assumption_requires_non_blank_provenance_text(field: str) -> None:
    """Every row must name its source, its reason and the decision it would change."""
    with pytest.raises(ValueError, match=field):
        _assumption(**{field: "   "})


def test_assumption_rejects_dependency_on_itself() -> None:
    """A dependency list that points back at its own row is a modelling error."""
    path = ".nodes['scrubber'].liquid.caustic_mass_fraction"
    with pytest.raises(ValueError, match="itself"):
        _assumption(depends_on=(path,))
