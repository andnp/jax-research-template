import pytest
from process_control.provenance import Decision, make_provenance


def test_provenance_hashes_data_and_records_explicit_decisions() -> None:
    """The record binds exact data bytes and caller-named modeling choices to a supplied revision."""
    record = make_provenance(
        b"synthetic historian",
        ("process-control",),
        "abc123",
        (Decision("overflow", "datasheet specifies a fixed tank capacity"),),
    )

    assert record.data_sha256 == "606475fd26efd51234dca2d1ab5fabbe579366ee73c9d877f4c8d6f8ba9a4d7d"
    assert record.package_versions[0][0] == "process-control"
    assert record.git_sha == "abc123"
    assert record.decisions[0].name == "overflow"


def test_provenance_requires_git_sha_and_unique_decision_names() -> None:
    """A provenance record cannot omit the revision or ambiguously repeat a decision name."""
    with pytest.raises(ValueError, match="git_sha"):
        make_provenance(b"", (), "", ())
    repeated = (Decision("integrator", "RK4"), Decision("integrator", "Euler"))
    with pytest.raises(ValueError, match="unique"):
        make_provenance(b"", (), "abc123", repeated)
