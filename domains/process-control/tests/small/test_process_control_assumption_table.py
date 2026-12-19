"""Contracts for joining declared assumptions to a parameter tree and its fit space."""

import jax.numpy as jnp
import pytest
from process_control.assumptions import (
    Assumption,
    AssumptionRow,
    EvidenceKind,
    RowStatus,
    build_assumption_table,
)
from process_control.model import Params
from process_control.sysid.parameter_space import ParameterCoordinate, ParameterSpace, leaves_by_path

TANK_A_GAIN = ".nodes['tank_a']['gain']"
TANK_B_GAIN = ".nodes['tank_b']['gain']"
PUMP_RAMP = ".instruments['pump']['ramp_rate']"


def _plant() -> Params:
    return Params(
        nodes={
            "tank_a": {"gain": jnp.array(1.0), "curve": jnp.array([1.0, 2.0])},
            "tank_b": {"gain": jnp.array(2.0)},
        },
        instruments={"pump": {"ramp_rate": jnp.array(0.5)}},
    )


def _item(path: str, *, varies: bool = False, unit: str = "dimensionless") -> Assumption:
    return Assumption(
        path=path,
        unit=unit,
        evidence=EvidenceKind.DATASHEET,
        source="synthetic datasheet",
        reason="synthetic two-tank plant",
        varies=varies,
        decision_if_wrong="synthetic sizing of the tanks",
        range_basis="synthetic bounds" if varies else None,
    )


def _space(*paths: str) -> ParameterSpace:
    coordinates = tuple(
        ParameterCoordinate(f"gain_{index}", path, 0.0, 4.0) for index, path in enumerate(paths)
    )
    return ParameterSpace(coordinates, _plant())


def _row(rows: tuple[AssumptionRow, ...], path: str) -> AssumptionRow:
    matches = [row for row in rows if row.path == path]
    assert len(matches) == 1
    return matches[0]


def test_same_local_name_on_two_nodes_resolves_to_distinct_rows() -> None:
    """Each node's gain is its own row, with its own tree value and fit status."""
    table = build_assumption_table(
        (_item(TANK_A_GAIN), _item(TANK_B_GAIN, varies=True)),
        _plant(),
        _space(TANK_B_GAIN),
    )

    fixed = _row(table.rows, TANK_A_GAIN)
    fitted = _row(table.rows, TANK_B_GAIN)
    assert fixed.status is RowStatus.FIXED and fixed.value == 1.0
    assert fitted.status is RowStatus.FITTED and fitted.value == 2.0
    assert table.problems == ()


def test_nested_instrument_path_resolves_on_its_own_branch() -> None:
    """An instrument leaf is found under instruments, not confused with a node leaf."""
    table = build_assumption_table((_item(PUMP_RAMP, unit="h-1"),), _plant(), _space(TANK_B_GAIN))

    pump = _row(table.rows, PUMP_RAMP)
    assert pump.status is RowStatus.FIXED
    assert pump.value == 0.5


def test_array_leaf_is_flagged_not_silently_accepted() -> None:
    """A scalar value declared for an array leaf is a problem row, never a fixed input."""
    table = build_assumption_table(
        (_item(".nodes['tank_a']['curve']"),),
        _plant(),
        _space(TANK_B_GAIN),
    )

    curve = _row(table.rows, ".nodes['tank_a']['curve']")
    assert curve.status is RowStatus.NON_SCALAR
    assert curve.value is None
    assert curve in table.problems


def test_typo_path_error_names_the_path_and_nearest_valid_path() -> None:
    """A mistyped path fails at table build with both the typo and the closest real leaf."""
    with pytest.raises(ValueError) as error:
        build_assumption_table((_item(".nodes['tank_a']['gian']"),), _plant(), _space(TANK_B_GAIN))

    assert ".nodes['tank_a']['gian']" in str(error.value)
    assert TANK_A_GAIN in str(error.value)


def test_path_selecting_a_subtree_is_flagged_ambiguous() -> None:
    """A path naming a node selects several leaves, so it is flagged rather than guessed."""
    table = build_assumption_table((_item(".nodes['tank_a']"),), _plant(), _space(TANK_B_GAIN))

    subtree = _row(table.rows, ".nodes['tank_a']")
    assert subtree.status is RowStatus.AMBIGUOUS
    assert ".nodes['tank_a']['curve']" in subtree.detail


def test_fitted_rows_follow_coordinate_order_and_carry_bounds() -> None:
    """Fitted rows come out in the space's coordinate order, not the assumption order."""
    space = _space(TANK_B_GAIN, TANK_A_GAIN)
    table = build_assumption_table(
        (_item(TANK_A_GAIN, varies=True), _item(TANK_B_GAIN, varies=True)),
        _plant(),
        space,
    )

    assert tuple(row.path for row in table.fitted) == (TANK_B_GAIN, TANK_A_GAIN)
    for row in table.fitted:
        assert row.coordinate is not None
        assert (row.coordinate.lower, row.coordinate.upper) == (0.0, 4.0)


def test_declared_static_fitted_parameter_is_flagged() -> None:
    """A parameter declared as not varying cannot also be a fitted coordinate."""
    table = build_assumption_table((_item(TANK_B_GAIN, varies=False),), _plant(), _space(TANK_B_GAIN))

    assert _row(table.rows, TANK_B_GAIN).status is RowStatus.STATIC


def test_fitted_coordinate_without_assumption_is_undeclared() -> None:
    """Every free scalar must have a justification, so an undocumented one is a problem row."""
    table = build_assumption_table((), _plant(), _space(TANK_B_GAIN))

    assert _row(table.rows, TANK_B_GAIN).status is RowStatus.UNDECLARED


def test_duplicate_assumption_and_unknown_dependency_are_rejected() -> None:
    """A repeated path or a dependency on a missing leaf stops the table before it is trusted."""
    with pytest.raises(ValueError, match="duplicate"):
        build_assumption_table((_item(TANK_A_GAIN), _item(TANK_A_GAIN)), _plant(), _space(TANK_B_GAIN))

    dependent = Assumption(
        path=TANK_A_GAIN,
        unit="dimensionless",
        evidence=EvidenceKind.DATASHEET,
        source="synthetic datasheet",
        reason="synthetic",
        varies=False,
        decision_if_wrong="synthetic",
        depends_on=(".nodes['tank_a']['gian']",),
    )
    with pytest.raises(ValueError, match="gian"):
        build_assumption_table((dependent,), _plant(), _space(TANK_B_GAIN))


def test_changing_one_fitted_coordinate_changes_only_that_leaf() -> None:
    """Decoding a vector with one new value rewrites exactly that leaf and no other."""
    space = _space(TANK_A_GAIN, TANK_B_GAIN)
    before = {key: jnp.asarray(leaf).tolist() for key, leaf in leaves_by_path(_plant()).items()}
    after = {key: jnp.asarray(leaf).tolist() for key, leaf in leaves_by_path(space.decode(_plant(), jnp.array([3.0, 2.0]))).items()}

    changed = {key for key in before if before[key] != after[key]}
    assert changed == {TANK_A_GAIN}
