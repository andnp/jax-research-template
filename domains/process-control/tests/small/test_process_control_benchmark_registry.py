import ast
from pathlib import Path

from process_control.benchmarks.registry import BENCHMARK_REGISTRY as LEGACY_BENCHMARK_REGISTRY
from process_control_benchmarks.registry import BENCHMARK_REGISTRY, Provenance, ProvenanceKind

PACKAGE_ROOT = Path(__file__).parents[2] / "src"


def test_migrated_registry_is_unique_and_points_inside_its_package() -> None:
    """The new package lists only benchmarks already migrated into it."""
    names = tuple(entry.name for entry in BENCHMARK_REGISTRY)

    assert len(names) == len(set(names))
    assert all(entry.module.startswith("process_control_benchmarks.") for entry in BENCHMARK_REGISTRY)
    assert all(entry.factory and entry.description for entry in BENCHMARK_REGISTRY)
    assert all(entry.provenance.constants_source for entry in BENCHMARK_REGISTRY)


def test_equalization_has_one_synthetic_registry_owner() -> None:
    """Equalization resolves only to the migrated benchmark with declared synthetic provenance."""
    migrated = tuple(entry for entry in BENCHMARK_REGISTRY if entry.name == "equalization_tank")
    legacy = tuple(entry for entry in LEGACY_BENCHMARK_REGISTRY if entry.name == "equalization_tank")

    assert len(migrated) == 1
    assert not legacy
    assert migrated[0].provenance.kind == ProvenanceKind.SYNTHETIC
    assert migrated[0].provenance.citation is None


def test_ph_neutralization_has_one_synthetic_registry_owner() -> None:
    """
    The pH bridge resolves to its bound-model owner with synthetic provenance.
    """
    migrated = tuple(entry for entry in BENCHMARK_REGISTRY if entry.name == "ph_neutralization")
    legacy = tuple(entry for entry in LEGACY_BENCHMARK_REGISTRY if entry.name == "ph_neutralization")

    assert len(migrated) == 1
    assert not legacy
    assert migrated[0].provenance.kind == ProvenanceKind.SYNTHETIC
    assert migrated[0].provenance.citation is None


def test_provenance_kinds_are_explicit() -> None:
    """Each benchmark can distinguish reference, identified, and synthetic evidence."""
    provenance = (
        Provenance(ProvenanceKind.PUBLISHED_REFERENCE_PLANT, "paper:example", "published table 2"),
        Provenance(ProvenanceKind.IDENTIFIED_REAL_PLANT, None, "identification diary 007"),
        Provenance(ProvenanceKind.SYNTHETIC, None, "declared synthetic assumptions"),
    )

    assert {item.kind for item in provenance} == set(ProvenanceKind)


def test_process_control_import_boundaries_are_one_way() -> None:
    """The SDK and benchmark package stay independent of each other and RL packages."""
    forbidden_by_package = {
        "process_control": {"process_control_benchmarks", "rl_envs", "rl_components", "domains", "projects"},
        "process_control_benchmarks": {"rl_envs", "rl_components", "domains", "projects"},
    }

    for package, forbidden in forbidden_by_package.items():
        package_path = PACKAGE_ROOT / package
        for source_path in package_path.rglob("*.py"):
            tree = ast.parse(source_path.read_text())
            imported_roots = {
                name.split(".")[0]
                for node in ast.walk(tree)
                for name in _imported_modules(node)
            }
            assert imported_roots.isdisjoint(forbidden), f"{source_path} imports {imported_roots & forbidden}"


def _imported_modules(node: ast.AST) -> tuple[str, ...]:
    if isinstance(node, ast.Import):
        return tuple(alias.name for alias in node.names)
    if isinstance(node, ast.ImportFrom) and node.module is not None:
        return (node.module,)
    return ()
