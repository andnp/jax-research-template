import ast
import subprocess
import sys
from pathlib import Path


def test_process_control_modules_import_only_declared_dependencies():
    """Every SDK module stays within the published dependency boundary.

    Static inspection permits the optional Polars dependency only in the historian module.
    """
    package_root = Path(__file__).resolve().parents[2] / "src" / "process_control"
    allowed_roots = sys.stdlib_module_names | {"jax", "numpy", "process_control"}
    violations = []

    for path in sorted(package_root.rglob("*.py")):
        module_allowed_roots = allowed_roots | {"polars"} if path.name == "historian.py" else allowed_roots
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports = [alias.name.split(".", maxsplit=1)[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module is not None:
                imports = [node.module.split(".", maxsplit=1)[0]]
            else:
                continue

            violations.extend(
                f"{path.relative_to(package_root)} imports {name}"
                for name in imports
                if name not in module_allowed_roots
            )

    assert not violations, "Unexpected package imports:\n" + "\n".join(violations)


def test_importing_process_control_does_not_load_polars():
    """The base SDK import does not load the optional historian dependency."""
    subprocess.run(
        [sys.executable, "-c", "import process_control, sys; assert 'polars' not in sys.modules"],
        check=True,
    )
