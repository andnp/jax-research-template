import ast
import sys
from pathlib import Path


def test_process_control_modules_import_only_declared_dependencies():
    """Every SDK module stays within the published dependency boundary.

    Static import inspection checks all source modules without importing optional code.
    """
    package_root = Path(__file__).resolve().parents[2] / "src" / "process_control"
    allowed_roots = sys.stdlib_module_names | {"jax", "numpy", "process_control"}
    violations = []

    for path in sorted(package_root.rglob("*.py")):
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
                if name not in allowed_roots
            )

    assert not violations, "Unexpected package imports:\n" + "\n".join(violations)
