import ast
import re
from pathlib import Path


def test_every_model_and_law_module_declares_citation_provenance():
    """Every model and law module declares a citation or exception.

    Enumerate implementation modules so new units and laws cannot omit provenance.
    """
    package = Path(__file__).parents[2] / "src" / "process_control"
    modules = [
        path
        for directory in ("units", "rate_laws", "chemistry", "gas_transfer", "fluids", "temperature")
        for path in (package / directory).rglob("*.py")
        if path.name != "__init__.py"
    ]
    modules.extend((package / "kinetics.py", package / "transport.py"))

    exception_reasons = []
    for path in modules:
        tree = ast.parse(path.read_text())
        declarations = {
            node.target.id: (node.value, node.annotation)
            for node in tree.body
            if isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id in {"CITATIONS", "CITATION_EXCEPTION"}
        }
        assert len(declarations) == 1, f"{path.relative_to(package)} must declare exactly one provenance form"
        name, (value, annotation) = next(iter(declarations.items()))
        if name == "CITATIONS":
            assert ast.unparse(annotation) == "tuple[Citation, ...]", f"{path.relative_to(package)} has unstructured citations"
            assert isinstance(value, ast.Tuple) and value.elts, f"{path.relative_to(package)} has no citations"
        else:
            assert ast.unparse(annotation) == "str", f"{path.relative_to(package)} has an untyped citation exception"
            assert isinstance(value, ast.Constant) and isinstance(value.value, str) and value.value.strip(), (
                f"{path.relative_to(package)} has no exception reason"
            )
            exception_reasons.append((path.relative_to(package), value.value))

        for citation in ast.walk(tree):
            if not isinstance(citation, ast.Call) or getattr(citation.func, "id", None) != "Citation":
                continue
            authors = next((keyword.value for keyword in citation.keywords if keyword.arg == "authors"), None)
            assert isinstance(authors, ast.Tuple), f"{path.relative_to(package)} has malformed citation authors"
            for author in authors.elts:
                assert isinstance(author, ast.Constant) and isinstance(author.value, str)
                assert re.search(r", [A-Z][a-z]", author.value) is None, (
                    f"{path.relative_to(package)} has multiple authors in one element: {author.value}"
                )

    reasons = [reason for _, reason in exception_reasons]
    assert len(reasons) == len(set(reasons)), "citation exception reasons must be unique per module"
